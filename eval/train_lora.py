"""Shared trainer for every adapted method in FinFrontier.

One script, three recipes (chosen by --recipe or by the RECIPE dict of a method file):

  gen     generative instruction-tuning: chat prompt -> label word (FinGPT family, I-RAG-RL)
  logit   raw-prompt SFT "Text: ...\\nSentiment: <label>" scored by next-token logits (Luo & Gong SFT)
  seqcls  sequence-classification head (BioFinBERT, FinBERT-LC, Luo & Gong ClassHead, FinLlama)

All recipes are LoRA by default; --full trains every parameter instead (true full fine-tuning).
Hyperparameters are paper-locked per method and live in that method file's RECIPE dict; anything
passed on the command line overrides it.

Writes:  <out>/  adapter (or full weights) + tokenizer + score_head.pt (seqcls) + training_meta.json
training_meta.json carries wall-clock GPU-hours, base id, seed, n_train and the git commit, and is
what eval/production.py reads for one-time training cost (no more hand-edited constants).

Typical (run from repo root):
    python eval/train_lora.py --method methods/finbert_lc.py --out checkpoints/finbert_lc
    python eval/train_lora.py --recipe seqcls --base meta-llama/Llama-3.1-8B-Instruct \\
        --train data/splits/loso_biopharma_dive/train.jsonl --out checkpoints/x
Smoke test (any machine, ~1 min on CPU with a tiny model):
    FF_BASE=HuggingFaceTB/SmolLM2-135M-Instruct python eval/train_lora.py --recipe gen \\
        --max-train 64 --max-steps 4 --out /tmp/ck
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffcommon as ff  # noqa: E402

FULL_TRAIN_N = 19933      # records in data/merged/merged.train.jsonl
INSTRUCTION = ("Classify the sentiment of the following financial text as positive, "
               "negative, or neutral. Answer with one word.")


# ----------------------------------------------------------------------------
# recipe defaults
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    recipe="gen", base=None, train="data/merged/merged.train.jsonl",
    val="data/merged/merged.val.jsonl", out=None, seed=None,
    epochs=2.0, bs=8, grad_accum=1, lr=1e-4, weight_decay=0.0, warmup_ratio=0.03,
    scheduler="cosine", max_length=160,
    lora_r=16, lora_alpha=32, lora_dropout=0.05, lora_targets="q_proj,k_proj,v_proj,o_proj",
    full=False, precision=None, prompt_style="raw", synthetic=0, context_k=0,
    max_steps=-1, max_train=0, eval_each_epoch=True, select_best=False,
)


def load_method_recipe(path):
    spec = importlib.util.spec_from_file_location("method_under_train", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(getattr(mod, "RECIPE", {}) or {}), getattr(mod, "NAME", Path(path).stem)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", help="method file whose RECIPE dict supplies defaults")
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", dest=k, action="store_true", default=None)
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", dest=k, default=None,
                            type=type(v) if v is not None else str)
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()

    cfg = dict(DEFAULTS)
    name = None
    if a.method:
        rec, name = load_method_recipe(a.method)
        cfg.update({k: v for k, v in rec.items() if k in cfg})
    for k in DEFAULTS:
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    if a.no_eval:
        cfg["eval_each_epoch"] = False
    cfg["base"] = cfg["base"] or ff.base_id()
    cfg["seed"] = int(cfg["seed"] if cfg["seed"] is not None else ff.seed())
    cfg["precision"] = cfg["precision"] or ff.precision()
    cfg["out"] = cfg["out"] or f"checkpoints/{name or cfg['recipe']}"
    cfg["name"] = name
    return cfg


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def build_prefix(text):
    return f"Text: {text}\nSentiment:"


def add_synthetic(recs, rng, per_label):
    """FinBERT-LC long-sentence augmentation: concatenate two same-label sentences."""
    by = {l: [r["text"] for r in recs if r["label"] == l] for l in ff.LABELS}
    syn = []
    for lab, texts in by.items():
        if len(texts) < 2:
            continue
        for _ in range(per_label):
            a, b = rng.sample(texts, 2)
            syn.append({"text": a.rstrip(". ") + ". " + b, "label": lab, "dataset": "synthetic"})
    return syn


def context_blocks(train_recs, k, embed_id="sentence-transformers/all-mpnet-base-v2"):
    """I-RAG-RL: for each training record, the k nearest *other* labeled train records
    (SBERT cosine), rendered exactly as carc/method.py renders them at inference."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(embed_id)
    X = emb.encode([r["text"] for r in train_recs], normalize_embeddings=True,
                   convert_to_numpy=True, batch_size=256, show_progress_bar=False)
    blocks = []
    B = 512
    for i in range(0, len(train_recs), B):
        sims = X[i:i + B] @ X.T
        for j, row in enumerate(sims):
            row[i + j] = -1.0                       # never retrieve yourself
            idx = np.argpartition(-row, k)[:k]
            idx = idx[np.argsort(-row[idx])]
            lines = ["Here are some related labeled examples for reference:"]
            for t in idx:
                lines.append(f'- Text: "{train_recs[t]["text"]}" Sentiment: {train_recs[t]["label"]}')
            blocks.append("\n".join(lines))
    return blocks


def gen_user_content(text, context_block=None):
    if context_block:
        return INSTRUCTION + "\n\n" + context_block + "\n\nNow classify the following.\nText: " + text
    return INSTRUCTION + "\n\nText: " + text


def make_features(cfg, tok, recs, ctx=None):
    """Tokenize according to recipe. Returns list of dicts for datasets.Dataset."""
    feats = []
    R = cfg["recipe"]
    for i, r in enumerate(recs):
        if R == "gen":
            prompt = ff.chat_prompt(tok, gen_user_content(r["text"], ctx[i] if ctx else None))
            answer = r["label"] + (tok.eos_token or "")
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(answer, add_special_tokens=False)["input_ids"]
            p_ids = p_ids[:cfg["max_length"] - len(a_ids)]     # truncate the prompt, never the answer
            ids = p_ids + a_ids
            labels = [-100] * len(p_ids) + a_ids
            feats.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
        elif R == "logit":
            prefix = build_prefix(r["text"])
            full = prefix + " " + r["label"] + (tok.eos_token or "")
            p_ids = tok(prefix, add_special_tokens=True)["input_ids"]
            ids = tok(full, add_special_tokens=True)["input_ids"]
            if len(ids) > cfg["max_length"]:        # keep the label: drop tokens from the prompt tail
                cut = len(ids) - cfg["max_length"]
                ids = ids[:len(p_ids) - cut] + ids[len(p_ids):]
                p_ids = p_ids[:len(p_ids) - cut]
            labels = list(ids)
            for j in range(min(len(p_ids), len(labels))):
                labels[j] = -100                    # loss on the label token(s) only
            feats.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
        elif R == "seqcls":
            txt = build_prefix(r["text"]) if cfg["prompt_style"] == "prefix" else r["text"]
            enc = tok(txt, truncation=True, max_length=cfg["max_length"])
            enc["labels"] = ff.L2I[r["label"]]
            feats.append(dict(enc))
        else:
            raise ValueError(R)
    return feats


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    cfg = parse()
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (DataCollatorForSeq2Seq, DataCollatorWithPadding, Trainer,
                              TrainingArguments)

    ff.set_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    out = Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    print("[train_lora] config:", json.dumps(cfg, indent=1))

    train = ff.load_jsonl(cfg["train"])
    val = ff.load_jsonl(cfg["val"]) if cfg["eval_each_epoch"] else []
    if cfg["max_train"] and cfg["max_train"] < len(train):
        rng.shuffle(train); train = train[:cfg["max_train"]]
        val = val[:max(8, cfg["max_train"] // 4)]
    n_orig = len(train)
    if cfg["synthetic"]:
        # RECIPE["synthetic"] is the per-label count at full training-set size; scale it down
        # proportionally for the data-size sweep so augmentation never dwarfs the real data.
        per_label = int(round(int(cfg["synthetic"]) * min(1.0, n_orig / FULL_TRAIN_N)))
        train = train + add_synthetic(train, rng, per_label)
    ctx = context_blocks(train, int(cfg["context_k"])) if (cfg["recipe"] == "gen" and cfg["context_k"]) else None

    R = cfg["recipe"]
    # Train with RIGHT padding for every recipe (position ids stay aligned); inference-time
    # loaders set their own padding side.
    tok = ff.load_tokenizer(cfg["base"], padding_side="right")
    kw = ff.load_kwargs(cfg["precision"], device_map="auto" if torch.cuda.is_available() else None)
    if R == "seqcls":
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg["base"], num_labels=3, id2label={i: l for i, l in enumerate(ff.LABELS)},
            label2id=dict(ff.L2I), **kw)
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(cfg["base"], **kw)
        model.config.use_cache = False
    model.config.pad_token_id = tok.pad_token_id

    quantized = cfg["precision"] in ("int8", "int4")
    if quantized:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
    if cfg["full"]:
        assert not quantized, "--full needs bf16/fp16 weights"
        for p_ in model.parameters():
            p_.requires_grad = True
        n_tr = sum(p_.numel() for p_ in model.parameters())
        print(f"[train_lora] FULL fine-tuning: {n_tr/1e6:.1f}M trainable params")
    else:
        from peft import LoraConfig, TaskType, get_peft_model
        lc = LoraConfig(
            task_type=TaskType.SEQ_CLS if R == "seqcls" else TaskType.CAUSAL_LM,
            r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=float(cfg["lora_dropout"]),
            target_modules=[t.strip() for t in cfg["lora_targets"].split(",") if t.strip()],
            bias="none")
        model = get_peft_model(model, lc)
        model.print_trainable_parameters()
        try:                                        # needed for LoRA + gradient checkpointing
            model.enable_input_require_grads()
        except Exception:
            pass

    dtrain = Dataset.from_list(make_features(cfg, tok, train, ctx))
    dval = Dataset.from_list(make_features(cfg, tok, val)) if val else None

    if R == "seqcls":
        collator = DataCollatorWithPadding(tok, pad_to_multiple_of=8)

        def metrics(p):
            from sklearn.metrics import accuracy_score, f1_score
            preds = np.argmax(p.predictions, axis=1)
            return {"macro_f1": f1_score(p.label_ids, preds, average="macro"),
                    "accuracy": accuracy_score(p.label_ids, preds)}
        metric_name = "macro_f1"
    else:
        collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)
        metrics = None
        metric_name = "loss"

    select_best = bool(cfg["select_best"]) and dval is not None
    targs = dict(
        output_dir=str(out / "trainer"), num_train_epochs=float(cfg["epochs"]),
        per_device_train_batch_size=int(cfg["bs"]), per_device_eval_batch_size=16,
        gradient_accumulation_steps=int(cfg["grad_accum"]), learning_rate=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]), warmup_ratio=float(cfg["warmup_ratio"]),
        lr_scheduler_type=cfg["scheduler"], logging_steps=50, seed=cfg["seed"],
        report_to="none", max_steps=int(cfg["max_steps"]),
        save_strategy="epoch" if select_best else "no", save_total_limit=1,
        bf16=(cfg["precision"] in ("bf16", "int8", "int4") and torch.cuda.is_available()),
        fp16=(cfg["precision"] == "fp16" and torch.cuda.is_available()),
        gradient_checkpointing=torch.cuda.is_available(),
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,
        remove_unused_columns=False,
    )
    if dval is not None:
        targs.update(load_best_model_at_end=select_best, metric_for_best_model=metric_name,
                     greater_is_better=(metric_name != "loss"))
        try:
            ta = TrainingArguments(eval_strategy="epoch", **targs)
        except TypeError:                          # transformers < 4.41
            ta = TrainingArguments(evaluation_strategy="epoch", **targs)
    else:
        ta = TrainingArguments(**targs)

    trainer = Trainer(model=model, args=ta, train_dataset=dtrain, eval_dataset=dval,
                      data_collator=collator, compute_metrics=metrics)
    t0 = time.time()
    trainer.train()
    hours = (time.time() - t0) / 3600.0
    final_eval = trainer.evaluate() if dval is not None else {}

    # ---- save ----
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    if R == "seqcls":
        try:
            torch.save(ff._score_module(model).state_dict(), out / "score_head.pt")
        except Exception as e:                      # head may already be in the adapter
            print("[train_lora] score head not saved separately:", e)
    meta = ff.run_meta({
        "gpu_hours": hours, "wall_seconds": (time.time() - t0),
        "base": cfg["base"], "recipe": R, "full_finetune": bool(cfg["full"]),
        "seed": cfg["seed"], "n_train": n_orig, "n_synthetic": len(train) - n_orig,
        "train_file": cfg["train"], "precision": cfg["precision"], "config": cfg,
        "final_eval": {k: float(v) for k, v in final_eval.items() if isinstance(v, (int, float))},
    })
    json.dump(meta, open(out / "training_meta.json", "w"), indent=2)
    print(f"[train_lora] done in {hours:.3f} GPU-h -> {out}  eval={final_eval}")


if __name__ == "__main__":
    main()
