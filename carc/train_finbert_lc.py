"""Fine-tune FinBERT-LC's technique on the common Llama-3.1-8B base.

LoRA sequence-classification (3 labels) on Llama-3.1-8B + FinBERT-LC's synthetic
long-sentence augmentation, generated FROM the unified train set (concatenating
same-label sentences) — consistent with the rule that a method's synthetic data
is produced from the control, not imported. Saves a LoRA adapter that method.py
loads on top of Llama-3.1-8B.

Needs: transformers, peft, accelerate, datasets, scikit-learn (+ a gated HF token
for Llama-3.1-8B). Fits on one A100 40GB with bf16 + gradient checkpointing.
"""
import argparse
import json
import random

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

LBL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LBL = {v: k for k, v in LBL2ID.items()}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def add_synthetic(recs, rng, per_label=2000):
    by = {0: [], 1: [], 2: []}
    for r in recs:
        by[LBL2ID[r["label"]]].append(r["text"])
    syn = []
    for lid, texts in by.items():
        if len(texts) < 2:
            continue
        for _ in range(per_label):
            a, b = rng.sample(texts, 2)
            syn.append({"text": a.rstrip(". ") + ". " + b, "label": ID2LBL[lid]})
    return syn


def to_ds(recs):
    return Dataset.from_dict({
        "text": [r["text"] for r in recs],
        "label": [LBL2ID[r["label"]] for r in recs],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--train", default="data/merged/merged.train.jsonl")
    ap.add_argument("--val", default="data/merged/merged.val.jsonl")
    ap.add_argument("--out", default="checkpoints/finbert_lc")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--synthetic", action="store_true",
                    help="add FinBERT-LC long-sentence augmentation from the train set")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train = load_jsonl(args.train)
    val = load_jsonl(args.val)
    if args.synthetic:
        train = train + add_synthetic(train, rng)
        print(f"train size with synthetic augmentation: {len(train)}")

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=3, torch_dtype=torch.bfloat16,
        id2label=ID2LBL, label2id=LBL2ID)
    model.config.pad_token_id = tok.pad_token_id

    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
                      lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def tok_fn(b):
        return tok(b["text"], truncation=True, max_length=args.max_length)

    dtrain = to_ds(train).map(tok_fn, batched=True)
    dval = to_ds(val).map(tok_fn, batched=True)

    def metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        return {"macro_f1": f1_score(p.label_ids, preds, average="macro"),
                "accuracy": accuracy_score(p.label_ids, preds)}

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs, per_device_eval_batch_size=16,
        learning_rate=args.lr, bf16=True, gradient_checkpointing=True,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        logging_steps=50, seed=args.seed, report_to="none")

    trainer = Trainer(
        model=model, args=targs, train_dataset=dtrain, eval_dataset=dval,
        processing_class=tok, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics)
    trainer.train()
    model.save_pretrained(args.out)   # saves the LoRA adapter + classifier head
    tok.save_pretrained(args.out)
    print(f"saved FinBERT-LC LoRA adapter to {args.out}")


if __name__ == "__main__":
    main()
