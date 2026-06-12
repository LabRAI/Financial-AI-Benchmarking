"""LoRA instruction-tuning of Llama-3.1-8B for I-RAG-RL (the "I" / instruction-tuning stage).

Per the I-RAG-RL paper (Aligning LLMs with Human Instructions and Stock Market Feedback in
FSA, arXiv:2410.14926, SS3.2), instruction tuning is "analogous to the Instruct-FinGPT
approach" -- so this script is the shared FinGPT-family LoRA SFT, reused here unchanged
except for the default output path. Generative: the model is trained to OUTPUT the
sentiment label given an instruction + text. Saves a LoRA adapter that carc/method.py loads.

Scope note (Option A reduction -- see carc/README.md): I-RAG-RL also stacks a RAG module
and an RL stage that refines RAG *source weights* using stock-market feedback (returns).
On the unified control set there are no stock prices and no multi-source corpus, and the
benchmark excludes return/Sharpe targets, so the market-feedback RL stage is reduced out
(documented, not omitted). What remains on the control set is this instruction tuning plus
RAG retrieval applied at inference (in carc/method.py). Training is plain SFT; RAG context
is added only at inference.

Needs: transformers, peft, accelerate, datasets (+ a gated HF token for Llama-3.1-8B).
Fits on one A100 40GB with bf16 + gradient checkpointing.
"""
import argparse
import json

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)

INSTRUCTION = ("Classify the sentiment of the following financial text as positive, "
               "negative, or neutral. Answer with one word.")


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build(tok, recs, max_length):
    feats = []
    for r in recs:
        msgs = [{"role": "user", "content": INSTRUCTION + "\n\nText: " + r["text"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        answer = r["label"] + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(answer, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[:max_length]
        labels = ([-100] * len(p_ids) + a_ids)[:max_length]   # train only on the label
        feats.append({"input_ids": ids, "labels": labels,
                      "attention_mask": [1] * len(ids)})
    return Dataset.from_list(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--train", default="data/merged/merged.train.jsonl")
    ap.add_argument("--out", default="checkpoints/i_rag_rl")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id

    lora = LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32,
                      lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = build(tok, load_jsonl(args.train), args.max_length)
    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs, learning_rate=args.lr,
        bf16=True, gradient_checkpointing=True, logging_steps=50,
        save_strategy="epoch", seed=args.seed, report_to="none")
    trainer = Trainer(
        model=model, args=targs, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved LoRA adapter to {args.out}")


if __name__ == "__main__":
    main()
