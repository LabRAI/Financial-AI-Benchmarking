"""SFT training script — Paper 4 (Luo & Gong 2401.05215).

Fine-tunes Meta-Llama-3.1-8B on the unified dataset with LoRA.
Loss is computed only on the label token (not the input text), so the
model learns to complete "Sentiment: " with the correct label.

Run on CARC A100 (80 GB):
    pip install transformers peft accelerate bitsandbytes --break-system-packages
    python train_sft.py \
        --train  data/merged/merged.train.jsonl \
        --val    data/merged/merged.val.jsonl \
        --out    checkpoints/sft

After training, note the wall-clock GPU-hours and set TRAINING_GPU_HOURS
in method_sft.py accordingly.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B"
_LABELS = ["negative", "neutral", "positive"]


# ---------------------------------------------------------------------------
# Prompt builder (must match method_sft.py exactly)
# ---------------------------------------------------------------------------

def build_prompt(text: str, label: str | None = None) -> str:
    """Return the full training string (with label) or inference prefix (without)."""
    prefix = f"Text: {text}\nSentiment:"
    if label is None:
        return prefix
    return f"{prefix} {label}"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SFTDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int = 512):
        self.records = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        full_text = build_prompt(rec["text"], rec["label"]) + self.tokenizer.eos_token

        enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"]
        labels = list(input_ids)  # copy

        # Find where the label starts and mask everything before it with -100.
        # NOTE: do NOT append " " — the space before the label is part of the
        # label token in BPE (e.g. " positive"), so including it here would
        # over-count prefix_len by 1 and mask the label token too.
        prefix_ids = self.tokenizer.encode(
            build_prompt(rec["text"], label=None),
            add_special_tokens=True,
        )
        prefix_len = len(prefix_ids)
        for i in range(min(prefix_len, len(labels))):
            labels[i] = -100

        enc["labels"] = labels
        return {k: torch.tensor(v) for k, v in enc.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/merged/merged.train.jsonl")
    ap.add_argument("--val",   default="data/merged/merged.val.jsonl")
    ap.add_argument("--out",   default="checkpoints/sft")
    ap.add_argument("--epochs",      type=int,   default=3)
    ap.add_argument("--batch-size",  type=int,   default=4)
    ap.add_argument("--grad-accum",  type=int,   default=4)
    ap.add_argument("--lr",          type=float, default=2e-4)
    ap.add_argument("--max-length",  type=int,   default=512)
    ap.add_argument("--lora-r",      type=int,   default=16)
    ap.add_argument("--lora-alpha",  type=int,   default=32)
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer: {_MODEL_ID}")
    tok = AutoTokenizer.from_pretrained(_MODEL_ID)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    print(f"Loading model: {_MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = SFTDataset(args.train, tok, max_length=args.max_length)
    val_ds   = SFTDataset(args.val,   tok, max_length=args.max_length)
    print(f"Train: {len(train_ds)} records  |  Val: {len(val_ds)} records")

    collator = DataCollatorForSeq2Seq(tok, model=model, pad_to_multiple_of=8)

    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        gradient_checkpointing=True,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    print("Starting training...")
    trainer.train()

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"Adapter saved to {args.out}")
    print("NOTE: Record wall-clock GPU-hours and update TRAINING_GPU_HOURS in method_sft.py")


if __name__ == "__main__":
    main()
