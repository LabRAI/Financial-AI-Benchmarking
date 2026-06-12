"""ClassHead training script — Paper 4 (Luo & Gong 2401.05215).

Adds a Linear(4096 → 3) classification head on top of Meta-Llama-3.1-8B's
last-token hidden state. LoRA is applied to the transformer layers; both
the LoRA adapter and the classification head are trained end-to-end with
cross-entropy loss.

Compared to SFT, ClassHead:
  - Never generates text; forward pass stops at the hidden layer
  - Supports true batch inference (all prompts padded to same length)
  - Optimises directly for classification (not next-token prediction)

Run on CARC A100 (80 GB):
    pip install transformers peft accelerate scikit-learn --break-system-packages
    python train_classhead.py \
        --train  data/merged/merged.train.jsonl \
        --val    data/merged/merged.val.jsonl \
        --out    checkpoints/classhead

After training, note wall-clock GPU-hours and set TRAINING_GPU_HOURS
in method_classhead.py.

NOTE on saving:
  HuggingFace PEFT's save_pretrained() stores only the LoRA adapter weights,
  NOT the classification head. This script saves the head separately as
  checkpoints/classhead/score_head.pt.  method_classhead.py loads both.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B"
_LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
_ID2LABEL  = {0: "negative", 1: "neutral", 2: "positive"}


def build_prompt(text: str) -> str:
    """Must match method_classhead.py exactly."""
    return f"Text: {text}\nSentiment:"


class ClassHeadDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int = 512):
        self.records = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        enc = self.tok(
            build_prompt(rec["text"]),
            truncation=True,
            max_length=self.max_length,
        )
        enc["labels"] = _LABEL2ID[rec["label"]]
        return {k: torch.tensor(v) if isinstance(v, list) else v
                for k, v in enc.items()}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train",      default="data/merged/merged.train.jsonl")
    ap.add_argument("--val",        default="data/merged/merged.val.jsonl")
    ap.add_argument("--out",        default="checkpoints/classhead")
    ap.add_argument("--epochs",     type=int,   default=3)
    ap.add_argument("--batch-size", type=int,   default=4)
    ap.add_argument("--grad-accum", type=int,   default=4)
    ap.add_argument("--lr",         type=float, default=1e-4)
    ap.add_argument("--max-length", type=int,   default=512)
    ap.add_argument("--lora-r",     type=int,   default=16)
    ap.add_argument("--lora-alpha", type=int,   default=32)
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer: {_MODEL_ID}")
    tok = AutoTokenizer.from_pretrained(_MODEL_ID)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    print(f"Loading model: {_MODEL_ID}")
    model = AutoModelForSequenceClassification.from_pretrained(
        _MODEL_ID,
        num_labels=3,
        id2label=_ID2LABEL,
        label2id=_LABEL2ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = ClassHeadDataset(args.train, tok, args.max_length)
    val_ds   = ClassHeadDataset(args.val,   tok, args.max_length)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    collator = DataCollatorWithPadding(tok, pad_to_multiple_of=8)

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
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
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
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    torch.save(
        model.base_model.model.score.state_dict(),
        Path(args.out) / "score_head.pt",
    )
    print(f"Adapter + score_head.pt saved to {args.out}")
    print("NOTE: Record wall-clock GPU-hours and update TRAINING_GPU_HOURS in method_classhead.py")


if __name__ == "__main__":
    main()
