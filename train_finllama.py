"""FinLlama training script — Paper 3 (Konstantinidis et al. 2403.12285).

Replicates the FinLlama method on the unified benchmark dataset:
  - Meta-Llama-3.1-8B backbone (paper uses Llama 2 7B; base model unified
    across all benchmark methods per team decision)
  - 8-bit quantization via bitsandbytes (paper's key efficiency contribution)
  - LoRA r=8 on q_proj + v_proj only → ~4.2M trainable params (0.0638% of 7B;
    scales proportionally on 8B)
  - SoftMax classification head on last-token hidden state
  - 5 epochs, AdamW, cosine LR with warmup + weight decay

Run on CARC A100 (40 GB is sufficient due to 8-bit quantisation):
    pip install transformers peft accelerate bitsandbytes scikit-learn --break-system-packages
    python train_finllama.py \
        --train  data/merged/merged.train.jsonl \
        --val    data/merged/merged.val.jsonl \
        --out    checkpoints/finllama

After training, record wall-clock GPU-hours and update TRAINING_GPU_HOURS
in method_finllama.py.

NOTE: PEFT save_pretrained() does NOT save the classification head.
This script saves it separately as checkpoints/finllama/score_head.pt.
method_finllama.py loads both.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B"
_LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
_ID2LABEL  = {0: "negative", 1: "neutral", 2: "positive"}


def build_prompt(text: str) -> str:
    """Input format — must match method_finllama.py exactly."""
    return f"Text: {text}\nSentiment:"


class FinLlamaDataset(Dataset):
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
    ap.add_argument("--out",        default="checkpoints/finllama")
    ap.add_argument("--epochs",     type=int,   default=5)       # paper: 5 epochs
    ap.add_argument("--batch-size", type=int,   default=4)
    ap.add_argument("--grad-accum", type=int,   default=4)
    ap.add_argument("--lr",         type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-length", type=int,   default=512)
    ap.add_argument("--lora-r",     type=int,   default=8)       # paper: r=8 → 4.2M params
    ap.add_argument("--lora-alpha", type=int,   default=16)
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer: {_MODEL_ID}")
    tok = AutoTokenizer.from_pretrained(_MODEL_ID)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    # 8-bit quantisation — paper's key efficiency contribution;
    # reduces memory footprint so training fits on a 40 GB A100.
    print(f"Loading model in 8-bit: {_MODEL_ID}")
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        _MODEL_ID,
        num_labels=3,
        id2label=_ID2LABEL,
        label2id=_LABEL2ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.pad_token_id = tok.pad_token_id

    # Required before applying LoRA to a quantised model
    model = prepare_model_for_kbit_training(model)

    # LoRA r=8, q_proj + v_proj only — matches paper's 4.2M trainable params
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],   # paper targets only q and v
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = FinLlamaDataset(args.train, tok, args.max_length)
    val_ds   = FinLlamaDataset(args.val,   tok, args.max_length)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    collator = DataCollatorWithPadding(tok, pad_to_multiple_of=8)

    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        # bf16 not used with 8-bit quantisation; fp16 also off (int8 handles it)
        fp16=False,
        bf16=False,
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

    # Save LoRA adapter (does NOT include the classification head)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)

    # Save classification head separately
    torch.save(
        model.base_model.model.score.state_dict(),
        Path(args.out) / "score_head.pt",
    )
    print(f"Adapter + score_head.pt saved to {args.out}")
    print("NOTE: Record wall-clock GPU-hours and update TRAINING_GPU_HOURS in method_finllama.py")


if __name__ == "__main__":
    main()
