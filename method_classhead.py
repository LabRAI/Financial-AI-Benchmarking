"""Paper 4 — Luo & Gong (2401.05215) — Method 3: ClassHead.

Loads Meta-Llama-3.1-8B + LoRA adapter + classification head produced by
train_classhead.py. The model outputs 3-class logits directly (no text
generation). Supports true batch inference — all prompts padded, forward
pass runs in parallel — so predict_batch() is significantly faster than
the SFT and Base methods.

Prerequisite: run train_classhead.py first, then set ADAPTER_PATH below
(or via the CLASSHEAD_ADAPTER_PATH env var).

Run on CARC (A100):
    python eval/evaluate.py   --method method_classhead.py --name luo-gong-classhead
    python eval/production.py --method method_classhead.py --name luo-gong-classhead --gpu-cost-per-hour 1.50
"""
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NAME = "luo-gong-classhead"
KLASS = "tuning"
# Update after training. Wall-clock GPU-hours from train_classhead.py on A100.
TRAINING_GPU_HOURS = 0.0

_MODEL_ID    = "meta-llama/Meta-Llama-3.1-8B"
ADAPTER_PATH = os.environ.get("CLASSHEAD_ADAPTER_PATH", "checkpoints/classhead")

_LABELS = ["negative", "neutral", "positive"]

_tok = _model = _device = None


def build_prompt(text: str) -> str:
    """Must match train_classhead.py exactly."""
    return f"Text: {text}\nSentiment:"


def setup():
    global _tok, _model, _device
    if not os.path.isdir(ADAPTER_PATH):
        raise FileNotFoundError(
            f"ClassHead adapter not found at '{ADAPTER_PATH}'. "
            "Run train_classhead.py first, or set the CLASSHEAD_ADAPTER_PATH env var."
        )
    score_path = Path(ADAPTER_PATH) / "score_head.pt"
    if not score_path.exists():
        raise FileNotFoundError(
            f"score_head.pt not found in '{ADAPTER_PATH}'. "
            "Re-run train_classhead.py — it must save the head separately."
        )

    _device = "cuda" if torch.cuda.is_available() else "cpu"

    _tok = AutoTokenizer.from_pretrained(ADAPTER_PATH)
    _tok.pad_token = _tok.eos_token
    _tok.padding_side = "right"

    base = AutoModelForSequenceClassification.from_pretrained(
        _MODEL_ID,
        num_labels=3,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base.config.pad_token_id = _tok.pad_token_id

    _model = PeftModel.from_pretrained(base, ADAPTER_PATH).eval()

    # Load the trained classification head (PEFT does not save this automatically)
    score_state = torch.load(score_path, map_location="cpu")
    _model.base_model.model.score.load_state_dict(score_state)


def _infer(texts: list[str]) -> list[str]:
    enc = _tok(
        [build_prompt(t) for t in texts],
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512,
    ).to(_device)
    with torch.no_grad():
        logits = _model(**enc).logits   # (batch, 3)
    return [_LABELS[i] for i in logits.argmax(-1).tolist()]


def predict(text: str) -> str:
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts: list[str], batch_size: int = 16) -> list[str]:
    """True batch inference — faster than SFT/Base methods."""
    if _model is None:
        setup()
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_infer(texts[i : i + batch_size]))
    return out
