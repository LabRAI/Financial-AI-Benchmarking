"""Paper 3 — Konstantinidis et al. (2403.12285) — FinLlama.

Loads Meta-Llama-3.1-8B in 8-bit + LoRA adapter + SoftMax classification
head produced by train_finllama.py.

Key distinction from Paper 4 ClassHead: 8-bit quantisation (bitsandbytes)
allows the model to run on a 40 GB A100 instead of 80 GB. LoRA is also
smaller (r=8, q/v only vs r=16, all layers) matching the paper's 4.2M
trainable parameter count.

Supports true batch inference via predict_batch().

Prerequisite: run train_finllama.py first.
Set ADAPTER_PATH below or via FINLLAMA_ADAPTER_PATH env var.

Run on CARC (A100 40 GB sufficient):
    python eval/evaluate.py   --method method_finllama.py --name finllama
    python eval/production.py --method method_finllama.py --name finllama --gpu-cost-per-hour 1.50
"""
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

NAME = "finllama"
KLASS = "tuning"
# Update after training. Wall-clock GPU-hours from train_finllama.py on A100.
TRAINING_GPU_HOURS = 0.0

_MODEL_ID    = "meta-llama/Meta-Llama-3.1-8B"
ADAPTER_PATH = os.environ.get("FINLLAMA_ADAPTER_PATH", "checkpoints/finllama")

_LABELS = ["negative", "neutral", "positive"]

_tok = _model = _device = None


def build_prompt(text: str) -> str:
    """Must match train_finllama.py exactly."""
    return f"Text: {text}\nSentiment:"


def setup():
    global _tok, _model, _device
    if not os.path.isdir(ADAPTER_PATH):
        raise FileNotFoundError(
            f"FinLlama adapter not found at '{ADAPTER_PATH}'. "
            "Run train_finllama.py first, or set the FINLLAMA_ADAPTER_PATH env var."
        )
    score_path = Path(ADAPTER_PATH) / "score_head.pt"
    if not score_path.exists():
        raise FileNotFoundError(
            f"score_head.pt not found in '{ADAPTER_PATH}'. "
            "Re-run train_finllama.py."
        )

    _device = "cuda" if torch.cuda.is_available() else "cpu"

    _tok = AutoTokenizer.from_pretrained(ADAPTER_PATH)
    _tok.pad_token = _tok.eos_token
    _tok.padding_side = "right"

    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    base = AutoModelForSequenceClassification.from_pretrained(
        _MODEL_ID,
        num_labels=3,
        quantization_config=bnb_config,
        device_map="auto",
    )
    base.config.pad_token_id = _tok.pad_token_id

    _model = PeftModel.from_pretrained(base, ADAPTER_PATH).eval()

    # Load the trained classification head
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
    """True batch inference. 8-bit model fits more in memory; batch_size=16 is safe."""
    if _model is None:
        setup()
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_infer(texts[i : i + batch_size]))
    return out
