"""Paper 4 — Luo & Gong (2401.05215) — Method 2: SFT (LoRA fine-tuned).

Loads Meta-Llama-3.1-8B + the LoRA adapter produced by train_sft.py.
Uses the same logit-scoring inference as method_base.py for consistency.

Prerequisite: run train_sft.py first, then set ADAPTER_PATH below (or via env var).

Run on CARC (A100):
    python eval/evaluate.py   --method method_sft.py --name luo-gong-sft
    python eval/production.py --method method_sft.py --name luo-gong-sft --gpu-cost-per-hour 1.50
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

NAME = "luo-gong-sft"
KLASS = "tuning"
# Update this after training. Wall-clock GPU-hours from train_sft.py run on A100.
TRAINING_GPU_HOURS = 0.0

_MODEL_ID    = "meta-llama/Meta-Llama-3.1-8B"
ADAPTER_PATH = os.environ.get("SFT_ADAPTER_PATH", "checkpoints/sft")

_LABELS = ["negative", "neutral", "positive"]

_tok = _model = _device = None
_label_ids: list[int] = []


def build_prompt(text: str) -> str:
    """Inference prefix — must match train_sft.py exactly."""
    return f"Text: {text}\nSentiment:"


def setup():
    global _tok, _model, _device, _label_ids
    if not os.path.isdir(ADAPTER_PATH):
        raise FileNotFoundError(
            f"LoRA adapter not found at '{ADAPTER_PATH}'. "
            "Run train_sft.py first, or set the SFT_ADAPTER_PATH env var."
        )
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _tok = AutoTokenizer.from_pretrained(ADAPTER_PATH)
    _tok.pad_token = _tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    _model = PeftModel.from_pretrained(base, ADAPTER_PATH).eval()

    _label_ids = []
    for lbl in _LABELS:
        ids = _tok.encode(" " + lbl, add_special_tokens=False)
        if not ids:
            ids = _tok.encode(lbl, add_special_tokens=False)
        _label_ids.append(ids[0])


def _infer(texts: list[str]) -> list[str]:
    results = []
    for text in texts:
        prompt = build_prompt(text)
        enc = _tok(prompt, return_tensors="pt").to(_device)
        with torch.no_grad():
            out = _model(**enc)
        next_logits = out.logits[0, -1, :]
        scores = next_logits[_label_ids]
        results.append(_LABELS[scores.argmax().item()])
    return results


def predict(text: str) -> str:
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts: list[str], batch_size: int = 8) -> list[str]:
    if _model is None:
        setup()
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_infer(texts[i : i + batch_size]))
    return out
