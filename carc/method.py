"""BioFinBERT on the common Llama-3.1-8B base — predict wrapper.

BioFinBERT is BioBERT (a biomedical-domain-pretrained encoder) fine-tuned for financial
sentiment. Per the benchmark's fixed-base-model rule, the technique is applied to
Llama-3.1-8B via a sequence-classification head + LoRA instead of BioBERT — so a score/cost
gap reflects the method, not the base model. BioFinBERT's defining trait, the biomedical
base pretraining, drops out when the base is held fixed; what remains on the control set is
a straight LoRA seq-cls fine-tune (NO synthetic augmentation — that is FinBERT-LC's trick,
which is exactly the one component distinguishing the two tuning methods). See carc/README.md.

The original BioBERT checkpoint is kept only as the optional replication artifact
(replication/MODEL_CARD.md + the committed weights), not the benchmark number.

Loads the LoRA adapter produced by train_biofinbert.py on top of Llama-3.1-8B.
"""
import os
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NAME = "biofinbert"
KLASS = "tuning"
TRAINING_GPU_HOURS = float(os.environ.get("BIOFINBERT_TRAIN_GPU_HOURS", "0") or 0)

BASE = os.environ.get("LLAMA_BASE", "meta-llama/Llama-3.1-8B-Instruct")
ADAPTER = os.environ.get("BIOFINBERT_CKPT", "checkpoints/biofinbert")
_ID2CANON = {0: "negative", 1: "neutral", 2: "positive"}
_tok = _model = _device = None


def setup():
    global _tok, _model, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _tok = AutoTokenizer.from_pretrained(ADAPTER)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=3, torch_dtype=torch.bfloat16)
    base.config.pad_token_id = _tok.pad_token_id
    _model = PeftModel.from_pretrained(base, ADAPTER).to(_device).eval()


def _infer(texts):
    enc = _tok(texts, return_tensors="pt", truncation=True,
               padding=True, max_length=128).to(_device)
    with torch.no_grad():
        ids = _model(**enc).logits.argmax(-1).tolist()
    return [_ID2CANON[i] for i in ids]


def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=32):
    if _model is None:
        setup()
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_infer(texts[i:i + batch_size]))
    return out
