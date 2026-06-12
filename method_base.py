"""Paper 4 — Luo & Gong (2401.05215) — Method 1: Few-shot prompting (Base).

No fine-tuning. Uses Meta-Llama-3.1-8B with a fixed 3-shot prompt (one example
per class). Label extraction uses logit scoring over the three label tokens at
the first generated position, which is more robust than parsing free-form text
from a base model.

Run on CARC (A100):
    python eval/evaluate.py   --method method_base.py --name luo-gong-base
    python eval/production.py --method method_base.py --name luo-gong-base --gpu-cost-per-hour 1.50
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "luo-gong-base"
KLASS = "inference"
TRAINING_GPU_HOURS = 0.0

_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B"

# Fixed 3-shot examples (one per class), sourced from financial_phrasebank train split.
# Kept short and genre-matched so the base model can continue the pattern cleanly.
_FEW_SHOT = [
    ("The company 's profit totaled Ls 578,100 in H1 2007 , down 30.9 % year-on-year .", "negative"),
    ("The medium-term operative targets of the company remain unchanged .", "neutral"),
    ("Fiskars Brands report net sales of EUR 145.8 mn , up from EUR 138.4 mn .", "positive"),
]

_LABELS = ["negative", "neutral", "positive"]

_tok = _model = _device = None
# Token ids for the first subword of each label (resolved in setup()).
_label_ids: list[int] = []


def _build_prompt(text: str) -> str:
    lines = ["Classify the financial sentiment of the text as negative, neutral, or positive.\n"]
    for ex_text, ex_label in _FEW_SHOT:
        lines.append(f"Text: {ex_text}")
        lines.append(f"Sentiment: {ex_label}\n")
    lines.append(f"Text: {text}")
    lines.append("Sentiment:")
    return "\n".join(lines)


def setup():
    global _tok, _model, _device, _label_ids
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _tok = AutoTokenizer.from_pretrained(_MODEL_ID)
    _model = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    # Resolve the first token id for each label word (with leading space, as in
    # mid-sentence generation). Fall back to no-space encoding if needed.
    _label_ids = []
    for lbl in _LABELS:
        ids_space = _tok.encode(" " + lbl, add_special_tokens=False)
        ids_plain = _tok.encode(lbl, add_special_tokens=False)
        _label_ids.append(ids_space[0] if ids_space else ids_plain[0])


def _infer(texts: list[str]) -> list[str]:
    results = []
    for text in texts:
        prompt = _build_prompt(text)
        enc = _tok(prompt, return_tensors="pt").to(_device)
        with torch.no_grad():
            out = _model(**enc)
        # Score the three label tokens at the next-token position.
        next_logits = out.logits[0, -1, :]          # shape: (vocab_size,)
        scores = next_logits[_label_ids]             # shape: (3,)
        results.append(_LABELS[scores.argmax().item()])
    return results


def predict(text: str) -> str:
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts: list[str], batch_size: int = 8) -> list[str]:
    """Batch inference. Base model runs one-at-a-time due to variable prompt
    lengths; batch_size is kept small to avoid OOM from long prompts."""
    if _model is None:
        setup()
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_infer(texts[i : i + batch_size]))
    return out
