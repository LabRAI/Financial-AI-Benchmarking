"""EXAMPLE method file — BioFinBERT (a fine-tuned encoder).

Copy this to your branch as `method.py` and adapt. The only hard requirement is
a `predict(text) -> "negative"|"neutral"|"positive"` function; everything else is
optional. The unified-record -> model-input adapter lives inside predict/_infer.

Run on the cluster (needs the HuggingFace model + a GPU):
    pip install transformers torch
    python eval/evaluate.py   --method examples/method_biofinbert.py --name biofinbert
    python eval/production.py --method examples/method_biofinbert.py --name biofinbert --gpu-cost-per-hour 1.50
"""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NAME = "biofinbert"
KLASS = "tuning"              # "prompt-opt" | "inference" | "tuning"
TRAINING_GPU_HOURS = 0.0      # set to your measured fine-tuning GPU-hours (0 = using released checkpoint)

_MODEL_ID = "daniel-gordon/bioBERT-finetuned-financial-phrasebank"
# Map the model's class ids -> our canonical labels.
# NOTE: undocumented upstream; BioFinBERT mirrors Financial PhraseBank (0=neg,1=neu,2=pos).
# Verify with: AutoConfig.from_pretrained(_MODEL_ID).id2label  -- and fix if needed.
_ID2CANON = {0: "negative", 1: "neutral", 2: "positive"}

_tok = _model = _device = None


def setup():
    global _tok, _model, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _tok = AutoTokenizer.from_pretrained(_MODEL_ID)
    _model = AutoModelForSequenceClassification.from_pretrained(_MODEL_ID).to(_device).eval()


def _infer(texts):
    enc = _tok(texts, return_tensors="pt", truncation=True,
               padding=True, max_length=256).to(_device)
    with torch.no_grad():
        ids = _model(**enc).logits.argmax(-1).tolist()
    return [_ID2CANON[i] for i in ids]


def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=64):
    if _model is None:
        setup()
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_infer(texts[i:i + batch_size]))
    return out
