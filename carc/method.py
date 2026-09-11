"""METHOD — FinBERT-LC (Atsiwo 2024) on the shared base.  KLASS=adapted.

Same LoRA sequence-classification recipe as biofinbert plus FinBERT-LC's synthetic long-sentence
augmentation: 2,000 extra training records per label, each the concatenation of two random
same-label train sentences (generated from the control set, never imported). Synthetic data is
the ONE controlled difference between this row and biofinbert. BERT-specific NSP pretraining
drops out under the fixed-base rule.

Knobs (env):  FF_CKPT  FF_BASE  FF_PRECISION  FF_SEED"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "finbert_lc"
KLASS = "adapted"
TIER = "head-tuning"
PRECISION = ff.precision()
RECIPE = dict(recipe="seqcls", prompt_style="raw", max_length=128, synthetic=2000, epochs=2, bs=8,
              grad_accum=1, lr=1e-4, warmup_ratio=0.03, scheduler="cosine", lora_r=16, lora_alpha=32,
              lora_dropout=0.05, lora_targets="q_proj,k_proj,v_proj,o_proj", select_best=True)
TRAINING_GPU_HOURS = 0.0   # read from <FF_CKPT>/training_meta.json by the harness

MAX_LEN = RECIPE["max_length"]
_tok = _model = None


def _text(t):
    return f"Text: {t}\nSentiment:" if RECIPE["prompt_style"] == "prefix" else t


def setup():
    global _tok, _model
    ff.set_seed()
    _tok, _model = ff.load_seqcls(adapter=ff.ckpt_dir(NAME), p=PRECISION)


def predict(text):
    if _model is None:
        setup()
    return ff.seqcls_predict(_tok, _model, [_text(text)], max_length=MAX_LEN)[0]


def predict_batch(texts, batch_size=32):
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size or 32):
        out.extend(ff.seqcls_predict(_tok, _model, [_text(t) for t in chunk], max_length=MAX_LEN))
    return out
