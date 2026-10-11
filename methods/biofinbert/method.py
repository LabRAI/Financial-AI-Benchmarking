"""METHOD — BioFinBERT (Aparicio et al. 2024) on the shared base.  KLASS=adapted.

Under the fixed-base rule BioFinBERT's defining trait — BioBERT's biomedical pretraining —
drops out; what remains on the control set is a plain LoRA sequence-classification head on the
shared base, trained on raw text (max 128 tokens), no augmentation. **Consequently the paper must
not attribute any "biomedical grounding" to this row.** The original BioBERT checkpoint is kept
under replication/ only as an off-control replication artifact.

Recipe: LoRA r=16 alpha=32 on q/k/v/o, 2 epochs, bs 8, lr 1e-4, best epoch on val macro-F1.
Knobs (env):  FF_CKPT  FF_BASE  FF_PRECISION  FF_SEED"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "biofinbert"
KLASS = "adapted"
TIER = "head-tuning"
PRECISION = ff.precision()
RECIPE = dict(recipe="seqcls", prompt_style="raw", max_length=128, epochs=2, bs=8, grad_accum=1,
              lr=1e-4, warmup_ratio=0.03, scheduler="cosine", lora_r=16, lora_alpha=32,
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
