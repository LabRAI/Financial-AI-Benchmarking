"""METHOD — FinLlama (Konstantinidis / Iacovides et al. 2024) on the shared base.  KLASS=adapted.

SoftMax classification head on the last-token hidden state with a small LoRA (paper-locked:
r=8, alpha=16, q/v only, ~4.2M params), 5 epochs, bs 4 x accum 4, lr 2e-4, weight decay 0.01,
best epoch on val macro-F1. Single forward pass — this is a classification head, NOT an
autoregressive generator (the paper text currently says otherwise).
FIX: loads FF_BASE in bf16 like every other run. The old file hard-coded the non-Instruct base
in 8-bit (bitsandbytes), which is what made its latency 167 ms; FinLlama's 8-bit deployment is
now measured as a controlled variant in experiment 08_precision (finllama_int8).

Knobs (env):  FF_CKPT  FF_BASE  FF_PRECISION  FF_SEED"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "finllama"
KLASS = "adapted"
TIER = "pe-tuning"
PRECISION = ff.precision()
RECIPE = dict(recipe="seqcls", prompt_style="prefix", max_length=512, epochs=5, bs=4, grad_accum=4,
              lr=2e-4, weight_decay=0.01, warmup_ratio=0.05, scheduler="cosine", lora_r=8, lora_alpha=16,
              lora_dropout=0.05, lora_targets="q_proj,v_proj", select_best=True)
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
