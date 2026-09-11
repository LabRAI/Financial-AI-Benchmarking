"""Torch-free dummy method: keyword lexicon. Exercises the harness end to end on any machine.
    FF_NO_CONDA=1 FF_METHOD_FILE=examples/method_dummy.py experiments/run_one.sh 00_smoke dummy untuned_base FF_MAX_EXAMPLES=200 FF_PROD_N=50
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "dummy"
KLASS = "frozen"
TIER = "baseline"
RECIPE = None
TRAINING_GPU_HOURS = 0.0
_POS = ("rise", "rose", "up", "profit", "growth", "beat", "record", "gain", "strong", "approv")
_NEG = ("fall", "fell", "down", "loss", "drop", "cut", "weak", "decline", "miss", "warn")


def setup():
    pass


def predict(text):
    t = text.lower()
    p = sum(w in t for w in _POS); n = sum(w in t for w in _NEG)
    ff.STATS.add(prompt_tokens=len(t.split()), generated_tokens=1, model_calls=1)
    return "positive" if p > n else "negative" if n > p else "neutral"


def predict_batch(texts, batch_size=32):
    return [predict(t) for t in texts]
