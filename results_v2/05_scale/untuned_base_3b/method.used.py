"""METHOD — Untuned base, 3-shot, logit-scored (Luo & Gong 2024 "Base" arm).  KLASS=frozen.

The frozen control for the adapted methods: the SAME shared checkpoint every other run uses
(FF_BASE, default Llama-3.1-8B-Instruct; the old file hard-coded the non-Instruct
Meta-Llama-3.1-8B, which broke the fixed-base rule), a fixed 3-shot prompt (one example per
class, from the FPB train split), and label extraction by scoring the three label tokens'
logits at the next position — one forward pass, no generation.

Knobs (env):  FF_BASE / FF_PRECISION
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "untuned_base"
KLASS = "frozen"
TIER = "baseline"
RECIPE = None
TRAINING_GPU_HOURS = 0.0

_FEW_SHOT = [
    ("The company 's profit totaled Ls 578,100 in H1 2007 , down 30.9 % year-on-year .", "negative"),
    ("The medium-term operative targets of the company remain unchanged .", "neutral"),
    ("Fiskars Brands report net sales of EUR 145.8 mn , up from EUR 138.4 mn .", "positive"),
]
_tok = _model = None
_ids = None


def _prompt(text):
    lines = ["Classify the financial sentiment of the text as negative, neutral, or positive.\n"]
    for t, l in _FEW_SHOT:
        lines += [f"Text: {t}", f"Sentiment: {l}\n"]
    lines += [f"Text: {text}", "Sentiment:"]
    return "\n".join(lines)


def setup():
    global _tok, _model, _ids
    ff.set_seed()
    _tok, _model = ff.load_causal()
    _ids = ff.label_token_ids(_tok)


def predict(text):
    if _model is None:
        setup()
    return ff.logit_score(_tok, _model, [_prompt(text)], _ids)[0]


def predict_batch(texts, batch_size=16):
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size or 16):
        out.extend(ff.logit_score(_tok, _model, [_prompt(t) for t in chunk], _ids))
    return out
