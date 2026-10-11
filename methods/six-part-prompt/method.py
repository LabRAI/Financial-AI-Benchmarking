"""METHOD — Six-part structured prompt = Financial Attribute Prompting (FAP; Xing, Sentic).
KLASS=frozen.  ** Paper text must cite the FAP paper for this row, not Ahmed et al. 2024 **
(Ahmed et al.'s local/global-context prompt is a different design; this file implements FAP.)

One zero-shot structured prompt that walks the model through six financial-attribute reasoning
steps (semantic, numerical, temporal, comparative, causal, risk) and ends with one label.
Greedy decoding. Generation is long (up to SIX_PART_MAX_NEW_TOKENS), which is the method's
serving cost and is captured by production.py's token accounting.

Knobs (env):  SIX_PART_MAX_NEW_TOKENS  default 256 ;  FF_BASE / FF_PRECISION
"""
import re
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "six_part_prompt"
KLASS = "frozen"
TIER = "prompt-opt"
RECIPE = None
TRAINING_GPU_HOURS = 0.0

MAX_NEW = ff.env("SIX_PART_MAX_NEW_TOKENS", None, int) or ff.env("FF_MAX_NEW", 256, int)

_SIX_PARTS = (
    "1. Semantic Overview: Summarize the overall meaning of the text and the general "
    "tone it expresses toward the relevant financial entity, event, or market.",
    "2. Numerical: Examine any numbers, percentages, ratios, or monetary amounts and "
    "judge whether they signal strong or weak financial performance.",
    "3. Temporal: Consider the time frame (past results, current state, or forward "
    "guidance/outlook) and how it shifts the sentiment.",
    "4. Comparative Analysis: Note any comparisons (vs. prior periods, expectations, or "
    "competitors) and whether they imply improvement or deterioration.",
    "5. Causal: Identify the causes described and their effects, and whether those "
    "consequences are favorable or unfavorable.",
    "6. Risk and Uncertainty: Assess any risk, uncertainty, or warning language and its "
    "impact on the sentiment.",
)
_PREFIX = "Analyze the sentiment of the provided financial text through a structured approach below:"
_SUFFIX = ("Please proceed through these steps, assess holistically, and provide a final "
           "sentiment classification as exactly one of: positive, neutral, or negative. "
           "End your answer with a line 'Final sentiment: <label>'.")
_SYSTEM = ("You are an expert financial sentiment analyst. You reason about a financial "
           "text across several attributes and then output a single sentiment label.")

_tok = _model = None


def setup():
    global _tok, _model
    ff.set_seed()
    _tok, _model = ff.load_causal()


def _prompt(text):
    body = "\n".join((_PREFIX, "", *_SIX_PARTS, "", f'Financial text: "{text}"', "", _SUFFIX))
    return ff.chat_prompt(_tok, body, system=_SYSTEM)


def _parse(g):
    g = g.lower()
    m = re.findall(r"final sentiment\s*:\s*\**\s*(positive|negative|neutral)", g)
    return m[-1] if m else ff.parse_label(g, "last")


def _infer(texts):
    outs = ff.generate(_tok, _model, [_prompt(t) for t in texts], max_new_tokens=MAX_NEW,
                       do_sample=False)
    return [_parse(o) for o in outs]


def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=16):
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size or 16):
        out.extend(_infer(chunk))
    return out
