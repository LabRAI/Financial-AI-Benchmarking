"""METHOD — HAD, Heterogeneous multi-Agent Discussion (Xing 2024/2025, arXiv:2401.05799).
KLASS=frozen.  ** The paper text says "seven agents"; the method has FIVE + one summative. **

Five specialised agents each analyse the text while attending to one FSA error type (irrealis
mood, rhetoric, speaker-vs-third-party, aspect, unsaid references); a summative agent reads the
five opinions and emits the label (NOT a majority vote — per the paper). 6 model calls per query.
Greedy decoding. This is the single canonical implementation (the old method_had.py at the branch
root, which used different prompts and token limits, has been removed).

Knobs (env):  HAD_AGENTS (1..5, default 5: first N agents in the list below)
              HAD_AGENT_TOKENS (128)  HAD_SUMM_TOKENS (16)
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "had"
KLASS = "frozen"
TIER = "inference"
RECIPE = None
TRAINING_GPU_HOURS = 0.0

N_AGENTS = max(1, min(5, ff.env("HAD_AGENTS", 5, int)))
AGENT_TOK = ff.env("HAD_AGENT_TOKENS", 128, int)
SUMM_TOK = ff.env("HAD_SUMM_TOKENS", 16, int)

_BASE_INSTR = ("You are a financial sentiment analyst. Analyze the sentiment expressed by "
               "the following financial text toward the relevant financial entity, event, "
               "or market, and briefly explain your reasoning.")
_AGENTS = (
    ("mood", "Please pay special attention to any irrealis mood used "
             "(hypothetical, conditional, or not-yet-realized statements)."),
    ("rhetoric", "Please pay special attention to any rhetorics used "
                 "(sarcasm, negative assertion, irony, etc.)."),
    ("dependency", "Please focus on the sentiment of the speaker, not that of a third party."),
    ("aspect", "Please focus on the sentiment toward the main stock ticker/tag/topic, "
               "not other entities mentioned in the text."),
    ("reference", "Please pay special attention to time expressions, prices, and other "
                  "unsaid facts that may affect the sentiment."),
)[:N_AGENTS]
_SUMM_SYSTEM = ("You are a senior financial sentiment analyst. Several expert analysts have "
                "given their opinions on a financial text. Weigh their opinions and decide "
                "the overall sentiment.")

_tok = _model = None


def setup():
    global _tok, _model
    ff.set_seed()
    _tok, _model = ff.load_causal()


def _infer(texts):
    # one batched generate() per agent (all texts), then one batched summative call
    opinions = [[] for _ in texts]
    for name, line in _AGENTS:
        prompts = [ff.chat_prompt(_tok, f'Financial text: "{t}"', system=_BASE_INSTR + " " + line)
                   for t in texts]
        outs = ff.generate(_tok, _model, prompts, max_new_tokens=AGENT_TOK, do_sample=False)
        for i, o in enumerate(outs):
            opinions[i].append((name, o.strip()))
    prompts = []
    for t, ops in zip(texts, opinions):
        block = "\n".join(f"- Expert ({n}): {o}" for n, o in ops)
        user = (f'Considering this message: "{t}"\n\nand additional opinions from experts:\n'
                f"{block}\n\nWhat is the overall sentiment? Answer with exactly one word: "
                "positive, negative, or neutral.")
        prompts.append(ff.chat_prompt(_tok, user, system=_SUMM_SYSTEM))
    outs = ff.generate(_tok, _model, prompts, max_new_tokens=SUMM_TOK, do_sample=False,
                       max_length=4096)
    return [ff.parse_label(o, "first") for o in outs]


def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=8):
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size or 8):
        out.extend(_infer(chunk))
    return out
