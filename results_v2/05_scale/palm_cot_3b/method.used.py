"""METHOD — PaLM CoT (Deng et al. 2023) on the shared base.  KLASS=frozen.

Multi-path chain-of-thought with majority vote (self-consistency), few-shot, reasoning about
the stock-price expectation then mapping to a label. No released code; reconstructed. The
student-distillation stage of the paper is a deployment optimization outside the controlled
inference-class comparison.

Sampling is intrinsic to self-consistency (paths must differ), so this method samples at
PALM_COT_TEMP regardless of FF_DECODING. PALM_COT_PATHS=1 is the single-path control
(greedy when paths=1 and FF_DECODING=greedy).

Knobs (env):  PALM_COT_PATHS (8)  PALM_COT_TEMP (0.7)  FF_MAX_NEW (120)
"""
import collections
import re
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "palm_cot"
KLASS = "frozen"
TIER = "inference"
RECIPE = None
TRAINING_GPU_HOURS = 0.0

N_PATHS = ff.env("PALM_COT_PATHS", 8, int)
TEMPERATURE = ff.env("PALM_COT_TEMP", 0.7, float)
MAX_NEW = ff.env("FF_MAX_NEW", 120, int)

INSTR = ("You are a financial sentiment classifier. For each financial post, reason "
         "briefly about whether the company's stock price is likely to go up, down, or "
         "stay flat, then give the sentiment. End your answer with exactly one of: "
         "'Answer: positive', 'Answer: negative', or 'Answer: neutral'.")
DEMOS = [
    ("Company X reported record quarterly profit, beating analyst expectations.",
     "Record profit beating expectations should push the stock up. Answer: positive"),
    ("The firm slashed its full-year guidance and warned of weak demand.",
     "Cut guidance and a weak-demand warning suggest the stock is likely to fall. Answer: negative"),
    ("The company announced its quarterly earnings call will be held next Tuesday.",
     "A scheduling announcement carries no directional signal. Answer: neutral"),
    ("Regulators approved the company's flagship drug ahead of schedule.",
     "An early regulatory approval is a positive catalyst likely to lift the stock. Answer: positive"),
    ("The CEO resigned abruptly amid an accounting investigation.",
     "An abrupt CEO exit during an accounting probe is bearish for the stock. Answer: negative"),
    ("The company will relocate its headquarters to a new city next year.",
     "A headquarters relocation has no clear effect on the stock. Answer: neutral"),
]

_tok = _model = None


def setup():
    global _tok, _model
    ff.set_seed()
    _tok, _model = ff.load_causal()


def _parse(out_text):
    m = re.findall(r"answer\s*:\s*(positive|negative|neutral|bullish|bearish)", out_text.lower())
    if m:
        return {"bullish": "positive", "bearish": "negative"}.get(m[-1], m[-1])
    return ff.parse_label(out_text, "last")


def _prompt(text):
    return ff.chat_prompt(_tok, text, system=INSTR, history=DEMOS)


def _infer(texts):
    sample = not (N_PATHS == 1 and ff.decoding() == "greedy")
    prompts = [_prompt(t) for t in texts]
    cap = ff.env("PALM_COT_MAX_SEQS_PER_CALL", 128, int)
    paths_per_call = max(1, min(N_PATHS, cap // max(1, len(texts))))
    votes = [[] for _ in texts]
    for start in range(0, N_PATHS, paths_per_call):
        n_paths = min(paths_per_call, N_PATHS - start)
        outs = ff.generate(
            _tok, _model, prompts, max_new_tokens=MAX_NEW,
            do_sample=sample, temperature=TEMPERATURE, top_p=0.95,
            num_return_sequences=n_paths,
        )
        for i in range(len(texts)):
            begin = i * n_paths
            votes[i].extend(_parse(o) for o in outs[begin:begin + n_paths])
    return [collections.Counter(v).most_common(1)[0][0] for v in votes]

def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=4):
    """batch_size prompts x N_PATHS sequences per generate() call."""
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size or 4):
        out.extend(_infer(chunk))
    return out
