"""METHOD — FinGPT LoRA+RLSP (Liu et al. 2023) on the shared base.  KLASS=adapted.

Same generative instruction-tuning recipe as Instruct-FinGPT, but trained AND served as
QLoRA in 4-bit (nf4, double-quant, bf16 compute) — FinGPT's documented low-resource setting.
That is the one controlled difference between this row and instruct_fingpt; before this change
the two branches were byte-identical and the pair was a duplicate run, not two methods.
The RLSP (stock-price RL) stage is a trading objective with no counterpart on the sentiment
control set and is documented as reduced out.

Knobs (env):  FF_CKPT  FF_BASE  FF_SEED ;  FF_PRECISION overrides the 4-bit default
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "fingpt"
KLASS = "adapted"
TIER = "pe-tuning"
PRECISION = ff.env("FF_PRECISION", "int4")
RECIPE = dict(recipe="gen", precision="int4", epochs=2, bs=8, grad_accum=1, lr=1e-4,
              warmup_ratio=0.03, scheduler="cosine", max_length=160, lora_r=16, lora_alpha=32,
              lora_dropout=0.05, lora_targets="q_proj,k_proj,v_proj,o_proj", select_best=False)
TRAINING_GPU_HOURS = 0.0

INSTRUCTION = ("Classify the sentiment of the following financial text as positive, "
               "negative, or neutral. Answer with one word.")
MAX_NEW = ff.env("FF_MAX_NEW", 5, int)
_tok = _model = None


def setup():
    global _tok, _model
    ff.set_seed()
    _tok, _model = ff.load_causal(adapter=ff.ckpt_dir(NAME), p=PRECISION)


def _prompt(text):
    return ff.chat_prompt(_tok, INSTRUCTION + "\n\nText: " + text)


def _infer(texts):
    outs = ff.generate(_tok, _model, [_prompt(t) for t in texts], max_new_tokens=MAX_NEW,
                       do_sample=False)
    return [ff.parse_label(o, "first") for o in outs]


def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=32):
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size or 32):
        out.extend(_infer(chunk))
    return out
