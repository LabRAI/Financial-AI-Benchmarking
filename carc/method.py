"""METHOD — Instruct-FinGPT (Zhang et al. 2023a) on the shared base.  KLASS=adapted.

Generative LoRA instruction-tuning: the model is trained to OUTPUT the label word given the
FinGPT-style instruction + text (loss on the answer tokens only). Inference = greedy generation
of <= 5 tokens, parsed to a label. The adapter is produced by eval/train_lora.py from RECIPE
below (paper-locked hyperparameters); run_one.sh trains it automatically if FF_CKPT is empty.

Note: FinGPT LoRA+RLSP (branch replicate/fingpt) shares this recipe; it now differs by
training and serving the adapter in 4-bit (QLoRA), which is FinGPT's documented setting.
The RLSP stage is a trading objective with no counterpart on a sentiment control set.

Knobs (env):  FF_CKPT (adapter dir)  FF_BASE  FF_PRECISION  FF_SEED
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "instruct_fingpt"
KLASS = "adapted"
TIER = "prompt-opt"        # survey placement (instruction tuning); behaviorally adapted
PRECISION = ff.precision()
RECIPE = dict(recipe="gen", epochs=2, bs=8, grad_accum=1, lr=1e-4, warmup_ratio=0.03,
              scheduler="cosine", max_length=160, lora_r=16, lora_alpha=32, lora_dropout=0.05,
              lora_targets="q_proj,k_proj,v_proj,o_proj", select_best=False)
TRAINING_GPU_HOURS = 0.0   # read from <FF_CKPT>/training_meta.json by the harness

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
