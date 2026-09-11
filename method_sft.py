"""METHOD — Luo & Gong (2024) "SFT" arm on the shared base.  KLASS=adapted.

LoRA SFT on the raw prompt "Text: ...\\nSentiment: <label>" with loss on the label tokens only
(paper-locked: r=16, all seven projections, 3 epochs, bs 4 x accum 4, lr 2e-4, best epoch on
val loss). Inference scores the three label tokens' next-token logits in ONE forward pass —
no generation — so this row is single-pass like the classification heads, and its throughput
is now measured with true batching (the old file looped one example at a time).
FIX: loads FF_BASE (Instruct) in bf16 like every other run.

Knobs (env):  FF_CKPT  FF_BASE  FF_PRECISION  FF_SEED
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "luo_gong_sft"
KLASS = "adapted"
TIER = "head-tuning"
PRECISION = ff.precision()
RECIPE = dict(recipe="logit", max_length=512, epochs=3, bs=4, grad_accum=4, lr=2e-4,
              warmup_ratio=0.05, scheduler="cosine", lora_r=16, lora_alpha=32, lora_dropout=0.05,
              lora_targets="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj", select_best=True)
TRAINING_GPU_HOURS = 0.0

_tok = _model = None
_ids = None


def _prompt(text):
    return f"Text: {text}\nSentiment:"


def setup():
    global _tok, _model, _ids
    ff.set_seed()
    _tok, _model = ff.load_causal(adapter=ff.ckpt_dir(NAME), p=PRECISION)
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
