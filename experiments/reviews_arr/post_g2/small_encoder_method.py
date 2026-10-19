"""G5 full fine-tuning encoder baseline, served by the common evaluation harness."""
from __future__ import annotations

import ffcommon as ff

NAME = "g5_small_encoder"
KLASS = "adapted"
TIER = "small-encoder"
RECIPE = {"recipe": "seqcls", "full": True, "base": "ProsusAI/finbert", "max_length": 256}

_tok = None
_model = None


def setup() -> None:
    global _tok, _model
    _tok, _model = ff.load_seqcls(base=ff.base_id(), adapter=ff.ckpt_dir(NAME), num_labels=3)


def predict(text: str) -> str:
    if _model is None:
        setup()
    return ff.seqcls_predict(_tok, _model, [text], max_length=256)[0]


def predict_batch(texts: list[str], batch_size: int = 32) -> list[str]:
    if _model is None:
        setup()
    out = []
    for group in ff.chunks(texts, batch_size):
        out.extend(ff.seqcls_predict(_tok, _model, group, max_length=256))
    return out
