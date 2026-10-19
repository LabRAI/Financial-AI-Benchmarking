"""G4: the untuned-base three-shot prompt with SEntFiN train demonstrations.

The class order, task sentence, and prediction by label-token scores match the
existing fixed three-shot untuned base. Only demonstration texts change.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import ffcommon as ff

NAME = "g4_sentfin_three_shot"
KLASS = "frozen"
TIER = "baseline"
RECIPE = None

_tokenizer = None
_model = None
_ids = None
_demos = None


def choose_demos(pool: list[dict], seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    demos = []
    for label in ("negative", "neutral", "positive"):
        candidates = sorted((r for r in pool if r["dataset"] == "sentfin_1_0" and r["label"] == label),
                            key=lambda r: str(r["id"]))
        if not candidates:
            raise RuntimeError(f"missing SEntFiN train examples for {label}")
        selected = rng.choice(candidates)
        demos.append({"id": selected["id"], "text": selected["text"], "label": label})
    return demos


def prompt(text: str, demos: list[dict]) -> str:
    lines = ["Classify the financial sentiment of the text as negative, neutral, or positive.\n"]
    for example in demos:
        lines.extend((f"Text: {example['text']}", f"Sentiment: {example['label']}\n"))
    lines.extend((f"Text: {text}", "Sentiment:"))
    return "\n".join(lines)


def setup() -> None:
    global _tokenizer, _model, _ids, _demos
    _demos = choose_demos(ff.load_jsonl("data/merged/merged.train.jsonl"))
    manifest_path = os.environ.get("FF_G4_DEMO_MANIFEST")
    if manifest_path:
        path = Path(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"seed": 42, "source": "sentfin_1_0",
                                    "split": "train", "demos": _demos}, indent=2) + "\n")
    _tokenizer, _model = ff.load_causal()
    _ids = ff.label_token_ids(_tokenizer)


def predict(text: str) -> str:
    if _model is None:
        setup()
    return ff.logit_score(_tokenizer, _model, [prompt(text, _demos)], _ids)[0]


def predict_batch(texts: list[str], batch_size: int = 8) -> list[str]:
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size):
        out.extend(ff.logit_score(_tokenizer, _model, [prompt(t, _demos) for t in chunk], _ids))
    return out
