"""FiQA-2018 -> unified records.

Raw format: train.csv / validation.csv / test.csv with columns
    sentence, snippets, target, sentiment_score, aspects, format, label

IMPORTANT: the bundled `label` column is INVERTED vs. our convention
(its label 0 = positive, mean score +0.41). We therefore IGNORE it and derive
the label from the SIGN of `sentiment_score` (the locked decision):
    score > 0 -> positive(2), < 0 -> negative(0), == 0 -> neutral(1).
The continuous score is preserved in meta.sentiment_score (regression track).
`format` (post/headline) becomes genre.
"""
import csv
from pathlib import Path
from .base import record

DATASET = "fiqa_2018"
DIR = "fiqa-2018"
GENRE = {"post": "social", "headline": "headline"}


def _sign(score):
    s = float(score)
    return 2 if s > 0 else (0 if s < 0 else 1)


def normalize(raw_root):
    out = []
    d = Path(raw_root) / DIR
    for fn in ["train.csv", "validation.csv", "test.csv"]:
        p = d / fn
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            text = r.get("sentence")
            sc = r.get("sentiment_score")
            if not text or sc in (None, ""):
                continue
            try:
                sc = float(sc)
            except ValueError:
                continue
            out.append(record(
                DATASET, text, _sign(sc),
                genre=GENRE.get((r.get("format") or "").strip(), "news"),
                meta={"sentiment_score": sc,
                      "aspect": (r.get("target") or None),
                      "orig_split": p.stem},
            ))
    return out
