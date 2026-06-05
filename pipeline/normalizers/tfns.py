"""Twitter Financial News Sentiment (TFNS) -> unified records.

Raw format: sent_train.csv / sent_valid.csv with columns text,label (int).
Integer labels are 0=Bearish, 1=Bullish, 2=Neutral (confirmed by distribution:
neutral=2 is the 7.7k majority class). Remap to canonical sentiment:
    0 Bearish -> negative(0), 1 Bullish -> positive(2), 2 Neutral -> neutral(1).
License: MIT.
"""
import csv
from pathlib import Path
from .base import record

DATASET = "tfns"
DIR = "twitter-financial-news-sentiment"
INT2CANON = {0: 0, 1: 2, 2: 1}
ORIG = {0: "Bearish", 1: "Bullish", 2: "Neutral"}


def normalize(raw_root):
    out = []
    d = Path(raw_root) / DIR
    for fn in ["sent_train.csv", "sent_valid.csv"]:
        p = d / fn
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            text = r.get("text")
            try:
                li = int(r["label"])
            except (KeyError, ValueError, TypeError):
                continue
            if not text or li not in INT2CANON:
                continue
            out.append(record(
                DATASET, text, INT2CANON[li], genre="social",
                meta={"orig_label": ORIG[li],
                      "orig_split": p.stem.replace("sent_", "")},
            ))
    return out
