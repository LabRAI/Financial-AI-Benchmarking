"""Shared helpers for all source normalizers.

Canonical label convention (matches schema.json):
    0 = negative, 1 = neutral, 2 = positive   (monotonic, ascending sentiment)
"""
import hashlib
import json
import re
from pathlib import Path

ID2NAME = {0: "negative", 1: "neutral", 2: "positive"}
NAME2ID = {v: k for k, v in ID2NAME.items()}


def canon_text(t: str) -> str:
    """Collapse whitespace; strip ends. Display form stored in `text`."""
    return re.sub(r"\s+", " ", (t or "").strip())


def norm_key(t: str) -> str:
    """Aggressive key for dedup/conflict detection: lowercase, alnum only."""
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def make_id(dataset: str, text: str) -> str:
    """Deterministic id, schema-safe (^[a-z0-9_]+$)."""
    h = hashlib.sha1((dataset + "|" + norm_key(text)).encode("utf-8")).hexdigest()[:12]
    return f"{dataset}_{h}"


def record(dataset, text, label_id, language="en", genre=None, meta=None):
    """Build one unified record. `split` is assigned later by merge.py
    (we re-split the pool), so the source split goes into meta.orig_split."""
    text = canon_text(text)
    rec = {
        "id": make_id(dataset, text),
        "text": text,
        "label": ID2NAME[int(label_id)],
        "label_id": int(label_id),
        "dataset": dataset,
        "language": language,
    }
    if genre:
        rec["genre"] = genre
    m = {k: v for k, v in (meta or {}).items() if v is not None}
    if m:
        rec["meta"] = m
    return rec


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(rows, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
