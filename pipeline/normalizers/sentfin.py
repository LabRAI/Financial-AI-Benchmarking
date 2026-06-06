"""SEntFiN 1.0 -> unified records.

Raw format: SEntFiN-v1.1.csv with columns S No., Title, Decisions, Words.
`Decisions` is an entity->sentiment dict, e.g. {"SpiceJet": "neutral"}.
A headline may carry several entities with differing sentiment, so per the
locked decision we keep SINGLE-ENTITY headlines only (unambiguous sentence-level
label). Multi-entity headlines are dropped (even if they agree) unless
INCLUDE_MULTI_AGREE is set. License: confirm from source before publishing.
"""
import ast
import csv
import json
from pathlib import Path
from .base import record, NAME2ID

DATASET = "sentfin_1_0"
FILE = ("SEntFiN_1", "SEntFiN-v1.1.csv")
INCLUDE_MULTI_AGREE = False  # locked: single-entity only


def _parse(d):
    try:
        return json.loads(d)
    except Exception:
        try:
            return ast.literal_eval(d)
        except Exception:
            return {}


def normalize(raw_root):
    out = []
    p = Path(raw_root).joinpath(*FILE)
    if not p.exists():
        return out
    for r in csv.DictReader(open(p, encoding="utf-8")):
        title = r.get("Title")
        dec = _parse(r.get("Decisions", ""))
        if not title or not dec:
            continue
        sentiments = {str(v).strip().lower() for v in dec.values()}
        single = len(dec) == 1
        if single or (INCLUDE_MULTI_AGREE and len(sentiments) == 1):
            lab = next(iter(sentiments))
            if lab not in NAME2ID:
                continue
            entities = list(dec.keys())
            out.append(record(
                DATASET, title, NAME2ID[lab], genre="headline",
                meta={"entity": entities[0] if single else None,
                      "n_entities": len(dec),
                      "orig_label": lab},
            ))
    return out
