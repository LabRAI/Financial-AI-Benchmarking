"""Normalize every available raw source into data/normalized/<dataset>.jsonl.

Skips a source whose raw folder is absent, so it is safe to run with a subset
downloaded. Run from the `pipeline/` directory:
    cd pipeline && python normalize_all.py
"""
from pathlib import Path
from normalizers import fpb, fiqa, tfns, sentfin, biopharma
from normalizers.base import write_jsonl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
NORM = ROOT / "data" / "normalized"

MODULES = [fpb, fiqa, tfns, sentfin, biopharma]


def main():
    for mod in MODULES:
        rows = mod.normalize(RAW)
        if not rows:
            print(f"skip {mod.DATASET}  (no raw data found)")
            continue
        write_jsonl(rows, NORM / f"{mod.DATASET}.jsonl")
        print(f"normalized {mod.DATASET}: {len(rows)} records")


if __name__ == "__main__":
    main()
