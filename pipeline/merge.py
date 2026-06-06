"""Merge normalized sources into the unified control set.

Steps (order matters):
  1. load all data/normalized/*.jsonl
  2. keep CORE sources only (opt-in sources require --include-optin)
  3. dedup (exact + near-dup via normalized text key) and DROP label conflicts
     -- done BEFORE splitting so near-duplicates cannot straddle train/test
  4. re-split 80/10/10, stratified by (label_id, dataset)
  5. write data/merged/merged.{train,val,test}.jsonl + print a stats summary

Run from the `pipeline/` directory:
    cd pipeline && python merge.py                 # CORE control
    cd pipeline && python merge.py --include-optin  # + tagged opt-in subsets
"""
import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from normalizers.base import norm_key, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
NORM = ROOT / "data" / "normalized"
MERGED = ROOT / "data" / "merged"
SEED = 20260605

# Default CORE control: broad-coverage, genuinely ternary, no single source dominates.
CORE = {"financial_phrasebank", "fiqa_2018", "tfns", "sentfin_1_0", "biopharma_dive"}


def load():
    recs = []
    for p in sorted(NORM.glob("*.jsonl")):
        for r in read_jsonl(p):
            r["_core"] = r["dataset"] in CORE
            recs.append(r)
    return recs


def dedup_and_resolve(recs):
    by_key = defaultdict(list)
    for r in recs:
        by_key[norm_key(r["text"])].append(r)
    kept, dups, conflicts = [], 0, 0
    for group in by_key.values():
        if len({r["label_id"] for r in group}) > 1:
            conflicts += 1          # same text, disagreeing labels -> drop
            continue
        dups += len(group) - 1
        kept.append(group[0])
    return kept, dups, conflicts


def stratified_split(recs, ratios=(0.8, 0.1, 0.1)):
    rng = random.Random(SEED)
    buckets = defaultdict(list)
    for r in recs:
        buckets[(r["label_id"], r["dataset"])].append(r)
    out = {"train": [], "val": [], "test": []}
    for items in buckets.values():
        rng.shuffle(items)
        n = len(items)
        n_tr = int(n * ratios[0])
        n_va = int(n * ratios[1])
        for r in items[:n_tr]:
            r["split"] = "train"; out["train"].append(r)
        for r in items[n_tr:n_tr + n_va]:
            r["split"] = "val"; out["val"].append(r)
        for r in items[n_tr + n_va:]:
            r["split"] = "test"; out["test"].append(r)
    return out


def finalize(rows):
    for r in rows:
        r.pop("_core", None)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-optin", action="store_true",
                    help="include opt-in sources (StockSen, CMC, BioPharma-Dive, ...)")
    args = ap.parse_args()

    recs = load()
    if not args.include_optin:
        recs = [r for r in recs if r["_core"]]
    if not recs:
        print("No normalized records found. Run normalize_all.py first.")
        return

    kept, dups, conflicts = dedup_and_resolve(recs)
    splits = stratified_split(kept)

    import csv
    csv_cols = ["id", "text", "label", "label_id", "dataset", "split"]
    for name, rows in splits.items():
        rows = finalize(rows)
        write_jsonl(rows, MERGED / f"merged.{name}.jsonl")
        # flat convenience CSV (core columns only; full record incl. meta is in the jsonl)
        with open(MERGED / f"merged.{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    print(f"input={len(recs)}  kept={len(kept)}  "
          f"dropped_dups={dups}  dropped_conflicts={conflicts}")
    for name, rows in splits.items():
        by_label = Counter(r["label"] for r in rows)
        by_src = Counter(r["dataset"] for r in rows)
        print(f"  {name:5s} n={len(rows):6d}  labels={dict(by_label)}  sources={dict(by_src)}")


if __name__ == "__main__":
    main()
