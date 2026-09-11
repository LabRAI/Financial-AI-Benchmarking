"""Derived training splits for the ablations. Never touches the test set.

  --loso <source>        leave-one-source-out: train/val without <source>
                         -> data/splits/loso_<source>/{train,val}.jsonl
  --loso all             one directory per source
  --chrono               alias for --loso biopharma_dive (pre-2023 sources only)
  --subsample N --seeds 1,2,3
                         stratified (label x dataset) subsample of N train records per seed
                         -> data/splits/n<N>_s<seed>/train.jsonl  (val = full val)
  --subset N --seed S    stratified N-record subset of the TEST set for expensive sweeps
                         -> data/splits/test_n<N>_s<S>.jsonl

Run from repo root:  python pipeline/make_splits.py --loso all --subsample 100,300,1000,3000,10000 --seeds 1,2,3
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MERGED = ROOT / "data" / "merged"
OUT = ROOT / "data" / "splits"
SOURCES = ["financial_phrasebank", "fiqa_2018", "tfns", "sentfin_1_0", "biopharma_dive"]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def dump(recs, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {p.relative_to(ROOT)}  n={len(recs)}")


def stratified(recs, n, seed):
    """Proportional allocation by (label, dataset), at least one per non-empty cell."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for r in recs:
        buckets[(r["label"], r["dataset"])].append(r)
    total = len(recs)
    out = []
    for key, items in sorted(buckets.items()):
        rng.shuffle(items)
        k = max(1, round(n * len(items) / total)) if n < total else len(items)
        out.extend(items[:k])
    rng.shuffle(out)
    return out[:n] if n < total else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loso", default=None)
    ap.add_argument("--chrono", action="store_true")
    ap.add_argument("--subsample", default=None, help="comma list of N")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    train = load(MERGED / "merged.train.jsonl")
    val = load(MERGED / "merged.val.jsonl")
    test = load(MERGED / "merged.test.jsonl")

    losos = []
    if a.chrono:
        losos.append("biopharma_dive")
    if a.loso:
        losos += SOURCES if a.loso == "all" else [a.loso]
    for src in dict.fromkeys(losos):
        assert src in SOURCES, src
        d = OUT / f"loso_{src}"
        dump([r for r in train if r["dataset"] != src], d / "train.jsonl")
        dump([r for r in val if r["dataset"] != src], d / "val.jsonl")
        json.dump({"holdout": src, "n_train": sum(r["dataset"] != src for r in train)},
                  open(d / "meta.json", "w"), indent=2)

    if a.subsample:
        for n in [int(x) for x in a.subsample.split(",")]:
            for s in [int(x) for x in a.seeds.split(",")]:
                d = OUT / f"n{n}_s{s}"
                dump(stratified(train, n, s), d / "train.jsonl")
                dump(val, d / "val.jsonl")

    if a.subset:
        dump(stratified(test, a.subset, a.seed), OUT / f"test_n{a.subset}_s{a.seed}.jsonl")


if __name__ == "__main__":
    main()
