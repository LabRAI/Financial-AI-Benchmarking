#!/usr/bin/env python3
"""A4: flag shared company identifiers or near-duplicate train/test stories.

Company extraction is a conservative rule (tickers, FiQA aspect tickers, and
capitalized names with an organization suffix). The rule and every flag are
saved so a human can audit false positives and missed standalone names.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from reviews_common import L2I, atomic_csv, atomic_json, atomic_jsonl, atomic_write_text, load_jsonl, provenance  # noqa: E402
from reviews_post_g2_cpu import ADAPTED, FROZEN, Archive  # noqa: E402

TICKER = re.compile(r"(?<![\w])\$([A-Za-z]{1,6})\b")
ORG = re.compile(r"\b((?:[A-Z][a-zA-Z&.'-]+\s+){1,4}"
                 r"(?:Corporation|Corp\.?|Inc\.?|Ltd\.?|LLC|PLC|Plc|Group|Bank|Motors|Holdings))\b")


def keys(record: dict) -> set[str]:
    text = record["text"]
    out = {"ticker:" + match.upper() for match in TICKER.findall(text)}
    aspect = str(record.get("meta", {}).get("aspect") or "")
    if re.fullmatch(r"[A-Z]{1,6}", aspect):
        out.add("ticker:" + aspect)
    out.update("name:" + re.sub(r"\s+", " ", name.lower()).strip(" .")
               for name in ORG.findall(text))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results_v2/10_reviews/a4_overlap")
    parser.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "DONE").unlink(missing_ok=True)
    train = load_jsonl(ROOT / "data/merged/merged.train.jsonl")
    test = load_jsonl(ROOT / "data/merged/merged.test.jsonl")
    index: dict[str, str] = {}
    for record in train:
        for key in keys(record):
            index.setdefault(key, record["id"])
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(args.model, device="cpu", local_files_only=True,
                                  cache_folder=os.environ.get("HF_HUB_CACHE"))
    train_vectors = encoder.encode([r["text"] for r in train], batch_size=128,
                                   normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=True).astype(np.float32)
    test_vectors = encoder.encode([r["text"] for r in test], batch_size=128,
                                  normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=True).astype(np.float32)
    flags: list[dict] = []
    for start in range(0, len(test), 128):
        similarities = test_vectors[start:start+128] @ train_vectors.T
        nearest = np.argmax(similarities, axis=1)
        best = np.max(similarities, axis=1)
        for local, (j, cosine) in enumerate(zip(nearest, best)):
            record = test[start + local]
            matches = sorted(keys(record) & index.keys())
            story = bool(cosine > 0.9)
            flags.append({"id": record["id"], "dataset": record["dataset"],
                          "company_keys": matches, "company_match_train_id": index[matches[0]] if matches else None,
                          "nearest_story_train_id": train[int(j)]["id"],
                          "nearest_story_cosine": float(cosine), "story_overlap": story,
                          "flagged": bool(matches or story)})
        print(f"A4 overlap {min(start+128, len(test))}/{len(test)}", flush=True)
    assert len(flags) == 2503
    atomic_jsonl(output / "flags.jsonl", flags)
    clean = np.asarray([not f["flagged"] for f in flags])
    if clean.sum() < 10:
        raise RuntimeError("too few unflagged test sentences; inspect flags.jsonl")
    archive = Archive(ROOT / "results_v2")
    gold = archive.gold
    f1 = lambda actual, predicted: float(f1_score(actual, predicted, labels=[0, 1, 2],
                                                   average="macro", zero_division=0))
    rows = []
    details = {}
    for family, names in (("prompting", FROZEN), ("fine_tuning", ADAPTED)):
        preds = [archive.prediction("01_baselines", name) for name in names]
        all_scores = {name: f1(gold, p) for name, p in zip(names, preds)}
        clean_scores = {name: f1(gold[clean], p[clean]) for name, p in zip(names, preds)}
        details[family] = {"all": all_scores, "unflagged": clean_scores}
        rows.append({"family": family, "share_flagged": float(1 - clean.mean()),
                     "f1_all": float(np.mean(list(all_scores.values()))),
                     "f1_unflagged": float(np.mean(list(clean_scores.values()))),
                     "n_unflagged": int(clean.sum()), "n_test": len(test)})
    atomic_csv(output / "overlap.csv", rows,
               ("family", "share_flagged", "f1_all", "f1_unflagged", "n_unflagged", "n_test"))
    atomic_json(output / "manifest.json", provenance(ROOT, {
        "model": args.model, "threshold": "cosine > 0.9", "n_train": len(train),
        "company_rule": "ticker, FiQA aspect ticker, or organization-suffix proper name; conservative heuristic",
        "family_methods": {"prompting": FROZEN, "fine_tuning": ADAPTED},
        "method_scores": details}))
    atomic_write_text(output / "DONE", "A4 complete\n")
    print(f"A4 complete: {output}; share flagged={1-clean.mean():.3f}")


if __name__ == "__main__":
    main()
