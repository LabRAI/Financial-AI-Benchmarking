#!/usr/bin/env python3
"""Summarize seed 42 and three robustness seeds for the small encoder."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from reviews_common import atomic_csv, atomic_json, atomic_write_text, provenance  # noqa: E402


def main() -> None:
    results = ROOT / "results_v2/10_reviews"
    output = results / "g5_small_encoder"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (42, 1, 2, 3):
        run = results / f"g5_small_encoder_s{seed}"
        if not (run / "DONE").exists():
            raise RuntimeError(f"missing G5 seed {seed}")
        q = json.loads((run / "quality.json").read_text())
        p = json.loads((run / "production.json").read_text())
        rows.append({"seed": seed, "macro_f1": q["macro_f1"], "weighted_f1": q["weighted_f1"],
                     "accuracy": q["accuracy"], "p50_ms": p["latency"]["p50_ms"],
                     "qps_b1": p["throughput_by_batch"]["b1"]["queries_per_sec"],
                     "qps_b8": p["throughput_by_batch"]["b8"]["queries_per_sec"],
                     "qps_b32": p["throughput_by_batch"]["b32"]["queries_per_sec"],
                     "train_cost_usd": p["cost"]["training_cost_usd"],
                     "cost_per_query_usd": p["cost"]["inference_cost_per_query_usd"]})
    atomic_csv(output / "seeds.csv", rows, tuple(rows[0]))
    atomic_json(output / "summary.json", provenance(ROOT, {
        "primary_seed": 42, "primary_table3_row": rows[0],
        "mean_macro_f1": float(np.mean([r["macro_f1"] for r in rows])),
        "std_macro_f1": float(np.std([r["macro_f1"] for r in rows], ddof=1)),
        "n_seeds": len(rows)}))
    atomic_write_text(output / "DONE", "G5 summary complete\n")
    print(f"G5 summary: {output}")


if __name__ == "__main__":
    main()
