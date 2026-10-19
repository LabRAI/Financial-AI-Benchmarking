#!/usr/bin/env python3
"""Combine the four G3 checkpoints into one review-ready prior_shift.csv."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from reviews_common import atomic_csv, atomic_json, atomic_write_text, provenance  # noqa: E402


def main() -> None:
    root = ROOT / "results_v2/10_reviews/g3_prior_shift"
    root.mkdir(parents=True, exist_ok=True)
    (root / "DONE").unlink(missing_ok=True)
    rows = []
    fields = None
    for method in ("instruct_fingpt", "biofinbert"):
        for held in ("tfns", "fiqa_2018"):
            run = root / f"{method}_wo_{held}"
            if not (run / "DONE").is_file():
                raise RuntimeError(f"missing G3 result: {run}")
            with (run / "prior_shift.csv").open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if fields is None:
                    fields = reader.fieldnames
                elif reader.fieldnames != fields:
                    raise ValueError(f"G3 columns differ: {run}")
                selection = list(reader)
                if len(selection) != 6:
                    raise ValueError(f"expected six k/draw rows: {run}")
                rows.extend(selection)
    if len(rows) != 24 or fields is None:
        raise RuntimeError("incomplete G3 aggregate")
    atomic_csv(root / "prior_shift.csv", rows, fields)
    atomic_json(root / "manifest.json", provenance(ROOT, {"configs": 4, "rows": len(rows)}))
    atomic_write_text(root / "DONE", "G3 aggregate complete\n")
    print(f"G3 aggregate: {root / 'prior_shift.csv'}")


if __name__ == "__main__":
    main()
