#!/usr/bin/env python3
"""Strict validation for the complete G1/G2 result folders."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))

from reviews_g1_calibrated_prompting import validate_output as validate_g1  # noqa: E402
from reviews_g2_frozen_probe import validate_output as validate_g2  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("g1", "g2", "all"), default="all")
    parser.add_argument("--repo", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.repo.resolve()
    results = root / "results_v2" / "10_reviews"
    report: dict[str, object] = {}

    if args.scope in ("g1", "all"):
        output = results / "g1_calibrated_prompting"
        if not (output / "DONE").is_file():
            raise RuntimeError(f"G1 DONE marker missing: {output}")
        report["g1"] = validate_g1(output, 2487, 2503, (100, 300), (1, 2, 3))

    if args.scope in ("g2", "all"):
        output = results / "g2_frozen_probe"
        if not (output / "DONE").is_file():
            raise RuntimeError(f"G2 DONE marker missing: {output}")
        report["g2"] = validate_g2(
            output=output,
            n_train=19933,
            n_val=2487,
            n_test=2503,
            layers=(8, 16, 24, 32),
            budgets=(100, 300, 1000, "all"),
            draws=(1, 2, 3),
        )

    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"STRICT VALIDATION PASS: {args.scope}")


if __name__ == "__main__":
    main()
