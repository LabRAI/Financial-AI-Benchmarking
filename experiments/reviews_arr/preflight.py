#!/usr/bin/env python3
"""CPU-only source, data, dependency, and cache preflight for G1/G2."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path


EXPECTED_COUNTS = {"train": 19933, "val": 2487, "test": 2503}
EXPECTED_METHOD_HASHES = {
    "untuned_base_3b": "96ab6fa41d5c0f930459d985693584f60f82ffc5ab57a3a758f64e16c604f0c3",
    "clustering_icl_3b": "c73c89d81adeafd608d1e7b0bc6f1ffcec243341d1716c9b9fbfb89caf91b048",
    "llama_rag_3b": "7d2a757c40ec27efcc277ade97c617ab5086a1ada363986c634c5466289c81ab",
}
MODELS = (
    "meta-llama/Llama-3.1-8B-Instruct",
    "sentence-transformers/all-mpnet-base-v2",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--require-cache", action="store_true")
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="validate committed inputs without checking the CARC environment",
    )
    args = parser.parse_args()
    root = args.repo.resolve()
    errors: list[str] = []
    report: dict[str, object] = {"repo": str(root), "data": {}, "methods": {}, "packages": {}}

    required_files = (
        "analysis/reviews_common.py",
        "analysis/reviews_g1_calibrated_prompting.py",
        "analysis/reviews_g2_frozen_probe.py",
        "experiments/reviews_arr/g1.sbatch",
        "experiments/reviews_arr/g2.sbatch",
        "experiments/reviews_arr/g2_probe.sbatch",
        "experiments/reviews_arr/smoke.sbatch",
        "experiments/reviews_arr/validate_results.py",
        "experiments/reviews_arr/selftest.py",
    )
    for relative in required_files:
        if not (root / relative).is_file():
            errors.append(f"missing required file: {relative}")

    for split, expected in EXPECTED_COUNTS.items():
        path = root / "data" / "merged" / f"merged.{split}.jsonl"
        rows = [json.loads(line) for line in path.open() if line.strip()]
        ids = [str(row["id"]) for row in rows]
        labels = Counter(row["label"] for row in rows)
        sources = Counter(row["dataset"] for row in rows)
        report["data"][split] = {
            "n": len(rows),
            "labels": labels,
            "sources": sources,
            "sha256": sha256(path),
        }
        if len(rows) != expected:
            errors.append(f"{split}: expected {expected} rows, found {len(rows)}")
        if len(ids) != len(set(ids)):
            errors.append(f"{split}: ids are not unique")
        if set(labels) != {"negative", "neutral", "positive"}:
            errors.append(f"{split}: unexpected labels {sorted(labels)}")

    for run, expected_hash in EXPECTED_METHOD_HASHES.items():
        path = root / "results_v2" / "05_scale" / run / "method.used.py"
        actual = sha256(path) if path.is_file() else None
        report["methods"][run] = {"path": str(path.relative_to(root)), "sha256": actual}
        if actual != expected_hash:
            errors.append(f"method snapshot mismatch for {run}: {actual}")

    if not args.source_only:
        for package in (
            "torch",
            "transformers",
            "accelerate",
            "sentence-transformers",
            "scikit-learn",
            "numpy",
            "scipy",
        ):
            try:
                report["packages"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                errors.append(f"missing Python package: {package}")

        scratch = Path(
            os.environ.get(
                "FF_ARR_SCRATCH", f"/scratch2/{os.environ.get('USER', '')}/finfrontier_arr"
            )
        )
        permitted = Path("/scratch2") / os.environ.get("USER", "")
        if permitted not in root.parents or permitted not in scratch.parents:
            errors.append(f"repository and work directory must be under {permitted}")
        scratch.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(scratch).free
        report["scratch"] = {"path": str(scratch), "free_bytes": free}
        if free < 30 * (1 << 30):
            errors.append(f"less than 30 GiB free in {scratch}")
        repo_free = shutil.disk_usage(root).free
        report["result_filesystem"] = {"path": str(root), "free_bytes": repo_free}
        if repo_free < 3 * (1 << 30):
            errors.append(f"less than 3 GiB free for result files under {root}")

    if args.require_cache and not args.source_only:
        from transformers import AutoConfig, AutoTokenizer

        for model in MODELS:
            try:
                AutoConfig.from_pretrained(model, local_files_only=True)
                AutoTokenizer.from_pretrained(model, local_files_only=True)
                report.setdefault("cache", {})[model] = "available"
            except Exception as exc:
                errors.append(f"offline cache unavailable for {model}: {exc}")

    print(json.dumps(report, indent=2, default=dict))
    if errors:
        print("\nPREFLIGHT FAILED", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        raise SystemExit(1)
    print("PREFLIGHT PASS")


if __name__ == "__main__":
    main()
