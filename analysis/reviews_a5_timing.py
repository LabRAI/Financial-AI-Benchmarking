#!/usr/bin/env python3
"""A5: inspect the saved two-demo and default six-demo production runs."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from reviews_common import atomic_json, atomic_write_text, provenance  # noqa: E402


def inspect(directory: Path) -> dict:
    production = json.loads((directory / "production.json").read_text())
    env = dict(line.split("=", 1) for line in (directory / "run.env").read_text().splitlines()
                    if "=" in line)
    log_path = directory / "run.log"
    log_lines = log_path.read_text(errors="replace").splitlines() if log_path.is_file() else []
    selected = [line[:500] for line in log_lines
                if re.search(r"(gpu|node|hostname|batch|tokens|throughput|latency)", line, re.I)][:60]
    result = {"directory": str(directory), "gpu_model": production["run_meta"].get("gpu"),
              "hostname": production["run_meta"].get("hostname"),
              "slurm_job_id": production["run_meta"].get("slurm_job_id"),
              "batch_path": {k: v.get("mode") for k, v in production["throughput_by_batch"].items()},
              "qps": {k: v["queries_per_sec"] for k, v in production["throughput_by_batch"].items()},
              "mean_ms": production["latency"]["mean_ms"],
              "p50_ms": production["latency"]["p50_ms"],
              "p95_ms": production["latency"]["p95_ms"],
              "prompt_tokens": production["tokens"]["prompt_tokens_per_query"],
              "generated_tokens": production["tokens"]["generated_tokens_per_query"],
              "reported_cost_usd": production["cost"]["inference_cost_per_query_usd"],
              "recomputed_cost_usd": production["latency"]["mean_ms"] / 1000
                                      * production["cost"]["gpu_cost_per_hour_usd"] / 3600
                                      * production["cost"]["gpus"],
              "max_new_tokens_env": env.get("FF_MAX_NEW"),
              "run_log_present": log_path.is_file(), "run_log_evidence": selected}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results_v2/10_reviews/a5_timing")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)
    root = ROOT / "results_v2"
    two = inspect(root / "07_compute/clustering_icl_k2")
    six = inspect(root / "01_baselines/clustering_icl")
    for item in (two, six):
        if abs(item["reported_cost_usd"] - item["recomputed_cost_usd"]) > 1e-9:
            raise RuntimeError("reported cost does not follow saved mean latency and GPU rate")
    atomic_json(out / "timing_check.json", provenance(ROOT, {
        "two_demo": two, "six_demo": six,
        "finding": "The 2-demo cost follows the observed batch-1 mean latency; its 95th percentile and mean generated tokens exceed the 6-demo run. The saved runs do not establish the cause of this variation.",
        "interpretation_limit": "Check run.log for node details when present; do not replace the measured number without a repeat run."}))
    atomic_write_text(out / "DONE", "A5 checked\n")
    print(f"A5 complete: {out}; run.log found: {two['run_log_present']}, {six['run_log_present']}")


if __name__ == "__main__":
    main()
