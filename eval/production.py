"""Stage 3 — Production-readiness evaluation. UNIVERSAL: works for any method.

Times the SAME predict() the quality script uses, so latency/throughput are
comparable across all methods (run each on the same fixed A100). Measures:
  - latency at batch=1: p50 / p95 / p99 / mean (warm-up discarded)
  - throughput: queries/sec via predict_batch (or looped predict)
  - cost-per-query: gpu_seconds x (A100 $/hr / 3600)   [self-hosted -> time-based]
  - one-time training cost from the method's TRAINING_GPU_HOURS

Usage (run ON the target GPU, e.g. a CARC A100):
    python eval/production.py --method method.py --gpu-cost-per-hour 1.50

Writes results/<name>/production.json.
"""
import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path


def load_method(path):
    spec = importlib.util.spec_from_file_location("method_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--test", default="data/merged/merged.test.jsonl")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=500, help="# sentences for the latency sweep")
    ap.add_argument("--warmup", type=int, default=20, help="latency calls to discard (cold start)")
    ap.add_argument("--reps", type=int, default=3, help="repetitions, averaged")
    ap.add_argument("--gpu-cost-per-hour", type=float, default=1.50,
                    help="pinned cloud-equivalent A100 $/hr for costing")
    args = ap.parse_args()

    m = load_method(args.method)
    if hasattr(m, "setup"):
        m.setup()
    name = args.name or getattr(m, "NAME", "method")

    texts = [r["text"] for r in load_jsonl(args.test)][:args.n]

    # ---- Latency (batch = 1) ----
    lat = []
    for _ in range(args.reps):
        for i, t in enumerate(texts):
            s = time.perf_counter()
            m.predict(t)
            e = time.perf_counter()
            if i >= args.warmup:
                lat.append(e - s)
    lat_ms = [x * 1000 for x in lat]
    latency = {
        "p50_ms": pct(lat_ms, 0.50), "p95_ms": pct(lat_ms, 0.95),
        "p99_ms": pct(lat_ms, 0.99), "mean_ms": statistics.mean(lat_ms),
        "n_samples": len(lat_ms), "batch_size": 1,
    }

    # ---- Throughput (max batching the method supports) ----
    if hasattr(m, "predict_batch"):
        s = time.perf_counter()
        m.predict_batch(texts)
        elapsed = time.perf_counter() - s
        batched = True
    else:
        s = time.perf_counter()
        for t in texts:
            m.predict(t)
        elapsed = time.perf_counter() - s
        batched = False
    throughput = {
        "queries_per_sec": len(texts) / elapsed if elapsed > 0 else None,
        "n_queries": len(texts), "batched": batched,
    }

    # ---- Cost ----
    mean_s = statistics.mean(lat)
    cost_per_query = mean_s * (args.gpu_cost_per_hour / 3600.0)
    training_gpu_hours = float(getattr(m, "TRAINING_GPU_HOURS", 0.0) or 0.0)
    cost = {
        "gpu_cost_per_hour_usd": args.gpu_cost_per_hour,
        "inference_cost_per_query_usd": cost_per_query,
        "gpu_seconds_per_query": mean_s,
        "training_gpu_hours": training_gpu_hours,
        "training_cost_usd": training_gpu_hours * args.gpu_cost_per_hour,
    }

    res = {"method": name, "klass": getattr(m, "KLASS", None),
           "latency": latency, "throughput": throughput, "cost": cost}
    outdir = Path(args.out) / name
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(outdir / "production.json", "w"), indent=2)

    print(f"[{name}]  latency p50={latency['p50_ms']:.2f}ms "
          f"p95={latency['p95_ms']:.2f}ms p99={latency['p99_ms']:.2f}ms")
    print(f"  throughput={throughput['queries_per_sec']:.1f} q/s "
          f"({'batched' if batched else 'unbatched'})")
    print(f"  inference cost/query=${cost_per_query:.6g}  "
          f"training cost=${cost['training_cost_usd']:.4g}")
    print(f"  wrote {outdir/'production.json'}")


if __name__ == "__main__":
    main()
