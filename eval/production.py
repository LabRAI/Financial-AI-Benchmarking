"""Stage 3 — Production-readiness evaluation. UNIVERSAL: works for any method.

Times the SAME predict()/predict_batch() the quality script uses, so latency, throughput
and cost are comparable across methods when every method is run on the same GPU with the
same protocol. Protocol (fixed; do not vary per method):
  - latency at batch=1 over --n queries (default 500), --reps repetitions (default 3),
    first --warmup calls of each rep discarded  -> p50 / p95 / p99 / mean
  - throughput at every batch size in --batch-sizes (default 1,8,32) via
    predict_batch(texts, batch_size=b); methods without batching are timed by looping
  - cost-per-query = mean GPU-seconds/query x (--gpu-cost-per-hour / 3600)
  - per-query prompt tokens, generated tokens and model calls (from ffcommon.STATS)
  - one-time training cost from training_meta.json in FF_CKPT (fallback: env / module const)

Usage (run ON the target GPU):
    python eval/production.py --method carc/method.py --name <method> --gpu-cost-per-hour 1.50
Writes <out>/<name>/production.json (superset of the old schema).
"""
import argparse
import importlib.util
import inspect
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffcommon as ff  # noqa: E402


def load_method(path):
    spec = importlib.util.spec_from_file_location("method_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--test", default=os.environ.get("FF_TEST", "data/merged/merged.test.jsonl"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=os.environ.get("FF_RESULTS", "results"))
    ap.add_argument("--n", type=int, default=int(os.environ.get("FF_PROD_N", 500)))
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--batch-sizes", default=os.environ.get("FF_BATCH_SIZES", "1,8,32"))
    ap.add_argument("--gpu-cost-per-hour", type=float, default=float(os.environ.get("FF_GPU_COST", 1.50)))
    ap.add_argument("--gpus", type=int, default=int(os.environ.get("FF_GPUS", 1)),
                    help="GPUs this run occupies; cost scales linearly")
    args = ap.parse_args()

    m = load_method(args.method)
    ff.set_seed()
    if hasattr(m, "setup"):
        m.setup()
    name = args.name or getattr(m, "NAME", "method")
    klass = getattr(m, "KLASS", None)

    texts = [r["text"] for r in ff.load_jsonl(args.test)][:args.n]
    if len(texts) < args.warmup + 10:
        args.warmup = max(0, len(texts) // 5)

    # ---- Latency (batch = 1) with token accounting ----
    lat = []
    ff.STATS.reset()
    for _ in range(args.reps):
        for i, t in enumerate(texts):
            _sync(); s = time.perf_counter()
            m.predict(t)
            _sync(); e = time.perf_counter()
            if i >= args.warmup:
                lat.append(e - s)
    ff.STATS.query_done(len(texts) * args.reps)
    tokens = ff.STATS.snapshot()
    lat_ms = [x * 1000 for x in lat]
    latency = {
        "p50_ms": pct(lat_ms, 0.50), "p95_ms": pct(lat_ms, 0.95),
        "p99_ms": pct(lat_ms, 0.99), "mean_ms": statistics.mean(lat_ms),
        "n_samples": len(lat_ms), "batch_size": 1, "reps": args.reps, "warmup": args.warmup,
    }

    # ---- Throughput at several batch sizes ----
    has_batch = hasattr(m, "predict_batch")
    accepts_bs = False
    if has_batch:
        try:
            accepts_bs = "batch_size" in inspect.signature(m.predict_batch).parameters
        except (TypeError, ValueError):
            accepts_bs = False
    throughput = {}
    for b in [int(x) for x in args.batch_sizes.split(",") if x.strip()]:
        _sync(); s = time.perf_counter()
        if has_batch and accepts_bs:
            m.predict_batch(texts, batch_size=b)
            mode = "batched"
        elif has_batch and b == 1:
            m.predict_batch(texts)
            mode = "batched_default"
        elif b == 1:
            for t in texts:
                m.predict(t)
            mode = "looped"
        else:
            continue                    # method cannot batch at this size
        _sync(); el = time.perf_counter() - s
        throughput[f"b{b}"] = {"queries_per_sec": len(texts) / el if el > 0 else None,
                               "n_queries": len(texts), "mode": mode, "batch_size": b}
    # backward-compatible top-level fields (old schema = best available batch)
    best = max(throughput.values(), key=lambda d: d["queries_per_sec"] or 0) if throughput else None
    throughput_legacy = {"queries_per_sec": best["queries_per_sec"] if best else None,
                         "n_queries": len(texts), "batched": bool(best and best["mode"] != "looped"),
                         "best_batch_size": best["batch_size"] if best else None}

    # ---- Cost ----
    mean_s = statistics.mean(lat)
    rate = args.gpu_cost_per_hour * args.gpus
    cost_per_query = mean_s * (rate / 3600.0)
    tgh = ff.training_gpu_hours(name, getattr(m, "TRAINING_GPU_HOURS", 0.0))
    cost = {
        "gpu_cost_per_hour_usd": args.gpu_cost_per_hour, "gpus": args.gpus,
        "inference_cost_per_query_usd": cost_per_query,
        "gpu_seconds_per_query": mean_s,
        "training_gpu_hours": tgh,
        "training_cost_usd": tgh * args.gpu_cost_per_hour * int(os.environ.get("FF_TRAIN_GPUS", 1)),
        "training_meta": ff.training_meta(ff.ckpt_dir(name)) if klass == "adapted" else None,
    }

    res = {"method": name, "klass": klass, "tier": getattr(m, "TIER", None),
           "latency": latency, "throughput": throughput_legacy, "throughput_by_batch": throughput,
           "tokens": tokens, "cost": cost,
           "config": {"base": ff.base_id(), "precision": getattr(m, "PRECISION", ff.precision()),
                      "ckpt": ff.ckpt_dir(name) if klass == "adapted" else None, "seed": ff.seed(),
                      "test_file": args.test, "n": args.n},
           "run_meta": ff.run_meta()}
    outdir = Path(args.out) / name
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(outdir / "production.json", "w"), indent=2)

    print(f"[{name}]  latency p50={latency['p50_ms']:.2f}ms p95={latency['p95_ms']:.2f}ms "
          f"p99={latency['p99_ms']:.2f}ms  tokens/q prompt={tokens['prompt_tokens_per_query']:.0f} "
          f"gen={tokens['generated_tokens_per_query']:.1f} calls={tokens['model_calls_per_query']:.1f}")
    for k, v in throughput.items():
        print(f"  throughput {k}: {v['queries_per_sec']:.2f} q/s ({v['mode']})")
    print(f"  inference cost/query=${cost_per_query:.3g}  training cost=${cost['training_cost_usd']:.3g} "
          f"({tgh:.3f} GPU-h)")
    print(f"  wrote {outdir/'production.json'}")


if __name__ == "__main__":
    main()
