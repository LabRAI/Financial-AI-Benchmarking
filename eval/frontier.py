"""Aggregate all results/*/ into the cost-performance picture.

Reads every results/<method>/{quality.json,production.json}, prints a comparison
table (macro-F1, latency, throughput, cost/query, training cost), and computes
the break-even query volume between each tuning method and each no-training
(prompt/inference) method:

    total_cost(method, n) = training_cost + n * inference_cost_per_query
    break-even n* solves:  train_A + n*inf_A = train_B + n*inf_B
                           n* = (train_A - train_B) / (inf_B - inf_A)

Usage:  python eval/frontier.py [--results results]
"""
import argparse
import json
from pathlib import Path


def load(results):
    rows = {}
    for d in sorted(Path(results).glob("*")):
        q = d / "quality.json"
        p = d / "production.json"
        if not q.exists():
            continue
        row = {"name": d.name, "quality": json.load(open(q))}
        row["production"] = json.load(open(p)) if p.exists() else None
        rows[d.name] = row
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    rows = load(args.results)
    if not rows:
        print("No results found. Run evaluate.py / production.py first.")
        return

    print(f"{'method':24} {'class':12} {'macroF1':>8} {'p50ms':>8} {'q/s':>8} "
          f"{'$/query':>10} {'train$':>8}")
    print("-" * 84)
    for r in rows.values():
        q = r["quality"]; p = r["production"]
        lat = p["latency"]["p50_ms"] if p else float("nan")
        qps = p["throughput"]["queries_per_sec"] if p else float("nan")
        infc = p["cost"]["inference_cost_per_query_usd"] if p else float("nan")
        trc = p["cost"]["training_cost_usd"] if p else float("nan")
        print(f"{r['name']:24} {str(q.get('klass')):12} {q['macro_f1']:8.4f} "
              f"{lat:8.2f} {qps:8.1f} {infc:10.6g} {trc:8.4g}")

    # break-even between tuning (train>0) and no-training methods
    have_cost = {n: r for n, r in rows.items() if r["production"]}
    tuned = {n: r for n, r in have_cost.items()
             if r["production"]["cost"]["training_cost_usd"] > 0}
    notrain = {n: r for n, r in have_cost.items()
               if r["production"]["cost"]["training_cost_usd"] == 0}
    if tuned and notrain:
        print("\nBreak-even query volume (tuning becomes cheaper beyond n*):")
        for tn, tr in tuned.items():
            tA = tr["production"]["cost"]["training_cost_usd"]
            iA = tr["production"]["cost"]["inference_cost_per_query_usd"]
            for nn, nr in notrain.items():
                tB = nr["production"]["cost"]["training_cost_usd"]
                iB = nr["production"]["cost"]["inference_cost_per_query_usd"]
                denom = iB - iA
                if denom <= 0:
                    verdict = f"{tn} always >= {nn} per-query (no crossover)"
                else:
                    n_star = (tA - tB) / denom
                    verdict = f"n* = {n_star:,.0f}  ->  prefer {tn} above this volume, {nn} below"
                print(f"  {tn} vs {nn}: {verdict}")


if __name__ == "__main__":
    main()
