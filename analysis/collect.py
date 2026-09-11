"""Walk results_v2/<exp>/<run>/ and flatten every quality.json + production.json into
    results_v2/summary.csv      one row per run
    results_v2/per_source.csv   one row per (run, source)
Usage:  python analysis/collect.py [--results results_v2]
Missing experiments are simply absent; tables.py / figures.py skip what is not there.
"""
import argparse
import csv
import json
from pathlib import Path

KNOBS = ["ICL_K", "PALM_COT_PATHS", "HAD_AGENTS", "I_RAG_RL_K"]


def read_env(p):
    d = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1); d[k] = v
    return d


def short_base(b):
    if not b:
        return ""
    b = b.split("/")[-1]
    for k in ("Llama-3.1-8B", "Llama-3.2-1B", "Llama-3.2-3B", "Llama-3.1-70B", "Qwen2.5-7B", "Mistral-7B", "SmolLM2"):
        if k.lower() in b.lower():
            return k
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    a = ap.parse_args()
    root = Path(a.results)
    rows, srows = [], []
    for q in sorted(root.glob("*/*/quality.json")):
        d = q.parent
        exp, run = d.parent.name, d.name
        Q = json.load(open(q))
        P = json.load(open(d / "production.json")) if (d / "production.json").exists() else {}
        env = read_env(d / "run.env")
        cfg = Q.get("config", {})
        tm = (Q.get("run_meta") or {}).get("training_meta") or {}
        r = dict(exp=exp, run=run, method=env.get("FF_METHOD", Q.get("method")),
                 klass=env.get("FF_KLASS", Q.get("klass")), tier=Q.get("tier"), branch=env.get("FF_BRANCH"),
                 base=short_base(cfg.get("base")), base_id=cfg.get("base"), seed=cfg.get("seed"),
                 precision=cfg.get("precision"), decoding=cfg.get("decoding"),
                 train_file=env.get("FF_TRAIN", ""), test_file=Q.get("test_file"), n_test=Q.get("n"),
                 full_finetune=tm.get("full_finetune", False), n_train=tm.get("n_train"),
                 macro_f1=Q.get("macro_f1"), weighted_f1=Q.get("weighted_f1"), accuracy=Q.get("accuracy"),
                 mcc=Q.get("mcc"), ci_lo=Q["bootstrap"]["ci95_low"], ci_hi=Q["bootstrap"]["ci95_high"],
                 hedge_rate=Q.get("hedge_rate"), pred_neutral_share=Q.get("pred_neutral_share"),
                 f1_neg=Q["per_class"]["negative"]["f1"], f1_neu=Q["per_class"]["neutral"]["f1"],
                 f1_pos=Q["per_class"]["positive"]["f1"],
                 gpu=(Q.get("run_meta") or {}).get("gpu"), done=(d / "DONE").exists())
        for k in KNOBS:
            r[k] = env.get(k, cfg.get("knobs", {}).get(k, ""))
        if P:
            L, C, T = P.get("latency", {}), P.get("cost", {}), P.get("tokens", {})
            r.update(p50_ms=L.get("p50_ms"), p95_ms=L.get("p95_ms"), p99_ms=L.get("p99_ms"),
                     cost_per_query=C.get("inference_cost_per_query_usd"),
                     train_cost=C.get("training_cost_usd"), train_gpu_hours=C.get("training_gpu_hours"),
                     prompt_tok_q=T.get("prompt_tokens_per_query"), gen_tok_q=T.get("generated_tokens_per_query"),
                     calls_q=T.get("model_calls_per_query"), gpus=C.get("gpus"))
            for b, v in (P.get("throughput_by_batch") or {}).items():
                r[f"qps_{b}"] = v.get("queries_per_sec")
        elif tm:
            r.update(train_gpu_hours=tm.get("gpu_hours"))
        rows.append(r)
        for src, S in Q.get("per_source", {}).items():
            srows.append(dict(exp=exp, run=run, method=r["method"], klass=r["klass"], base=r["base"],
                              seed=r["seed"], source=src, n=S["n"], macro_f1=S["macro_f1"],
                              macro_f1_present=S.get("macro_f1_present_classes"),
                              weighted_f1=S["weighted_f1"], accuracy=S["accuracy"], mcc=S["mcc"],
                              hedge_rate=S.get("hedge_rate"), gold_neutral=S.get("gold_neutral_share"),
                              pred_neutral=S.get("pred_neutral_share"),
                              f1_neg=S["per_class"]["negative"]["f1"], f1_neu=S["per_class"]["neutral"]["f1"],
                              f1_pos=S["per_class"]["positive"]["f1"], train_file=r["train_file"],
                              **{k: r[k] for k in KNOBS}))
    if not rows:
        print("no results under", root); return
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    scols = list(srows[0].keys())
    with open(root / "per_source.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scols); w.writeheader(); w.writerows(srows)
    print(f"{len(rows)} runs -> {root/'summary.csv'};  {len(srows)} (run,source) rows -> {root/'per_source.csv'}")


if __name__ == "__main__":
    main()
