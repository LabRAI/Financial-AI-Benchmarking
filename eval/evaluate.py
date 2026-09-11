"""Stage 1 — Quality evaluation. UNIVERSAL: works for any method.

A method is any .py file that exposes:
    predict(text) -> "negative" | "neutral" | "positive"
  optional:
    predict_batch(texts, batch_size=None) -> [labels]
    setup()
    NAME, KLASS ("frozen"|"adapted"), TIER (survey tier), RECIPE (dict, adapted only)

ALWAYS writes the raw per-example predictions to <out>/<name>/predictions.jsonl
(the source of truth — every other number can be recomputed from it). Also writes
<out>/<name>/quality.json with aggregate metrics, per-source metrics (with class
support), a bootstrap CI, and a provenance block (base model, seed, precision, FF_*
env, git commit, GPU, SLURM job id).

Usage:
    python eval/evaluate.py --method carc/method.py --name <method>
    python eval/evaluate.py --method carc/method.py --name <method> --test data_subset_800.jsonl
    python eval/evaluate.py --method carc/method.py --name smoke --max-examples 30
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffcommon as ff  # noqa: E402
import metrics  # noqa: E402


def load_method(path):
    spec = importlib.util.spec_from_file_location("method_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_predictions(m, texts, batch_size=None):
    if hasattr(m, "predict_batch"):
        try:
            return list(m.predict_batch(texts, batch_size=batch_size) if batch_size
                        else m.predict_batch(texts))
        except TypeError:                       # old signature without batch_size
            return list(m.predict_batch(texts))
    return [m.predict(t) for t in texts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="path to a .py exposing predict(text)")
    ap.add_argument("--test", default=os.environ.get("FF_TEST", "data/merged/merged.test.jsonl"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=os.environ.get("FF_RESULTS", "results"))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--max-examples", type=int, default=0, help="smoke tests: evaluate a prefix only")
    ap.add_argument("--batch-size", type=int, default=0, help="passed to predict_batch if supported")
    args = ap.parse_args()

    m = load_method(args.method)
    ff.set_seed()
    if hasattr(m, "setup"):
        m.setup()

    recs = ff.load_jsonl(args.test)
    if args.max_examples:
        recs = recs[:args.max_examples]
    texts = [r["text"] for r in recs]
    gold = [r["label"] for r in recs]

    ff.STATS.reset()
    t0 = time.time()
    pred = run_predictions(m, texts, args.batch_size or None)
    wall = time.time() - t0
    ff.STATS.query_done(len(texts))
    assert len(pred) == len(gold), "predict returned wrong number of labels"

    name = args.name or getattr(m, "NAME", "method")
    outdir = Path(args.out) / name
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- ALWAYS save raw per-example predictions (the source of truth) ----
    with open(outdir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r, pr in zip(recs, pred):
            f.write(json.dumps({
                "id": r["id"], "text": r["text"], "dataset": r.get("dataset"),
                "gold": r["label"], "pred": pr,
            }, ensure_ascii=False) + "\n")

    # ---- Aggregate metrics ----
    res = metrics.classification_metrics(gold, pred)
    res["bootstrap"] = metrics.bootstrap_macro_f1(gold, pred, n=args.bootstrap)

    by_src = defaultdict(lambda: ([], []))
    for r, pr in zip(recs, pred):
        g, p = by_src[r.get("dataset", "unknown")]
        g.append(r["label"]); p.append(pr)
    res["per_source"] = {src: metrics.classification_metrics(g, p)
                         for src, (g, p) in sorted(by_src.items())}
    res["per_source_macro_f1"] = {s: v["macro_f1"] for s, v in res["per_source"].items()}
    res["per_source_weighted_f1"] = {s: v["weighted_f1"] for s, v in res["per_source"].items()}

    res["method"] = name
    res["klass"] = getattr(m, "KLASS", None)
    res["tier"] = getattr(m, "TIER", None)
    res["recipe"] = getattr(m, "RECIPE", None)
    res["test_file"] = args.test
    res["eval_wall_seconds"] = wall
    res["token_stats"] = ff.STATS.snapshot()
    res["config"] = {
        "base": ff.base_id(), "ckpt": ff.ckpt_dir(name) if res["klass"] == "adapted" else None,
        "seed": ff.seed(), "precision": getattr(m, "PRECISION", ff.precision()), "decoding": os.environ.get("FF_DECODING"),
        "train_pool": ff.train_pool(),
        "knobs": {k: v for k, v in os.environ.items()
                  if k in ("ICL_K", "PALM_COT_PATHS", "PALM_COT_TEMP", "HAD_AGENTS", "I_RAG_RL_K",
                           "SIX_PART_MAX_NEW_TOKENS", "FF_MAX_NEW", "FF_TEMPERATURE")},
    }
    res["run_meta"] = ff.run_meta({"training_meta": ff.training_meta(ff.ckpt_dir(name))
                                   if res["klass"] == "adapted" else None})
    json.dump(res, open(outdir / "quality.json", "w"), indent=2)

    b = res["bootstrap"]
    print(f"[{name}]  macro-F1={res['macro_f1']:.4f} "
          f"(95% CI {b['ci95_low']:.4f}-{b['ci95_high']:.4f})  "
          f"acc={res['accuracy']:.4f}  MCC={res['mcc']:.4f}  n={res['n']}  ({wall:.0f}s)")
    print("  per-source macro-F1:", {k: round(v, 3) for k, v in res["per_source_macro_f1"].items()})
    print(f"  wrote {outdir/'quality.json'} + predictions.jsonl")


if __name__ == "__main__":
    main()
