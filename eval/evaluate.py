"""Stage 1 — Quality evaluation. UNIVERSAL: works for any method.

A method is any .py file that exposes:
    predict(text) -> "negative" | "neutral" | "positive"
  optional:
    predict_batch(texts) -> [labels]      # faster; falls back to looping predict
    setup()                                # one-time model/client load
    NAME, KLASS, TRAINING_GPU_HOURS        # metadata

Usage (from repo root, on the method's branch):
    python eval/evaluate.py --method method.py
    python eval/evaluate.py --method examples/method_biofinbert.py --name biofinbert

Writes results/<name>/quality.json and prints a summary.
"""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import metrics  # noqa: E402


def load_method(path):
    spec = importlib.util.spec_from_file_location("method_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="path to a .py exposing predict(text)")
    ap.add_argument("--test", default="data/merged/merged.test.jsonl")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    m = load_method(args.method)
    if hasattr(m, "setup"):
        m.setup()

    recs = load_jsonl(args.test)
    texts = [r["text"] for r in recs]
    gold = [r["label"] for r in recs]

    if hasattr(m, "predict_batch"):
        pred = list(m.predict_batch(texts))
    else:
        pred = [m.predict(t) for t in texts]
    assert len(pred) == len(gold), "predict returned wrong number of labels"

    res = metrics.classification_metrics(gold, pred)
    res["bootstrap"] = metrics.bootstrap_macro_f1(gold, pred, n=args.bootstrap)

    # free per-source breakdown via the record's dataset tag
    by_src = defaultdict(lambda: ([], []))
    for r, pr in zip(recs, pred):
        g, p = by_src[r["dataset"]]
        g.append(r["label"]); p.append(pr)
    res["per_source_macro_f1"] = {
        src: metrics.classification_metrics(g, p)["macro_f1"]
        for src, (g, p) in sorted(by_src.items())
    }

    name = args.name or getattr(m, "NAME", "method")
    res["method"] = name
    res["klass"] = getattr(m, "KLASS", None)
    outdir = Path(args.out) / name
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(outdir / "quality.json", "w"), indent=2)

    b = res["bootstrap"]
    print(f"[{name}]  macro-F1={res['macro_f1']:.4f} "
          f"(95% CI {b['ci95_low']:.4f}–{b['ci95_high']:.4f})  "
          f"acc={res['accuracy']:.4f}  MCC={res['mcc']:.4f}  n={res['n']}")
    print("  per-source macro-F1:",
          {k: round(v, 3) for k, v in res["per_source_macro_f1"].items()})
    print(f"  wrote {outdir/'quality.json'}")


if __name__ == "__main__":
    main()
