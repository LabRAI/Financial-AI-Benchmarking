"""Calibrated-prompting control (ARR response, reviewers oFZ8 and oHSE).

Question: how much of the prompting-vs-fine-tuning gap is a correctable label bias?

One forward pass per sentence scores the three label words (' negative', ' neutral',
' positive') for the 3-shot logit prompt, the same prompt, base model, and label-token
scoring as the paper's "3-shot logit" row (method untuned_base). Raw label scores for the
validation and test splits are saved, so every calibration below is recomputed on CPU.

Prompts
  fpb3       the paper's fixed 3-shot prompt (one FPB training example per label)
  prior6_sK  6 demonstrations whose labels follow the training mix (1 neg, 3 neu, 2 pos;
             training split is 20/51/28%), drawn from the training split with seed K

Calibrations (applied to each prompt)
  none        argmax of the label scores (fpb3/none must reproduce 0.740 macro-F1)
  contextual  contextual calibration (Zhao et al., 2021): divide each label probability by
              its average probability on content-free inputs ("N/A", "", "[MASK]"); no labels
  offset_all  one additive log-probability offset per class, fit on all validation labels
              to maximize validation macro-F1, then frozen and applied to test
  offset_300 / offset_100
              the same with 300 or 100 random validation labels (3 seeds), to compare with
              fine-tuning on 100 and 300 labels (Table 11: 0.757 and 0.817)

Output: $FF_RESULTS/10_calibration/<run>/  (sbatch default run: llama-3.1-8b-instruct)
       {scores.npz, results.json, results.csv,
        predictions_<prompt>_<calibration>.jsonl, DONE}

Usage (from the repo root):
  python experiments/calibration/calibrate_3shot.py            # default Llama-3.1-8B-Instruct
  FF_BASE=meta-llama/Llama-3.1-70B-Instruct FF_PRECISION=int4 FF_GPUS=2 \
      python experiments/calibration/calibrate_3shot.py --run llama70b_int4
"""
import argparse, csv, json, os, sys, time, pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
import ffcommon as ff  # noqa: E402

LABELS = ["negative", "neutral", "positive"]
L2I = {l: i for i, l in enumerate(LABELS)}

# Copied verbatim from the untuned_base method ("3-shot logit" in the paper).
FPB_SHOTS = [
    ("The company 's profit totaled Ls 578,100 in H1 2007 , down 30.9 % year-on-year .", "negative"),
    ("The medium-term operative targets of the company remain unchanged .", "neutral"),
    ("Fiskars Brands report net sales of EUR 145.8 mn , up from EUR 138.4 mn .", "positive"),
]
PRIOR_COUNTS = {"negative": 1, "neutral": 3, "positive": 2}
CF_INPUTS = ["N/A", "", "[MASK]"]
PAPER_3SHOT_F1 = 0.7398


# ---------------------------------------------------------------- prompts
def build_prompt(text, shots):
    lines = ["Classify the financial sentiment of the text as negative, neutral, or positive.\n"]
    for t, l in shots:
        lines += [f"Text: {t}", f"Sentiment: {l}\n"]
    lines += [f"Text: {text}", "Sentiment:"]
    return "\n".join(lines)


def prior_shots(pool, seed):
    rng = np.random.default_rng(seed)
    shots = []
    for lab, k in PRIOR_COUNTS.items():
        cand = [r for r in pool if r["label"] == lab]
        for j in rng.choice(len(cand), size=k, replace=False):
            shots.append((cand[j]["text"], lab))
    order = rng.permutation(len(shots))
    return [shots[i] for i in order]


# ---------------------------------------------------------------- scoring (GPU)
def score(tok, model, prompts, ids, bs):
    """Raw next-token logits of the three label words, shape (n, 3). Left padding, so the
    last position is the last real token (same as ff.logit_score)."""
    import torch
    dev = ff.model_device(model)
    out = []
    for chunk in ff.chunks(prompts, bs):
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(dev)
        with torch.no_grad():
            last = model(**enc).logits[:, -1, :]
        out.append(last[:, ids].float().cpu().numpy())
    return np.concatenate(out, 0)


# ---------------------------------------------------------------- calibration (CPU)
def log_softmax3(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def macro_f1(y, p):
    fs = []
    for c in range(3):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        fs.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(fs))


def macro_f1_rows(y, P):
    """macro-F1 for each row of a (k, n) prediction matrix."""
    fs = []
    for c in range(3):
        tp = ((P == c) & (y == c)).sum(1); fp = ((P == c) & (y != c)).sum(1); fn = ((P != c) & (y == c)).sum(1)
        d = 2 * tp + fp + fn
        fs.append(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0))
    return np.mean(fs, 0)


def fit_offsets(lp, y, lo=-6.0, hi=6.0, step=0.1):
    """Grid search over additive offsets b = (0, b_neu, b_pos) maximizing macro-F1 of
    argmax(lp + b). Ties go to the smallest |b|."""
    grid = np.round(np.arange(lo, hi + step / 2, step), 6)
    best = (-1.0, np.inf, np.zeros(3))
    for bn in grid:
        S = lp[None, :, :] + np.stack([np.zeros_like(grid), np.full_like(grid, bn), grid], 1)[:, None, :]
        f = macro_f1_rows(y, S.argmax(2))
        for bp, fv in zip(grid, f):
            norm = abs(bn) + abs(bp)
            if fv > best[0] + 1e-12 or (abs(fv - best[0]) <= 1e-12 and norm < best[1]):
                best = (float(fv), norm, np.array([0.0, bn, bp]))
    return best[2], best[0]


def contextual_offsets(lp_cf):
    """Zhao et al. (2021): q = p / p_cf, i.e. additive offset -log(mean content-free prob)."""
    p_cf = np.exp(lp_cf).mean(0)
    p_cf = p_cf / p_cf.sum()
    return -np.log(p_cf)


# ---------------------------------------------------------------- reporting
def summarize(y_test, pred, gold_str, sources):
    from metrics import classification_metrics
    pred_str = [LABELS[i] for i in pred]
    m = classification_metrics(gold_str, pred_str)
    errors = int(np.sum(pred != y_test))
    return {
        "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "mcc": m["mcc"],
        "per_class": m["per_class"], "pred_neutral_share": m["pred_neutral_share"],
        "errors": errors,
        "neutral_called_polar": int(np.sum((y_test == 1) & (pred != 1))),
        "polar_called_neutral": int(np.sum((y_test != 1) & (pred == 1))),
        "polarity_flips": int(np.sum((y_test != 1) & (pred != 1) & (pred != y_test))),
        "per_source_macro_f1": {s: macro_f1(y_test[sources == s], pred[sources == s])
                                for s in sorted(set(sources))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="results subfolder (default: base model short name)")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--subsets", default="100,300")
    ap.add_argument("--max_examples", type=int, default=0, help="smoke test: cap val/test size")
    ap.add_argument("--rescore", action="store_true", help="ignore a saved scores.npz")
    a = ap.parse_args()

    os.chdir(ROOT)
    ff.set_seed(42)
    base = ff.base_id()
    run = a.run or base.split("/")[-1].lower()
    out = pathlib.Path(os.environ.get("FF_RESULTS", "results_v2")) / "10_calibration" / run
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    subsets = [int(s) for s in a.subsets.split(",") if s]

    val = ff.load_jsonl(os.environ.get("FF_VAL", "data/merged/merged.val.jsonl"))
    test = ff.load_jsonl(os.environ.get("FF_TEST", "data/merged/merged.test.jsonl"))
    pool = ff.load_jsonl(os.environ.get("FF_TRAIN_POOL", "data/merged/merged.train.jsonl"))
    if a.max_examples:
        val, test = val[:a.max_examples], test[:a.max_examples]
    y_val = np.array([L2I[r["label"]] for r in val])
    y_test = np.array([L2I[r["label"]] for r in test])
    gold_test = [r["label"] for r in test]
    sources = np.array([r["dataset"] for r in test])

    prompts = {"fpb3": FPB_SHOTS}
    for s in seeds:
        prompts[f"prior6_s{s}"] = prior_shots(pool, s)

    # ---- score (GPU), or reuse saved scores ----
    npz = out / "scores.npz"
    timing = {}
    if npz.exists() and not a.rescore:
        S = dict(np.load(npz))
        print(f"reusing {npz}")
    else:
        t0 = time.time()
        tok, model = ff.load_causal()
        ids = ff.label_token_ids(tok)
        timing["load_s"] = time.time() - t0
        S = {}
        for name, shots in prompts.items():
            t = time.time()
            S[f"{name}_cf"] = score(tok, model, [build_prompt(x, shots) for x in CF_INPUTS], ids, a.bs)
            S[f"{name}_val"] = score(tok, model, [build_prompt(r["text"], shots) for r in val], ids, a.bs)
            S[f"{name}_test"] = score(tok, model, [build_prompt(r["text"], shots) for r in test], ids, a.bs)
            timing[f"{name}_s"] = time.time() - t
            print(f"scored {name}: {timing[f'{name}_s']:.0f}s", flush=True)
        np.savez(npz, **S)

    # ---- calibrate (CPU) ----
    rows, results = [], {"base": base, "run": run, "timing_s": timing,
                         "demonstrations": {k: v for k, v in prompts.items()}, "conditions": {}}
    for name in prompts:
        lp_val, lp_test, lp_cf = (log_softmax3(S[f"{name}_{k}"]) for k in ("val", "test", "cf"))
        conds = {"none": (np.zeros(3), 0), "contextual": (contextual_offsets(lp_cf), 0)}
        b_all, f_val = fit_offsets(lp_val, y_val)
        conds["offset_all"] = (b_all, len(val))
        for n in subsets:
            for s in seeds:
                idx = np.random.default_rng(1000 + s).choice(len(val), size=min(n, len(val)), replace=False)
                b, _ = fit_offsets(lp_val[idx], y_val[idx])
                conds[f"offset_{n}_s{s}"] = (b, len(idx))
        for cname, (b, n_labels) in conds.items():
            pred = (lp_test + b).argmax(1)
            res = summarize(y_test, pred, gold_test, sources)
            res.update(offsets=[float(x) for x in b], n_val_labels=n_labels)
            results["conditions"][f"{name}/{cname}"] = res
            rows.append(dict(prompt=name, calibration=cname, n_val_labels=n_labels,
                             macro_f1=round(res["macro_f1"], 4), accuracy=round(res["accuracy"], 4),
                             neutral_recall=round(res["per_class"]["neutral"]["recall"], 4),
                             pred_neutral_share=round(res["pred_neutral_share"], 4),
                             errors=res["errors"], neutral_called_polar=res["neutral_called_polar"],
                             polar_called_neutral=res["polar_called_neutral"],
                             b_neutral=round(float(b[1] - b[0]), 3), b_positive=round(float(b[2] - b[0]), 3)))
            if cname in ("none", "contextual", "offset_all"):
                with open(out / f"predictions_{name}_{cname}.jsonl", "w") as fh:
                    for r, p in zip(test, pred):
                        fh.write(json.dumps({"id": r["id"], "dataset": r["dataset"], "gold": r["label"],
                                             "pred": LABELS[p]}) + "\n")

    with open(out / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # ---- console summary ----
    f = lambda k: results["conditions"][k]["macro_f1"]
    print("\n=== test macro-F1 ===")
    for name in prompts:
        line = f"{name:10} none {f(name+'/none'):.3f}  contextual {f(name+'/contextual'):.3f}  offset_all {f(name+'/offset_all'):.3f}"
        for n in subsets:
            v = [f(f"{name}/offset_{n}_s{s}") for s in seeds]
            line += f"  offset_{n} {np.mean(v):.3f}+-{np.std(v):.3f}"
        print(line)
    if not a.max_examples and "llama-3.1-8b" in base.lower():
        d = f("fpb3/none") - PAPER_3SHOT_F1
        print(f"\nsanity: fpb3/none = {f('fpb3/none'):.4f} vs paper 0.7398 (diff {d:+.4f})"
              + ("  OK" if abs(d) < 0.005 else "  CHECK: does not reproduce the paper's 3-shot row"))
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
