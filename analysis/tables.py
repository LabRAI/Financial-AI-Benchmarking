"""Build every paper table from results_v2/summary.csv + per_source.csv (run collect.py first).
Writes results_v2/tables/<name>.csv and .tex. Each table is skipped if its experiment is absent.

    python analysis/collect.py && python analysis/tables.py

Tables
  main            01_baselines: accuracy + serving + training cost, with seed std from 02_seeds
  recipes         per-method recipe / hyperparameters (from RECIPE)
  backbone        method x backbone macro-F1, plus adapted-frozen gap per backbone
  adaptgain       per source: adapted mean - frozen mean (in-mix, 01_baselines)
  loso            per held-out source: adapted mean on holdout (trained without it) vs in-mix, frozen mean
  scale           method x {1B,3B,8B,70B} (+ full-FT rows)
  datasize        recipe x n_train: mean +- std over seeds
  compute         test-time compute sweeps: knob, macro-F1, $/query, hedge rate, tokens/query
  precision       bf16 / int8 / int4: macro-F1, p50, throughput, $/query
  breakeven       query volume at which each adapted method's training cost amortizes vs each frozen method
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["clustering_icl", "six_part_prompt", "llama_rag", "palm_cot", "had", "untuned_base",
         "instruct_fingpt", "fingpt", "i_rag_rl", "finllama", "luo_gong_sft", "luo_gong_classhead",
         "biofinbert", "finbert_lc"]
SOURCES = ["financial_phrasebank", "fiqa_2018", "tfns", "sentfin_1_0", "biopharma_dive"]
YEAR = {"financial_phrasebank": 2014, "fiqa_2018": 2018, "tfns": 2022, "sentfin_1_0": 2022, "biopharma_dive": 2024}


def order(df, col="method"):
    df = df.copy()
    df["_o"] = df[col].map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return df.sort_values(["_o", col]).drop(columns="_o")


def save(df, name, outdir, float_fmt="%.3f"):
    df.to_csv(outdir / f"{name}.csv", index=False)
    try:
        (outdir / f"{name}.tex").write_text(df.to_latex(index=False, float_format=float_fmt, escape=True))
    except Exception as e:
        print("tex failed for", name, e)
    print(f"  {name}: {len(df)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    a = ap.parse_args()
    root = Path(a.results); out = root / "tables"; out.mkdir(exist_ok=True)
    S = pd.read_csv(root / "summary.csv")
    PS = pd.read_csv(root / "per_source.csv")
    S = S[S["done"] == True] if "done" in S else S  # noqa: E712
    E = lambda name: S[S["exp"] == name]          # noqa: E731
    base = E("01_baselines")

    # ---- main ----
    if len(base):
        seeds = E("02_seeds").groupby("method")["macro_f1"].agg(["std", "count"]).rename(
            columns={"std": "f1_std_seeds", "count": "n_seeds"})
        t = base.set_index("method").join(seeds).reset_index()
        cols = ["method", "klass", "tier", "macro_f1", "f1_std_seeds", "ci_lo", "ci_hi", "weighted_f1",
                "accuracy", "mcc", "p50_ms", "p95_ms", "qps_b1", "qps_b8", "qps_b32", "cost_per_query",
                "train_cost", "train_gpu_hours", "prompt_tok_q", "gen_tok_q", "calls_q", "gpu"]
        save(order(t)[[c for c in cols if c in t]], "main", out)
        # recipes
        import json
        rec = []
        for _, r in base.iterrows():
            q = json.load(open(root / r["exp"] / r["run"] / "quality.json"))
            rc = q.get("recipe") or {}
            rec.append(dict(method=r["method"], klass=r["klass"], tier=r["tier"], base=r["base"],
                            precision=r["precision"], **{k: rc.get(k) for k in
                            ("recipe", "lora_r", "lora_alpha", "lora_targets", "epochs", "bs", "grad_accum",
                             "lr", "max_length", "prompt_style", "synthetic", "context_k", "select_best")}))
        save(order(pd.DataFrame(rec)), "recipes", out)

    # ---- adaptation gain (in-mix) ----
    if len(base):
        ps = PS[PS["exp"] == "01_baselines"]
        g = ps.groupby(["source", "klass"])["macro_f1"].mean().unstack()
        g["gain"] = g.get("adapted") - g.get("frozen")
        g["year"] = g.index.map(YEAR)
        g = g.reset_index().sort_values("year")
        save(g[["source", "year", "frozen", "adapted", "gain"]], "adaptgain", out)

    # ---- backbone ----
    bb = pd.concat([base.assign(backbone=base["base"]), E("03_backbone").assign(backbone=E("03_backbone")["base"])])
    if len(E("03_backbone")):
        piv = bb.pivot_table(index="method", columns="backbone", values="macro_f1")
        piv = order(piv.reset_index())
        save(piv, "backbone", out)
        gap = bb.groupby(["backbone", "klass"])["macro_f1"].mean().unstack()
        gap["adapted_minus_frozen"] = gap["adapted"] - gap["frozen"]
        save(gap.reset_index(), "backbone_gap", out)

    # ---- LOSO ----
    lo = PS[PS["exp"] == "04_loso"].copy()
    if len(lo):
        lo["holdout"] = lo["run"].str.extract(r"_wo_(.+)$")[0]
        held = lo[lo["source"] == lo["holdout"]]
        inmix = PS[PS["exp"] == "01_baselines"]
        rows = []
        for src in SOURCES:
            h = held[held["holdout"] == src]
            im = inmix[inmix["source"] == src]
            fr_inmix = im[im["klass"] == "frozen"]["macro_f1"].mean()
            ad_inmix = im[im["klass"] == "adapted"]["macro_f1"].mean()
            ad_held = h[h["klass"] == "adapted"]["macro_f1"].mean()
            fr_held = pd.concat([h[h["klass"] == "frozen"]["macro_f1"],
                                 im[(im["klass"] == "frozen") & ~im["method"].isin(["clustering_icl", "llama_rag"])]["macro_f1"]]).mean()
            rows.append(dict(source=src, year=YEAR[src], n_test=int(im["n"].iloc[0]) if len(im) else None,
                             frozen=fr_held, adapted_inmix=ad_inmix, adapted_heldout=ad_held,
                             gain_inmix=ad_inmix - fr_inmix, gain_heldout=ad_held - fr_held,
                             n_adapted_runs=int((h["klass"] == "adapted").sum())))
        save(pd.DataFrame(rows), "loso", out)
        piv = held.pivot_table(index="method", columns="holdout", values="macro_f1")
        save(order(piv.reset_index()), "loso_by_method", out)

    # ---- scale ----
    sc = pd.concat([base, E("05_scale")])
    if len(E("05_scale")):
        sc = sc.copy()
        sc["variant"] = np.where(sc["full_finetune"].astype(str).str.lower() == "true", sc["method"] + "_fullft", sc["method"])
        piv = sc.pivot_table(index="variant", columns="base", values="macro_f1")
        cost = sc.pivot_table(index="variant", columns="base", values="cost_per_query")
        save(piv.reset_index(), "scale", out)
        save(cost.reset_index(), "scale_cost", out, "%.2e")

    # ---- data size ----
    ds = E("06_datasize").copy()
    if len(ds):
        ds["n_train"] = ds["run"].str.extract(r"_n(\d+)_s")[0].astype(int)
        g = ds.groupby(["method", "n_train"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
        full = base[base["method"].isin(ds["method"].unique())][["method", "macro_f1"]].rename(columns={"macro_f1": "mean"})
        full["n_train"] = 19933; full["std"] = 0.0; full["count"] = 1
        save(pd.concat([g, full]).sort_values(["method", "n_train"]), "datasize", out)

    # ---- compute sweeps ----
    cp = pd.concat([base[base["method"].isin(["palm_cot", "had", "clustering_icl", "i_rag_rl"])], E("07_compute")])
    if len(E("07_compute")):
        cp = cp.copy()
        cp["knob"] = cp.apply(lambda r: r["PALM_COT_PATHS"] if r["method"] == "palm_cot" else
                              r["HAD_AGENTS"] if r["method"] == "had" else
                              r["ICL_K"] if r["method"] == "clustering_icl" else r["I_RAG_RL_K"], axis=1)
        cp["knob"] = cp["knob"].replace("", np.nan)
        defaults = {"palm_cot": 8, "had": 5, "clustering_icl": 6, "i_rag_rl": 3}
        cp["knob"] = cp.apply(lambda r: r["knob"] if pd.notna(r["knob"]) else defaults[r["method"]], axis=1).astype(float)
        cols = ["method", "run", "knob", "macro_f1", "hedge_rate", "p50_ms", "cost_per_query", "prompt_tok_q", "gen_tok_q", "calls_q"]
        save(cp.sort_values(["method", "knob"])[[c for c in cols if c in cp]], "compute", out)

    # ---- precision ----
    pr = pd.concat([base[base["method"].isin(E("08_precision")["method"].unique())], E("08_precision")])
    if len(E("08_precision")):
        cols = ["method", "precision", "macro_f1", "p50_ms", "qps_b1", "qps_b32", "cost_per_query"]
        save(pr.sort_values(["method", "precision"])[[c for c in cols if c in pr]], "precision", out)

    # ---- break-even ----
    if len(base) and "cost_per_query" in base:
        rows = []
        fr = base[base["klass"] == "frozen"]; ad = base[base["klass"] == "adapted"]
        for _, f in fr.iterrows():
            for _, t in ad.iterrows():
                d = (f["cost_per_query"] or 0) - (t["cost_per_query"] or 0)
                be = (t["train_cost"] / d) if d and d > 0 else np.inf
                rows.append(dict(frozen=f["method"], adapted=t["method"], train_cost=t["train_cost"],
                                 serve_frozen=f["cost_per_query"], serve_adapted=t["cost_per_query"],
                                 breakeven_queries=be, f1_given_up=f["macro_f1"] - t["macro_f1"]))
        save(pd.DataFrame(rows), "breakeven", out, "%.3g")
    print("tables ->", out)


if __name__ == "__main__":
    main()
