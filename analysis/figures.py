"""Paper figures from results_v2/tables/*.csv (run collect.py and tables.py first).
Writes results_v2/figures/<name>.pdf (+ .png). Each figure is skipped if its table is absent.

    python analysis/figures.py

  frontier      macro-F1 vs $/query (log), colour = adapted/frozen, marker = tier      [main]
  backbone      grouped bars: macro-F1 per method per backbone                         [backbone]
  loso          per source: in-mix gain vs held-out gain                               [loso]
  scale         macro-F1 vs parameters, one line per method; second panel $/query       [scale]
  datasize      macro-F1 vs n_train (log) with seed error bars                          [datasize]
  compute       macro-F1 and $/query vs knob, one panel per method                      [compute]
  precision     bars: macro-F1 / p50 / $/query at bf16, int8, int4                     [precision]
  cost_decomp   stacked bars: prompt tokens, generated tokens, calls per query           [main]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FROZEN = ["clustering_icl", "six_part_prompt", "llama_rag", "palm_cot", "had", "untuned_base"]
PARAMS = {"Llama-3.2-1B": 1.2, "Llama-3.2-3B": 3.2, "Llama-3.1-8B": 8.0, "Llama-3.1-70B": 70.0}
COL = {"adapted": "#1f77b4", "frozen": "#d62728"}


def load(out, name):
    p = out / "tables" / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def fin(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / "figures" / f"{name}.pdf"); fig.savefig(out / "figures" / f"{name}.png", dpi=160)
    plt.close(fig); print("  ", name)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results_v2"); a = ap.parse_args()
    out = Path(a.results); (out / "figures").mkdir(exist_ok=True)

    m = load(out, "main")
    if m is not None and "cost_per_query" in m:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for _, r in m.iterrows():
            ax.scatter(r["cost_per_query"], r["macro_f1"], c=COL.get(r["klass"], "k"),
                       s=30 + 200 * (r["p50_ms"] / m["p50_ms"].max()) if pd.notna(r["p50_ms"]) else 40, alpha=.8)
            ax.annotate(r["method"], (r["cost_per_query"], r["macro_f1"]), fontsize=6, xytext=(3, 3),
                        textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("cost per query (USD, log)"); ax.set_ylabel("macro-F1")
        ax.set_title("Cost-performance frontier (bubble = p50 latency)")
        fin(fig, out, "frontier")
        fig, ax = plt.subplots(figsize=(6.5, 3))
        x = np.arange(len(m))
        ax.bar(x, m["prompt_tok_q"].fillna(0), label="prompt tokens / query")
        ax.bar(x, m["gen_tok_q"].fillna(0), bottom=m["prompt_tok_q"].fillna(0), label="generated tokens / query")
        ax2 = ax.twinx(); ax2.plot(x, m["calls_q"].fillna(0), "ko", ms=4, label="model calls / query")
        ax.set_xticks(x); ax.set_xticklabels(m["method"], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("tokens per query"); ax2.set_ylabel("calls per query"); ax.legend(fontsize=7, loc="upper left")
        fin(fig, out, "cost_decomp")

    b = load(out, "backbone")
    if b is not None:
        cols = [c for c in b.columns if c != "method"]
        fig, ax = plt.subplots(figsize=(7, 3.2)); x = np.arange(len(b)); w = 0.8 / len(cols)
        for i, c in enumerate(cols):
            ax.bar(x + i * w, b[c], w, label=c)
        ax.set_xticks(x + w * (len(cols) - 1) / 2); ax.set_xticklabels(b["method"], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("macro-F1"); ax.legend(fontsize=7); ax.set_title("Backbone sweep")
        fin(fig, out, "backbone")

    l = load(out, "loso")
    if l is not None:
        fig, ax = plt.subplots(figsize=(5.2, 3)); x = np.arange(len(l))
        ax.bar(x - 0.2, l["gain_inmix"], 0.4, label="adaptation gain, source in training mix")
        ax.bar(x + 0.2, l["gain_heldout"], 0.4, label="adaptation gain, source held out")
        ax.axhline(0, color="k", lw=.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{s}\n({y})" for s, y in zip(l["source"], l["year"])], fontsize=7)
        ax.set_ylabel("adapted mean - frozen mean (macro-F1)"); ax.legend(fontsize=7)
        fin(fig, out, "loso")

    s = load(out, "scale")
    if s is not None:
        cols = [c for c in s.columns if c in PARAMS]
        sc = load(out, "scale_cost")
        fig, axes = plt.subplots(1, 2 if sc is not None else 1, figsize=(8, 3.2), squeeze=False)
        for _, r in s.iterrows():
            xs = [PARAMS[c] for c in cols if pd.notna(r[c])]; ys = [r[c] for c in cols if pd.notna(r[c])]
            axes[0, 0].plot(xs, ys, "o-", ms=3, label=r["variant"],
                            color=COL["frozen"] if r["variant"] in FROZEN else None)
        axes[0, 0].set_xscale("log"); axes[0, 0].set_xlabel("parameters (B)"); axes[0, 0].set_ylabel("macro-F1")
        axes[0, 0].legend(fontsize=6)
        if sc is not None:
            for _, r in sc.iterrows():
                xs = [PARAMS[c] for c in cols if c in sc and pd.notna(r[c])]; ys = [r[c] for c in cols if c in sc and pd.notna(r[c])]
                axes[0, 1].plot(xs, ys, "o-", ms=3, label=r["variant"])
            axes[0, 1].set_xscale("log"); axes[0, 1].set_yscale("log"); axes[0, 1].set_xlabel("parameters (B)")
            axes[0, 1].set_ylabel("$ / query")
        fin(fig, out, "scale")

    d = load(out, "datasize")
    if d is not None:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for meth, g in d.groupby("method"):
            ax.errorbar(g["n_train"], g["mean"], yerr=g["std"].fillna(0), fmt="o-", ms=3, capsize=2, label=meth)
        ax.set_xscale("log"); ax.set_xlabel("training records"); ax.set_ylabel("macro-F1"); ax.legend(fontsize=7)
        fin(fig, out, "datasize")

    c = load(out, "compute")
    if c is not None:
        meths = list(dict.fromkeys(c["method"]))
        fig, axes = plt.subplots(1, len(meths), figsize=(3.2 * len(meths), 3), squeeze=False)
        for ax, meth in zip(axes[0], meths):
            g = c[c["method"] == meth].sort_values("knob")
            ax.plot(g["knob"], g["macro_f1"], "o-", ms=3, color=COL["adapted"]); ax.set_ylabel("macro-F1")
            ax2 = ax.twinx(); ax2.plot(g["knob"], g["cost_per_query"], "s--", ms=3, color="gray"); ax2.set_yscale("log")
            ax2.set_ylabel("$ / query", color="gray")
            ax.set_title(meth, fontsize=8); ax.set_xlabel({"palm_cot": "paths", "had": "agents",
                                                             "clustering_icl": "shots", "i_rag_rl": "retrieved k"}[meth])
        fin(fig, out, "compute")

    p = load(out, "precision")
    if p is not None:
        piv = p.pivot_table(index="method", columns="precision", values=["macro_f1", "p50_ms", "cost_per_query"])
        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        for ax, metric in zip(axes, ["macro_f1", "p50_ms", "cost_per_query"]):
            piv[metric].plot(kind="bar", ax=ax, legend=(metric == "macro_f1")); ax.set_title(metric, fontsize=8)
            ax.tick_params(axis="x", labelsize=7, rotation=45)
        fin(fig, out, "precision")
    print("figures ->", out / "figures")


if __name__ == "__main__":
    main()
