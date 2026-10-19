#!/usr/bin/env python3
"""ARR A1-A3, computed from saved predictions and production measurements.

No model is loaded. The same sampled test IDs are used for both sides of every
paired comparison; class absent in a resample receives F1=0, as in the benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from reviews_common import (  # noqa: E402
    L2I, SOURCES, atomic_csv, atomic_json, atomic_write_text, load_jsonl,
    provenance, sha256_file,
)

FROZEN = ("clustering_icl", "six_part_prompt", "llama_rag", "palm_cot", "had", "untuned_base")
ADAPTED = ("instruct_fingpt", "fingpt", "i_rag_rl", "finllama", "luo_gong_sft",
           "luo_gong_classhead", "biofinbert", "finbert_lc")


class Archive:
    def __init__(self, results: Path):
        self.results = results
        test = load_jsonl(ROOT / "data/merged/merged.test.jsonl")
        self.ids = [str(r["id"]) for r in test]
        self.gold = np.asarray([L2I[r["label"]] for r in test], dtype=np.int8)
        self.sources = np.asarray([r["dataset"] for r in test])
        if len(self.ids) != len(set(self.ids)):
            raise ValueError("duplicate test IDs")
        self.cache: dict[tuple[str, str], np.ndarray] = {}

    def prediction(self, exp: str, run: str) -> np.ndarray:
        key = exp, run
        if key not in self.cache:
            path = self.results / exp / run / "predictions.jsonl"
            rows = load_jsonl(path)
            indexed = {str(r["id"]): r for r in rows}
            if len(rows) != len(self.ids) or set(indexed) != set(self.ids):
                raise ValueError(f"incomplete or duplicate predictions in {path}")
            for index, (id_, gold) in enumerate(zip(self.ids, self.gold)):
                if L2I[indexed[id_]["gold"]] != gold:
                    raise ValueError(f"gold mismatch at {id_} in {path}")
                if indexed[id_]["dataset"] != self.sources[index]:
                    raise ValueError(f"source mismatch at {id_} in {path}")
            self.cache[key] = np.asarray([L2I[indexed[id_]["pred"]] for id_ in self.ids], dtype=np.int8)
        return self.cache[key]


def f1_fast(gold: np.ndarray, pred: np.ndarray, selected: np.ndarray) -> float:
    cm = np.bincount(3 * gold[selected].astype(np.int64) + pred[selected], minlength=9).reshape(3, 3)
    numerator = 2 * np.diag(cm)
    denominator = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.divide(numerator, denominator, out=np.zeros(3), where=denominator != 0)))


def paired_row(name: str, gold: np.ndarray, left: list[np.ndarray], right: list[np.ndarray],
               indices: np.ndarray, rng: np.random.Generator, draws: int, **extra) -> dict:
    def difference(index: np.ndarray) -> float:
        return float(np.mean([f1_fast(gold, p, index) for p in left])
                     - np.mean([f1_fast(gold, p, index) for p in right]))

    point = difference(indices)
    replicates = np.empty(draws, dtype=float)
    for b in range(draws):
        sample = rng.choice(indices, len(indices), replace=True)
        replicates[b] = difference(sample)
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return {"comparison": name, "diff": point, "ci_low": float(lo), "ci_high": float(hi),
            "n_test": len(indices), "n_resamples": draws, **extra}


def a1(archive: Archive, rng: np.random.Generator, draws: int) -> list[dict]:
    all_indices = np.arange(len(archive.ids))
    baseline = lambda names: [archive.prediction("01_baselines", m) for m in names]
    frozen, adapted = baseline(FROZEN), baseline(ADAPTED)
    rows = [paired_row("pooled_adapted_minus_frozen", archive.gold, adapted, frozen,
                       all_indices, rng, draws),
            paired_row("pooled_instruct_fingpt_minus_untuned_base", archive.gold,
                       [archive.prediction("01_baselines", "instruct_fingpt")],
                       [archive.prediction("01_baselines", "untuned_base")],
                       all_indices, rng, draws)]
    for source in SOURCES:
        indices = np.flatnonzero(archive.sources == source)
        held_adapted = [archive.prediction("04_loso", f"{m}_wo_{source}") for m in ADAPTED]
        held_frozen = ([archive.prediction("04_loso", f"{m}_wo_{source}")
                        for m in ("clustering_icl", "llama_rag")]
                       + baseline(("six_part_prompt", "palm_cot", "had", "untuned_base")))
        rows.append(paired_row(f"{source}_inmix_adapted_minus_frozen", archive.gold,
                               adapted, frozen, indices, rng, draws))
        rows.append(paired_row(f"{source}_heldout_adapted_minus_frozen", archive.gold,
                               held_adapted, held_frozen, indices, rng, draws))
    rows.append(paired_row("pooled_instruct_fingpt_n300_mean_minus_clustering_icl_70b",
                           archive.gold,
                           [archive.prediction("06_datasize", f"instruct_fingpt_n300_s{s}") for s in (1, 2, 3)],
                           [archive.prediction("05_scale", "clustering_icl_70b")],
                           all_indices, rng, draws))
    return rows


def a2(archive: Archive) -> list[dict]:
    rows: list[dict] = []
    for exp in ("01_baselines", "04_loso"):
        for run_dir in sorted((archive.results / exp).iterdir()):
            if not (run_dir / "predictions.jsonl").is_file():
                continue
            pred = archive.prediction(exp, run_dir.name)
            gold = archive.gold
            source_scores = [f1_score(gold[archive.sources == s], pred[archive.sources == s],
                                       labels=[0, 1, 2], average="macro", zero_division=0)
                             for s in SOURCES]
            mask = (archive.sources == "fiqa_2018")
            nonneutral = mask & (gold != L2I["neutral"])
            rows.append({"run": f"{exp}/{run_dir.name}",
                         "pooled_f1": float(f1_score(gold, pred, labels=[0, 1, 2],
                                                      average="macro", zero_division=0)),
                         "balanced_f1": float(np.mean(source_scores)),
                         # Neutral *predictions* remain false negatives on nonneutral gold.
                         "fiqa_binary_f1": float(f1_score(gold[nonneutral], pred[nonneutral],
                                                       labels=[0, 2], average="macro", zero_division=0)),
                         "fiqa_weighted_f1": float(f1_score(gold[mask], pred[mask],
                                                         labels=[0, 1, 2], average="weighted", zero_division=0)),
                         "fiqa_non_neutral_n": int(nonneutral.sum())})
    return rows


def a3(results: Path) -> list[dict]:
    rows: list[dict] = []
    for adapted in ("instruct_fingpt", "biofinbert"):
        reference = json.loads((results / "01_baselines" / adapted / "production.json").read_text())
        training_cost = float(reference["cost"]["training_cost_usd"])
        if training_cost <= 0:
            raise ValueError(f"missing measured training cost for {adapted}")
        for prompt in FROZEN:
            prompted = json.loads((results / "01_baselines" / prompt / "production.json").read_text())
            for batch in (1, 8, 32):
                def serving_cost(data: dict) -> float:
                    qps = float(data["throughput_by_batch"][f"b{batch}"]["queries_per_sec"])
                    gpu_hour = float(data["cost"]["gpu_cost_per_hour_usd"])
                    gpu_count = int(data["cost"].get("gpus", 1))
                    if qps <= 0 or gpu_hour <= 0:
                        raise ValueError("nonpositive measured QPS or GPU price")
                    return gpu_hour * gpu_count / (3600 * qps)
                ref_cost, prompt_cost = serving_cost(reference), serving_cost(prompted)
                gap = prompt_cost - ref_cost
                rows.append({"reference": adapted, "prompt_method": prompt, "batch": batch,
                             "cost_ref": ref_cost, "cost_prompt": prompt_cost,
                             "training_cost": training_cost,
                             "breakeven_queries": training_cost / gap if gap > 0 else "inf"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results_v2")
    parser.add_argument("--out", type=Path, default=ROOT / "results_v2/10_reviews",
                        help="parent directory for a1_bootstrap, a2_balanced, a3_breakeven")
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()
    if args.resamples < 2:
        parser.error("at least two resamples required")
    output = args.out.resolve()
    status = output / "post_g2_cpu"
    status.mkdir(parents=True, exist_ok=True)
    (status / "DONE").unlink(missing_ok=True)
    destinations = {"bootstrap": output / "a1_bootstrap", "balanced": output / "a2_balanced",
                    "breakeven": output / "a3_breakeven"}
    for directory in destinations.values():
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "DONE").unlink(missing_ok=True)
    archive = Archive(args.results)
    bootstrap = a1(archive, np.random.default_rng(42), args.resamples)
    balanced = a2(archive)
    breakeven = a3(args.results)
    fields = ("comparison", "diff", "ci_low", "ci_high", "n_test", "n_resamples")
    atomic_csv(destinations["bootstrap"] / "bootstrap.csv", bootstrap, fields)
    atomic_csv(destinations["balanced"] / "balanced.csv", balanced, ("run", "pooled_f1", "balanced_f1",
               "fiqa_binary_f1", "fiqa_weighted_f1", "fiqa_non_neutral_n"))
    atomic_csv(destinations["breakeven"] / "breakeven.csv", breakeven, ("reference", "prompt_method", "batch",
               "cost_ref", "cost_prompt", "training_cost", "breakeven_queries"))
    for experiment, name, rows in (("A1", "bootstrap", bootstrap),
                                   ("A2", "balanced", balanced),
                                   ("A3", "breakeven", breakeven)):
        directory = destinations[name]
        atomic_json(directory / "manifest.json", provenance(ROOT, {
            "seed": 42, "resamples": args.resamples if name == "bootstrap" else None,
            "row_count": len(rows), "sha256": sha256_file(directory / f"{name}.csv"),
            "comparison_sign": "first minus second" if name == "bootstrap" else None}))
        atomic_write_text(directory / "DONE", f"{experiment} complete\n")
    atomic_write_text(status / "DONE", "A1-A3 complete\n")
    print(f"A1-A3 complete: {output}; rows {len(bootstrap)}, {len(balanced)}, {len(breakeven)}")


if __name__ == "__main__":
    main()
