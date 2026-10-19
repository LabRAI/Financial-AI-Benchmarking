#!/usr/bin/env python3
"""G3: correct the neutral prior using k labeled held-out train examples.

Save raw class logits separately for each adapter and held-out source. The
unshifted and corrected scores use the same logits, and test labels never
enter offset fitting. For generative adapters the label-word scores use the
training instruction template, with the first token of each label word.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "eval"))
import ffcommon as ff  # noqa: E402
from reviews_common import (  # noqa: E402
    L2I, LABELS, atomic_csv, atomic_json, atomic_jsonl, atomic_write_text,
    assert_a100, classification_metrics, load_jsonl, provenance, sha256_file,
)
from train_lora import gen_user_content  # noqa: E402


def source_rows(split: str, held_out: str) -> list[dict]:
    return [r for r in load_jsonl(ROOT / "data" / "merged" / f"merged.{split}.jsonl")
            if r["dataset"] == held_out]


def fit_neutral_offset(logits: np.ndarray, target_share: float) -> float:
    """Find smallest absolute shift with nearest feasible neutral rate.

    For each example neutral wins when neutral_logit + shift exceeds both
    competing logits. Candidate midpoints avoid floating-point ties.
    """
    margin = np.maximum(logits[:, 0], logits[:, 2]) - logits[:, 1]
    unique = np.unique(margin)
    step = max(1.0, float(unique[-1] - unique[0]))
    candidates = np.concatenate(([unique[0] - step],
                                 (unique[:-1] + unique[1:]) / 2,
                                 [unique[-1] + step]))
    shares = np.asarray([(margin < c).mean() for c in candidates])
    desired_error = np.abs(shares - target_share)
    best = np.flatnonzero(np.isclose(desired_error, desired_error.min(), rtol=0, atol=1e-12))
    return float(candidates[best[np.argmin(np.abs(candidates[best]))]])


def logits_for(records: list[dict], method: str, checkpoint: Path, batch_size: int) -> list[dict]:
    import torch

    if method == "instruct_fingpt":
        tok, model = ff.load_causal(adapter=str(checkpoint))
        # Generation training uses the raw label at the assistant turn, with no
        # prefixed space. Save tokenizer IDs to make this convention reviewable.
        label_ids = [tok.encode(label, add_special_tokens=False)[0] for label in LABELS]
        if len(set(label_ids)) != 3:
            raise RuntimeError(f"nonunique label IDs: {label_ids}")
        max_len = 160
    elif method == "biofinbert":
        tok, model = ff.load_seqcls(adapter=str(checkpoint), num_labels=3)
        label_ids = None
        max_len = 128
    else:
        raise ValueError(method)
    print(f"{method}: checkpoint={checkpoint}, labels={label_ids}, max_len={max_len}", flush=True)
    out: list[dict] = []
    for start in range(0, len(records), batch_size):
        group = records[start:start + batch_size]
        texts = ([ff.chat_prompt(tok, gen_user_content(r["text"])) for r in group]
                 if label_ids is not None else [r["text"] for r in group])
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(ff.model_device(model))
        with torch.inference_mode():
            values = model(**enc, use_cache=False).logits if label_ids is not None else model(**enc).logits
            if label_ids is not None:
                values = values[:, -1, :][:, label_ids]  # left padding: final position is real
        values = values.float().cpu().numpy()
        if values.shape != (len(group), 3) or not np.isfinite(values).all():
            raise RuntimeError("bad class logits")
        for record, scores in zip(group, values):
            out.append({"id": record["id"], "dataset": record["dataset"],
                        "gold": record["label"], "logit_neg": float(scores[0]),
                        "logit_neu": float(scores[1]), "logit_pos": float(scores[2])})
        if (start // batch_size) % 50 == 0:
            print(f"{method}: logits {min(start+batch_size, len(records))}/{len(records)}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def matrix(rows: list[dict]) -> np.ndarray:
    return np.asarray([[r["logit_neg"], r["logit_neu"], r["logit_pos"]] for r in rows], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["instruct_fingpt", "biofinbert"])
    parser.add_argument("--held-out", required=True, choices=["tfns", "fiqa_2018"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results_v2/10_reviews/g3_prior_shift")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    assert_a100()
    key = f"{args.method}_wo_{args.held_out}"
    output = args.out.resolve() / key
    output.mkdir(parents=True, exist_ok=True)
    if (output / "DONE").exists():
        print(f"already complete: {output}")
        return
    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "training_meta.json").is_file() or not any(
        (checkpoint / name).is_file() for name in
        ("adapter_model.safetensors", "adapter_model.bin", "model.safetensors", "pytorch_model.bin")
    ):
        raise FileNotFoundError(f"missing full checkpoint and weights: {checkpoint}")
    train, test = source_rows("train", args.held_out), source_rows("test", args.held_out)
    if len(train) < 50 or not test:
        raise ValueError("insufficient held-out train/test records")

    scores: dict[str, list[dict]] = {}
    for split, records in (("train", train), ("test", test)):
        path = output / f"logits_{split}.jsonl"
        if path.is_file():
            existing = load_jsonl(path)
            if [str(r["id"]) for r in existing] == [str(r["id"]) for r in records]:
                scores[split] = existing
                continue
        scores[split] = logits_for(records, args.method, checkpoint, args.batch_size)
        atomic_jsonl(path, scores[split])

    train_logits, test_logits = matrix(scores["train"]), matrix(scores["test"])
    test_gold = np.asarray([L2I[r["label"]] for r in test])
    f1_before = classification_metrics(test_gold, test_logits.argmax(1))["macro_f1"]
    # Published gap comes from saved 01_baselines and 04_loso predictions. The
    # numerator is the gain under class-logit scoring; this distinction is saved.
    inmix = json.loads((ROOT / "results_v2/01_baselines" / args.method / "quality.json").read_text())
    held = json.loads((ROOT / "results_v2/04_loso" / key / "quality.json").read_text())
    inmix_f1 = float(inmix["per_source"][args.held_out]["macro_f1"])
    held_f1 = float(held["per_source"][args.held_out]["macro_f1"])
    gap = inmix_f1 - held_f1
    rows = []
    selection_ids = {}
    for k in (20, 50):
        for draw in (1, 2, 3):
            # Fixed independent draws, based solely on the held-out train data.
            rng = np.random.default_rng(42 + 1000 * (0 if args.held_out == "tfns" else 1) + draw)
            indices = rng.choice(len(train), size=k, replace=False)
            calib_logits = train_logits[indices]
            target = float(np.mean([train[int(i)]["label"] == "neutral" for i in indices]))
            offset = fit_neutral_offset(calib_logits, target)
            shifted = test_logits.copy()
            shifted[:, 1] += offset
            outcome = classification_metrics(test_gold, shifted.argmax(1))
            calib_shifted = calib_logits.copy()
            calib_shifted[:, 1] += offset
            rows.append({"config": args.method, "held_out": args.held_out, "k": k,
                         "draw": draw, "f1_before": f1_before, "f1_after": outcome["macro_f1"],
                         "gap_recovered": ((outcome["macro_f1"] - f1_before) / gap if gap > 0 else ""),
                         "neutral_offset": offset, "neutral_target": target,
                         "neutral_share_calibration": float(np.mean(calib_shifted.argmax(1) == 1)),
                         "neutral_share_test_before": float(np.mean(test_logits.argmax(1) == 1)),
                         "neutral_share_test_after": outcome["pred_neutral_share"],
                         "inmix_saved_f1": inmix_f1, "heldout_saved_f1": held_f1,
                         "gap_denominator": gap})
            selection_ids[f"k{k}_draw{draw}"] = [train[int(i)]["id"] for i in indices]
    atomic_csv(output / "prior_shift.csv", rows,
               ("config", "held_out", "k", "draw", "f1_before", "f1_after", "gap_recovered",
                "neutral_offset", "neutral_target", "neutral_share_calibration",
                "neutral_share_test_before", "neutral_share_test_after", "inmix_saved_f1",
                "heldout_saved_f1", "gap_denominator"))
    atomic_json(output / "calibration_ids.json", selection_ids)
    atomic_json(output / "manifest.json", provenance(ROOT, {
        "checkpoint": str(checkpoint), "model": args.method, "held_out": args.held_out,
        "n_train": len(train), "n_test": len(test), "label_order": LABELS,
        "generative_label_scoring": "first token of bare label in training prompt" if args.method == "instruct_fingpt" else None,
        "note": "Gap denominator uses saved in-mix and LOSO quality scores; class-logit before score may differ from saved LOSO predictions.",
        "sha256": {name: sha256_file(output / name) for name in
                   ("logits_train.jsonl", "logits_test.jsonl", "prior_shift.csv")} }))
    atomic_write_text(output / "DONE", "G3 complete\n")
    print(f"G3 complete: {output} before={f1_before:.4f} saved_LOSO={held_f1:.4f}")


if __name__ == "__main__":
    main()
