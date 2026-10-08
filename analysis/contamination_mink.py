#!/usr/bin/env python3
"""Min-K% contamination diagnostic for the Financial AI benchmark.

Subcommands:
  preflight   Validate the 2,503-row test set and six frozen baseline predictions.
  score       Score a JSONL file with Llama-3.1-8B-Instruct using Min-K% Prob.
  paraphrase  Greedily paraphrase a JSONL file with Qwen2.5-7B-Instruct.
  analyze     Build requested per-example, per-source, and correctness-correlation files.
  validate    Strictly validate the completed output directory.

GPU subcommands are resumable. They write a prefix-validated .partial file and atomically
rename it only after all expected rows have been produced.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


LLAMA_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
QWEN_MODEL = "Qwen/Qwen2.5-7B-Instruct"
PROMPT = (
    "Rewrite this sentence in different words, keeping the meaning and roughly the same "
    "length. Output only the rewritten sentence."
)
METHODS = (
    "clustering_icl",
    "six_part_prompt",
    "llama_rag",
    "palm_cot",
    "had",
    "untuned_base",
)
EXPECTED_N = 2503
EXPECTED_DATASETS = {
    "biopharma_dive": 184,
    "financial_phrasebank": 228,
    "fiqa_2018": 114,
    "sentfin_1_0": 786,
    "tfns": 1191,
}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    tmp.replace(path)


def write_csv(path: str | Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_records(rows: list[dict[str, Any]], *, expected_n: int | None = None) -> None:
    if expected_n is not None and len(rows) != expected_n:
        raise ValueError(f"expected {expected_n} records, found {len(rows)}")
    required = {"id", "dataset", "text"}
    for index, row in enumerate(rows):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"record {index} missing {sorted(missing)}")
        if not str(row["id"]).strip() or not str(row["text"]).strip():
            raise ValueError(f"record {index} has an empty id or text")
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        dupes = [key for key, count in Counter(ids).items() if count > 1][:5]
        raise ValueError(f"duplicate ids: {dupes}")


def parse_env(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in path.read_text(errors="replace").splitlines():
        if "=" in raw:
            key, value = raw.split("=", 1)
            result[key] = value
    return result


def preflight(args: argparse.Namespace) -> None:
    test_rows = read_jsonl(args.test)
    expected_n = args.expected_n if args.strict_full else None
    validate_records(test_rows, expected_n=expected_n)
    test_ids = [str(row["id"]) for row in test_rows]
    full_test_ids = set(test_ids)
    counts = Counter(str(row["dataset"]) for row in test_rows)
    if args.strict_full and dict(counts) != EXPECTED_DATASETS:
        raise ValueError(f"unexpected dataset counts: {dict(counts)}")

    report: dict[str, Any] = {
        "test": str(args.test),
        "n": len(test_rows),
        "dataset_counts": dict(counts),
        "methods": {},
    }
    pred_root = Path(args.pred_root)
    for method in METHODS:
        run_dir = pred_root / method
        env_path = run_dir / "run.env"
        pred_path = run_dir / "predictions.jsonl"
        done_path = run_dir / "DONE"
        for required in (env_path, pred_path, done_path):
            if not required.exists():
                raise FileNotFoundError(f"missing required baseline artifact: {required}")
        env = parse_env(env_path)
        if env.get("FF_KLASS") != "frozen":
            raise ValueError(f"{method}: FF_KLASS={env.get('FF_KLASS')!r}, expected 'frozen'")
        if env.get("FF_BASE") != LLAMA_MODEL:
            raise ValueError(f"{method}: FF_BASE={env.get('FF_BASE')!r}, expected {LLAMA_MODEL!r}")
        preds = read_jsonl(pred_path)
        if args.strict_full and len(preds) != EXPECTED_N:
            raise ValueError(f"{method}: expected {EXPECTED_N} predictions, found {len(preds)}")
        pred_by_id = {str(row.get("id")): row for row in preds}
        if len(pred_by_id) != len(preds):
            raise ValueError(f"{method}: duplicate or missing prediction ids")
        missing = full_test_ids - pred_by_id.keys()
        if missing:
            raise ValueError(f"{method}: missing {len(missing)} requested ids; sample={sorted(missing)[:3]}")
        for row in test_rows:
            pred = pred_by_id[str(row["id"])]
            if pred.get("dataset") != row["dataset"]:
                raise ValueError(f"{method}/{row['id']}: dataset mismatch")
            if "label" in row and pred.get("gold") != row["label"]:
                raise ValueError(f"{method}/{row['id']}: gold-label mismatch")
            if pred.get("pred") not in {"negative", "neutral", "positive"}:
                raise ValueError(f"{method}/{row['id']}: invalid prediction {pred.get('pred')!r}")
        report["methods"][method] = {
            "predictions": len(preds),
            "sha256": sha256(pred_path),
            "class": env["FF_KLASS"],
            "base": env["FF_BASE"],
        }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        write_json(args.json_out, report)
    print("PREFLIGHT PASS")


def completed_prefix(rows: list[dict[str, Any]], partial_path: Path) -> list[dict[str, Any]]:
    if not partial_path.exists():
        return []
    existing = read_jsonl(partial_path)
    if len(existing) > len(rows):
        raise ValueError(f"{partial_path}: partial file is longer than input")
    wanted = [str(row["id"]) for row in rows[: len(existing)]]
    found = [str(row.get("id")) for row in existing]
    if wanted != found:
        raise ValueError(f"{partial_path}: partial ids are not an exact input prefix")
    return existing


def finalized_or_partial(rows: list[dict[str, Any]], out_path: Path) -> tuple[Path, int, bool]:
    if out_path.exists():
        existing = read_jsonl(out_path)
        wanted = [str(row["id"]) for row in rows]
        found = [str(row.get("id")) for row in existing]
        if wanted != found:
            raise ValueError(f"{out_path}: existing final ids do not match input")
        print(f"SKIP complete output: {out_path} ({len(existing)} rows)")
        return Path(str(out_path) + ".partial"), len(existing), True
    partial = Path(str(out_path) + ".partial")
    existing = completed_prefix(rows, partial)
    if existing:
        print(f"RESUME {out_path}: {len(existing)}/{len(rows)} rows already complete")
    return partial, len(existing), False


def load_causal(model_id: str, *, padding_side: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.eval()
    return tokenizer, model


def cmd_score(args: argparse.Namespace) -> None:
    import torch

    rows = read_jsonl(args.input)
    validate_records_for_text_field(rows, args.text_field)
    if args.limit:
        rows = rows[: args.limit]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial, start, complete = finalized_or_partial(rows, out_path)
    if complete:
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer, model = load_causal(args.model, padding_side="right")
    batch_size = args.batch_size
    index = start
    mode = "a" if start else "w"
    started = time.time()
    with partial.open(mode, encoding="utf-8") as handle:
        while index < len(rows):
            chunk = rows[index : index + batch_size]
            texts = [str(row[args.text_field]) for row in chunk]
            try:
                encoded = tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=True,
                    return_special_tokens_mask=True,
                )
                special = encoded.pop("special_tokens_mask")
                encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
                with torch.inference_mode():
                    logits = model(**encoded, use_cache=False).logits[:, :-1, :]
                    targets = encoded["input_ids"][:, 1:]
                    valid = encoded["attention_mask"][:, 1:].bool() & ~special[:, 1:].to("cuda:0").bool()
                    token_logp = torch.log_softmax(logits.float(), dim=-1).gather(
                        -1, targets.unsqueeze(-1)
                    ).squeeze(-1)
                output_rows = []
                for row_no, row in enumerate(chunk):
                    values = token_logp[row_no][valid[row_no]]
                    n_tokens = int(values.numel())
                    if n_tokens < 1:
                        raise ValueError(f"{row['id']}: no scoreable non-special tokens")
                    k_count = max(1, math.ceil(n_tokens * args.k_percent / 100.0))
                    score = float(torch.topk(values, k_count, largest=False).values.mean().item())
                    if not math.isfinite(score):
                        raise ValueError(f"{row['id']}: non-finite Min-K score")
                    output_rows.append(
                        {
                            "id": row["id"],
                            "dataset": row["dataset"],
                            "minK": score,
                            "token_count": n_tokens,
                            "k_count": k_count,
                        }
                    )
                for output in output_rows:
                    handle.write(json.dumps(output, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                index += len(chunk)
                del encoded, logits, targets, valid, token_logp, output_rows
                if index % max(1, batch_size * 10) == 0 or index == len(rows):
                    elapsed = time.time() - started
                    print(f"SCORE {index}/{len(rows)} batch={batch_size} elapsed={elapsed:.1f}s", flush=True)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size <= 1:
                    raise
                batch_size = max(1, batch_size // 2)
                print(f"CUDA OOM: retrying score at batch={batch_size}", file=sys.stderr, flush=True)

    partial.replace(out_path)
    print(f"SCORE COMPLETE: {out_path} rows={len(rows)}")


def validate_records_for_text_field(rows: list[dict[str, Any]], text_field: str) -> None:
    for index, row in enumerate(rows):
        for key in ("id", "dataset", text_field):
            if key not in row:
                raise ValueError(f"record {index} missing {key!r}")
        if not str(row[text_field]).strip():
            raise ValueError(f"record {index} has empty {text_field!r}")
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("input has duplicate ids")


def cmd_paraphrase(args: argparse.Namespace) -> None:
    import torch

    rows = read_jsonl(args.input)
    validate_records(rows)
    if args.limit:
        rows = rows[: args.limit]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial, start, complete = finalized_or_partial(rows, out_path)
    if complete:
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer, model = load_causal(args.model, padding_side="left")
    batch_size = args.batch_size
    index = start
    mode = "a" if start else "w"
    started = time.time()
    with partial.open(mode, encoding="utf-8") as handle:
        while index < len(rows):
            chunk = rows[index : index + batch_size]
            prompts = []
            source_lengths = []
            for row in chunk:
                text = str(row["text"])
                source_lengths.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
                messages = [{"role": "user", "content": f"{PROMPT}\n\nSentence: {text}"}]
                prompts.append(
                    tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                )
            max_new = min(
                args.max_new_tokens,
                max(args.min_new_budget, math.ceil(max(source_lengths) * args.length_multiplier) + 8),
            )
            try:
                encoded = tokenizer(prompts, return_tensors="pt", padding=True)
                encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
                input_width = int(encoded["input_ids"].shape[1])
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        do_sample=False,
                        max_new_tokens=max_new,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                decoded = tokenizer.batch_decode(generated[:, input_width:], skip_special_tokens=True)
                for row, source_len, paraphrase in zip(chunk, source_lengths, decoded):
                    paraphrase = paraphrase.strip()
                    if not paraphrase:
                        raise ValueError(f"{row['id']}: Qwen returned an empty paraphrase")
                    para_len = len(tokenizer(paraphrase, add_special_tokens=False)["input_ids"])
                    output = {
                        "id": row["id"],
                        "dataset": row["dataset"],
                        "text": row["text"],
                        "paraphrase": paraphrase,
                        "source_token_count_qwen": source_len,
                        "paraphrase_token_count_qwen": para_len,
                    }
                    handle.write(json.dumps(output, ensure_ascii=False) + "\n")
                handle.flush()
                index += len(chunk)
                del encoded, generated, decoded
                if index % max(1, batch_size * 5) == 0 or index == len(rows):
                    elapsed = time.time() - started
                    print(
                        f"PARAPHRASE {index}/{len(rows)} batch={batch_size} "
                        f"max_new={max_new} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size <= 1:
                    raise
                batch_size = max(1, batch_size // 2)
                print(f"CUDA OOM: retrying paraphrase at batch={batch_size}", file=sys.stderr, flush=True)

    partial.replace(out_path)
    print(f"PARAPHRASE COMPLETE: {out_path} rows={len(rows)}")


def load_scores(path: str | Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    result = {str(row["id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"{path}: duplicate score ids")
    for row in rows:
        value = float(row["minK"])
        if not math.isfinite(value):
            raise ValueError(f"{path}/{row['id']}: non-finite score")
    return result


def cmd_analyze(args: argparse.Namespace) -> None:
    import numpy as np
    from scipy.stats import pointbiserialr
    from sklearn.metrics import roc_auc_score

    test_rows = read_jsonl(args.test)
    validate_records(test_rows)
    original = load_scores(args.original_scores)
    paraphrase_scores = load_scores(args.paraphrase_scores)
    paraphrases = {str(row["id"]): row for row in read_jsonl(args.paraphrases)}
    wanted = {str(row["id"]) for row in test_rows}
    for name, mapping in (
        ("original scores", original),
        ("paraphrase scores", paraphrase_scores),
        ("paraphrases", paraphrases),
    ):
        if set(mapping) != wanted:
            raise ValueError(
                f"{name}: id mismatch; missing={len(wanted-set(mapping))}, extra={len(set(mapping)-wanted)}"
            )

    score_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        key = str(row["id"])
        orig = float(original[key]["minK"])
        para = float(paraphrase_scores[key]["minK"])
        required = {
            "id": key,
            "dataset": row["dataset"],
            "minK_original": orig,
            "minK_paraphrase": para,
        }
        score_rows.append(required)
        detail = {
            **required,
            "delta_original_minus_paraphrase": orig - para,
            "original_token_count_llama": int(original[key]["token_count"]),
            "paraphrase_token_count_llama": int(paraphrase_scores[key]["token_count"]),
            "original_k_count": int(original[key]["k_count"]),
            "paraphrase_k_count": int(paraphrase_scores[key]["k_count"]),
            "paraphrase_exact_copy": str(paraphrases[key]["paraphrase"]).strip() == str(row["text"]).strip(),
        }
        detail_rows.append(detail)
        by_dataset[str(row["dataset"])].append(required)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    score_fields = ["id", "dataset", "minK_original", "minK_paraphrase"]
    write_csv(out / "scores.csv", score_rows, score_fields)
    with (out / "scores.jsonl.tmp").open("w", encoding="utf-8") as handle:
        for row in score_rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (out / "scores.jsonl.tmp").replace(out / "scores.jsonl")
    detail_fields = list(detail_rows[0])
    write_csv(out / "score_details.csv", detail_rows, detail_fields)

    source_rows: list[dict[str, Any]] = []
    combined_groups = [(dataset, rows) for dataset, rows in sorted(by_dataset.items())]
    combined_groups.append(("ALL", score_rows))
    for dataset, rows in combined_groups:
        orig = np.asarray([r["minK_original"] for r in rows], dtype=float)
        para = np.asarray([r["minK_paraphrase"] for r in rows], dtype=float)
        labels = np.concatenate([np.ones(len(orig)), np.zeros(len(para))])
        values = np.concatenate([orig, para])
        source_rows.append(
            {
                "dataset": dataset,
                "n_sentences": len(rows),
                "mean_minK_original": float(orig.mean()),
                "mean_minK_paraphrase": float(para.mean()),
                "mean_delta_original_minus_paraphrase": float((orig - para).mean()),
                "auroc_original_vs_paraphrase": float(roc_auc_score(labels, values)),
            }
        )
    write_csv(out / "per_source.csv", source_rows, list(source_rows[0]))

    score_by_id = {row["id"]: row for row in score_rows}
    correlation_rows: list[dict[str, Any]] = []
    pred_root = Path(args.pred_root)
    for method in METHODS:
        predictions = read_jsonl(pred_root / method / "predictions.jsonl")
        pred_by_id = {str(row["id"]): row for row in predictions}
        if not wanted.issubset(pred_by_id):
            raise ValueError(f"{method}: predictions are missing requested ids")
        groups: dict[str, list[str]] = defaultdict(list)
        for row in test_rows:
            groups[str(row["dataset"])].append(str(row["id"]))
        for dataset, ids in sorted(groups.items()):
            x = np.asarray([score_by_id[key]["minK_original"] for key in ids], dtype=float)
            correct = np.asarray(
                [pred_by_id[key]["pred"] == pred_by_id[key]["gold"] for key in ids], dtype=int
            )
            if len(np.unique(correct)) < 2 or float(np.std(x)) == 0.0:
                correlation = None
                p_value = None
            else:
                result = pointbiserialr(correct, x)
                correlation = float(result.statistic)
                p_value = float(result.pvalue)
            correlation_rows.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "n": len(ids),
                    "accuracy": float(correct.mean()),
                    "point_biserial_r": correlation,
                    "p_value": p_value,
                }
            )
    write_csv(out / "correlations.csv", correlation_rows, list(correlation_rows[0]))

    summary = {
        "n": len(test_rows),
        "k_percent": args.k_percent,
        "llama_model": LLAMA_MODEL,
        "qwen_model": QWEN_MODEL,
        "paraphrase_prompt": PROMPT,
        "methods": list(METHODS),
        "dataset_counts": dict(Counter(str(row["dataset"]) for row in test_rows)),
        "exact_copy_count": sum(bool(row["paraphrase_exact_copy"]) for row in detail_rows),
        "interpretation": (
            "Higher (less negative) Min-K score is treated as more original/member-like for AUROC. "
            "This is a relative original-vs-paraphrase diagnostic, not proof of membership."
        ),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps({"per_source": source_rows, "summary": summary}, indent=2))
    print(f"ANALYSIS COMPLETE: {out}")


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def cmd_validate(args: argparse.Namespace) -> None:
    out = Path(args.out)
    expected_n = args.expected_n
    required = (
        "paraphrases.jsonl",
        "original_scores.jsonl",
        "paraphrase_scores.jsonl",
        "scores.csv",
        "scores.jsonl",
        "score_details.csv",
        "per_source.csv",
        "correlations.csv",
        "summary.json",
        "run.env",
    )
    for name in required:
        path = out / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"missing or empty: {path}")
    for name in ("paraphrases.jsonl", "original_scores.jsonl", "paraphrase_scores.jsonl", "scores.jsonl"):
        rows = read_jsonl(out / name)
        if len(rows) != expected_n:
            raise ValueError(f"{name}: expected {expected_n} rows, found {len(rows)}")
    scores = csv_rows(out / "scores.csv")
    if len(scores) != expected_n:
        raise ValueError(f"scores.csv: expected {expected_n} rows, found {len(scores)}")
    if list(scores[0]) != ["id", "dataset", "minK_original", "minK_paraphrase"]:
        raise ValueError(f"scores.csv: unexpected columns {list(scores[0])}")
    if len({row["id"] for row in scores}) != expected_n:
        raise ValueError("scores.csv: ids are not unique")
    if Counter(row["dataset"] for row in scores) != Counter(EXPECTED_DATASETS):
        raise ValueError("scores.csv: unexpected per-dataset counts")
    for row in scores:
        for key in ("minK_original", "minK_paraphrase"):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"scores.csv/{row['id']}: non-finite {key}")
    source = csv_rows(out / "per_source.csv")
    if {row["dataset"] for row in source} != set(EXPECTED_DATASETS) | {"ALL"}:
        raise ValueError("per_source.csv: expected five sources plus ALL")
    correlations = csv_rows(out / "correlations.csv")
    expected_pairs = {(method, dataset) for method in METHODS for dataset in EXPECTED_DATASETS}
    found_pairs = {(row["method"], row["dataset"]) for row in correlations}
    if found_pairs != expected_pairs:
        raise ValueError(
            f"correlations.csv: expected {len(expected_pairs)} method/source pairs, found {len(found_pairs)}"
        )
    summary = json.loads((out / "summary.json").read_text())
    if summary.get("n") != expected_n or summary.get("methods") != list(METHODS):
        raise ValueError("summary.json: unexpected n or methods")
    print(f"VALIDATION PASS: {expected_n} examples, 5 sources, 6 methods, 30 correlations")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preflight")
    pre.add_argument("--test", required=True)
    pre.add_argument("--pred-root", required=True)
    pre.add_argument("--expected-n", type=int, default=EXPECTED_N)
    pre.add_argument("--strict-full", action="store_true")
    pre.add_argument("--json-out")
    pre.set_defaults(func=preflight)

    score = sub.add_parser("score")
    score.add_argument("--input", required=True)
    score.add_argument("--text-field", required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--model", default=LLAMA_MODEL)
    score.add_argument("--k-percent", type=float, default=20.0)
    score.add_argument("--batch-size", type=int, default=32)
    score.add_argument("--seed", type=int, default=42)
    score.add_argument("--limit", type=int, default=0)
    score.set_defaults(func=cmd_score)

    para = sub.add_parser("paraphrase")
    para.add_argument("--input", required=True)
    para.add_argument("--out", required=True)
    para.add_argument("--model", default=QWEN_MODEL)
    para.add_argument("--batch-size", type=int, default=32)
    para.add_argument("--max-new-tokens", type=int, default=512)
    para.add_argument("--min-new-budget", type=int, default=32)
    para.add_argument("--length-multiplier", type=float, default=1.5)
    para.add_argument("--seed", type=int, default=42)
    para.add_argument("--limit", type=int, default=0)
    para.set_defaults(func=cmd_paraphrase)

    analyze = sub.add_parser("analyze")
    analyze.add_argument("--test", required=True)
    analyze.add_argument("--original-scores", required=True)
    analyze.add_argument("--paraphrases", required=True)
    analyze.add_argument("--paraphrase-scores", required=True)
    analyze.add_argument("--pred-root", required=True)
    analyze.add_argument("--out", required=True)
    analyze.add_argument("--k-percent", type=float, default=20.0)
    analyze.set_defaults(func=cmd_analyze)

    validate = sub.add_parser("validate")
    validate.add_argument("--out", required=True)
    validate.add_argument("--expected-n", type=int, default=EXPECTED_N)
    validate.set_defaults(func=cmd_validate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
