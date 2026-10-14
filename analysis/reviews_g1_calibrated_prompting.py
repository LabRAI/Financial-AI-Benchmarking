#!/usr/bin/env python3
"""G1: calibrated prompting for the FinFrontier ARR revision.

The GPU pass saves label-word logits for the validation and test sets for the exact
Llama-8B benchmark prompts.  Calibration is then fit using validation data only and
frozen before test evaluation.  Work files are append-only and resumable; DONE is
created only after strict internal validation.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from reviews_common import (  # noqa: E402
    L2I,
    LABELS,
    atomic_csv,
    atomic_json,
    atomic_jsonl,
    atomic_write_text,
    assert_a100,
    classification_metrics,
    load_jsonl,
    per_source_metrics,
    provenance,
    sha256_file,
    softmax,
    stratified,
    utc_now,
)


DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_EMBEDDER = "sentence-transformers/all-mpnet-base-v2"
METHODS = (
    "untuned_base",
    "clustering_icl",
    "clustering_icl_prior_matched",
    "llama_rag",
)
SYSTEM = (
    "You are an expert in financial sentiment analysis. Given a financial text "
    "(news, headline, tweet, or statement), determine the sentiment it expresses "
    "toward the relevant financial entity, event, or market. "
    "Answer with exactly one word: negative, neutral, or positive."
)
FEW_SHOT = (
    (
        "The company 's profit totaled Ls 578,100 in H1 2007 , down 30.9 % year-on-year .",
        "negative",
    ),
    ("The medium-term operative targets of the company remain unchanged .", "neutral"),
    ("Fiskars Brands report net sales of EUR 145.8 mn , up from EUR 138.4 mn .", "positive"),
)
CONTENT_FREE = ("N/A", "", "[MASK]")
RAG_SIM = 0.50
RAG_DUP = 0.97
RAG_MAX_CTX = 5


def log(message: str) -> None:
    print(f"[{utc_now()}] {message}", flush=True)


def chat_prompt(tokenizer: Any, user: str, system: str | None = None) -> str:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        if system:
            messages = [{"role": "user", "content": system + "\n\n" + user}]
            try:
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        return (system + "\n\n" if system else "") + user + "\n"


def untuned_prompt(text: str) -> str:
    lines = ["Classify the financial sentiment of the text as negative, neutral, or positive.\n"]
    for example, label in FEW_SHOT:
        lines.extend((f"Text: {example}", f"Sentiment: {label}\n"))
    lines.extend((f"Text: {text}", "Sentiment:"))
    return "\n".join(lines)


def demo_prefix(demos: Sequence[dict[str, Any]]) -> str:
    lines = ["Here are some labeled examples:", ""]
    for demo in demos:
        lines.extend((f"Text: {demo['text']}", f"Sentiment: {demo['label']}", ""))
    return "\n".join(lines) + "\n"


def clustering_prompt(tokenizer: Any, prefix: str, text: str) -> str:
    user = f"{prefix}Classify the following.\nText: {text}\nSentiment:"
    return chat_prompt(tokenizer, user, system=SYSTEM)


def rag_prompt(tokenizer: Any, text: str, contexts: Sequence[str]) -> str:
    parts: list[str] = []
    if contexts:
        parts.append(
            "Background context retrieved from related financial texts "
            "(may be partially irrelevant; use only if helpful):"
        )
        parts.extend(f"- {context}" for context in contexts)
        parts.append("")
    parts.extend(
        (
            "Classify the sentiment of the following financial statement.",
            f"Text: {text}",
            "Sentiment:",
        )
    )
    return chat_prompt(tokenizer, "\n".join(parts), system=SYSTEM)


def sample_domain_contexts(records: Sequence[dict[str, Any]], n: int, seed: int) -> tuple[list[str], int]:
    """Fei et al. implementation: 20 random texts of average corpus word length.

    Unlike their evaluation code, this experiment samples from validation rather than test
    because the review specification requires every calibration estimate to be frozen before
    test.
    """
    all_words: list[str] = []
    lengths: list[int] = []
    for record in records:
        words = record["text"].lower().split()
        all_words.extend(words)
        lengths.append(len(words))
    average_length = int(np.mean(lengths))
    draw_length = int(average_length + 1)  # authors' ceil() returns int(x + 1)
    rng = np.random.RandomState(seed)
    contexts = [
        " ".join(rng.choice(all_words, size=draw_length, replace=True).tolist()) + " ."
        for _ in range(n)
    ]
    return contexts, draw_length


def load_embedder(model_id: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        model_id,
        device="cuda",
        cache_folder=os.environ.get("HF_HUB_CACHE"),
        local_files_only=True,
    )


def select_cluster_demos(
    pool: Sequence[dict[str, Any]],
    embedder: Any,
    counts: dict[str, int],
    seed: int,
) -> list[dict[str, Any]]:
    demos: list[dict[str, Any]] = []
    for label in LABELS:
        records = [record for record in pool if record["label"] == label]
        k = min(counts[label], len(records))
        if not k:
            continue
        embeddings = embedder.encode(
            [record["text"] for record in records],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=256,
        )
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(embeddings)
        for cluster_id in range(k):
            members = np.where(km.labels_ == cluster_id)[0]
            distances = np.linalg.norm(
                embeddings[members] - km.cluster_centers_[cluster_id], axis=1
            )
            demos.append(records[members[int(distances.argmin())]])
    return demos


def prepare_rag_contexts(
    pool: Sequence[dict[str, Any]],
    queries: Sequence[str],
    embedder: Any,
    batch_size: int = 128,
) -> dict[str, list[str]]:
    seen: set[str] = set()
    corpus: list[str] = []
    for record in pool:
        text = record["text"]
        if text not in seen:
            seen.add(text)
            corpus.append(text)
    corpus_embeddings = embedder.encode(
        corpus,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=256,
    )
    unique_queries = list(dict.fromkeys(queries))
    result: dict[str, list[str]] = {}
    for start in range(0, len(unique_queries), batch_size):
        batch = unique_queries[start : start + batch_size]
        query_embeddings = embedder.encode(
            batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=batch_size,
        )
        similarities = query_embeddings @ corpus_embeddings.T
        for text, row in zip(batch, similarities):
            kept: list[str] = []
            for index in np.argsort(-row):
                similarity = float(row[index])
                if similarity >= RAG_DUP:
                    continue
                if similarity < RAG_SIM:
                    break
                kept.append(corpus[index])
                if len(kept) >= RAG_MAX_CTX:
                    break
            result[text] = kept
        log(f"RAG retrieval {min(start + len(batch), len(unique_queries))}/{len(unique_queries)}")
    return result


def load_llama(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    return tokenizer, model


def label_token_metadata(tokenizer: Any) -> tuple[list[int], dict[str, Any]]:
    ids: list[int] = []
    metadata: dict[str, Any] = {}
    for label in LABELS:
        token_ids = tokenizer.encode(" " + label, add_special_tokens=False)
        if not token_ids:
            token_ids = tokenizer.encode(label, add_special_tokens=False)
        if not token_ids:
            raise RuntimeError(f"tokenizer produced no token for {label}")
        ids.append(int(token_ids[0]))
        metadata[label] = {
            "all_token_ids": [int(value) for value in token_ids],
            "scored_token_id": int(token_ids[0]),
            "scored_token": tokenizer.convert_ids_to_tokens(int(token_ids[0])),
        }
    if len(set(ids)) != 3:
        raise RuntimeError(f"label token ids are not distinct: {ids}")
    return ids, metadata


def score_prompt_batch(
    tokenizer: Any,
    model: Any,
    prompts: Sequence[str],
    label_ids: Sequence[int],
    max_length: int,
) -> np.ndarray:
    """Score only the final hidden state against the three LM-head rows.

    This is numerically equivalent to selecting three entries from the full next-token
    vocabulary logits, while avoiding a B x T x vocabulary allocation.
    """
    import torch

    encoded = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to("cuda")
    with torch.inference_mode():
        base = model.model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            use_cache=False,
            return_dict=True,
        )
        final_hidden = base.last_hidden_state[:, -1, :]
        output_layer = model.get_output_embeddings()
        selected_weight = output_layer.weight[torch.as_tensor(label_ids, device="cuda")]
        scores = final_hidden.to(selected_weight.dtype) @ selected_weight.T
        if getattr(output_layer, "bias", None) is not None:
            scores += output_layer.bias[torch.as_tensor(label_ids, device="cuda")]
    return scores.float().cpu().numpy()


def resumable_score(
    *,
    records: Sequence[dict[str, Any]],
    method: str,
    split: str,
    prompt_fn: Callable[[str], str],
    tokenizer: Any,
    model: Any,
    label_ids: Sequence[int],
    output: Path,
    initial_batch_size: int,
    max_length: int,
) -> list[dict[str, Any]]:
    import torch

    work = output / "_work" / f"logits_{split}.{method}.jsonl"
    work.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = load_jsonl(work, tolerate_truncated_tail=True) if work.exists() else []
    # Remove a possibly truncated final line before reopening in append mode.
    if work.exists():
        atomic_jsonl(work, existing_rows)
    existing: dict[str, dict[str, Any]] = {str(row["id"]): row for row in existing_rows}
    pending = [record for record in records if str(record["id"]) not in existing]
    batch_size = initial_batch_size
    log(f"{method}/{split}: resume={len(existing)} pending={len(pending)} batch={batch_size}")
    with open(work, "a", encoding="utf-8", buffering=1) as handle:
        index = 0
        while index < len(pending):
            batch = pending[index : index + batch_size]
            prompts = [prompt_fn(record["text"]) for record in batch]
            try:
                logits = score_prompt_batch(
                    tokenizer, model, prompts, label_ids, max_length=max_length
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                log(f"{method}/{split}: CUDA OOM; retrying with batch={batch_size}")
                continue
            for record, values in zip(batch, logits):
                row = {
                    "id": record["id"],
                    "dataset": record["dataset"],
                    "gold": record["label"],
                    "method": method,
                    "logit_neg": float(values[0]),
                    "logit_neu": float(values[1]),
                    "logit_pos": float(values[2]),
                }
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                existing[str(record["id"])] = row
            handle.flush()
            os.fsync(handle.fileno())
            index += len(batch)
            if index % max(128, batch_size) < batch_size or index == len(pending):
                log(f"{method}/{split}: {len(existing)}/{len(records)}")
    ordered = [existing[str(record["id"])] for record in records]
    if len(ordered) != len(records):
        raise RuntimeError(f"{method}/{split} incomplete")
    atomic_jsonl(work, ordered)
    return ordered


def score_content_free(
    *,
    method: str,
    prompt_fn: Callable[[str], str],
    cc_inputs: Sequence[str],
    dc_inputs: Sequence[str],
    tokenizer: Any,
    model: Any,
    label_ids: Sequence[int],
    max_length: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for calibration, inputs in (("contextual", cc_inputs), ("domain_context", dc_inputs)):
        logits = score_prompt_batch(
            tokenizer,
            model,
            [prompt_fn(text) for text in inputs],
            label_ids,
            max_length=max_length,
        )
        for index, (text, values) in enumerate(zip(inputs, logits)):
            rows.append(
                {
                    "method": method,
                    "calibration": calibration,
                    "input_index": index,
                    "input": text,
                    "logit_neg": float(values[0]),
                    "logit_neu": float(values[1]),
                    "logit_pos": float(values[2]),
                }
            )
    return rows


def logits_matrix(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [[row["logit_neg"], row["logit_neu"], row["logit_pos"]] for row in rows],
        dtype=np.float64,
    )


def fit_offsets(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Deterministic coarse-to-fine macro-F1 search with neutral offset fixed at zero."""
    best = (float("-inf"), float("inf"), 0.0, 0.0)
    center_neg = 0.0
    center_pos = 0.0
    schedules = ((12.0, 1.0), (1.0, 0.2), (0.2, 0.04), (0.04, 0.01))
    for radius, step in schedules:
        neg_values = np.arange(center_neg - radius, center_neg + radius + step / 2, step)
        pos_values = np.arange(center_pos - radius, center_pos + radius + step / 2, step)
        for neg in neg_values:
            for pos in pos_values:
                offsets = np.asarray([neg, 0.0, pos])
                predictions = np.argmax(logits + offsets, axis=1)
                score = classification_metrics(labels, predictions)["macro_f1"]
                norm = float(neg * neg + pos * pos)
                candidate = (score, -norm, -abs(float(neg)), -abs(float(pos)))
                incumbent = (best[0], -best[1], -abs(best[2]), -abs(best[3]))
                if candidate > incumbent:
                    best = (score, norm, float(neg), float(pos))
        center_neg, center_pos = best[2], best[3]
    return np.asarray([center_neg, 0.0, center_pos], dtype=np.float64)


def analyse(
    *,
    output: Path,
    val_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
    content_rows: Sequence[dict[str, Any]],
    offset_budgets: Sequence[int],
    draws: Sequence[int],
) -> None:
    val_all = load_jsonl(output / "logits_val.jsonl")
    test_all = load_jsonl(output / "logits_test.jsonl")
    calibration_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    parameters: dict[str, Any] = {
        "contextual_inputs": list(CONTENT_FREE),
        "methods": {},
        "offset_subsets": {},
    }
    expected_val_ids = [str(record["id"]) for record in val_records]
    expected_test_ids = [str(record["id"]) for record in test_records]
    val_labels = np.asarray([L2I[record["label"]] for record in val_records], dtype=np.int64)
    test_labels = np.asarray([L2I[record["label"]] for record in test_records], dtype=np.int64)

    def add_result(
        method: str,
        calibration: str,
        n_labels: int,
        draw: int,
        predictions: np.ndarray,
        detail: dict[str, Any],
    ) -> None:
        metrics = classification_metrics(test_labels, predictions)
        row = {
            "method": method,
            "calibration": calibration,
            "n_labels": n_labels,
            "draw": draw,
            **metrics,
            **detail,
        }
        calibration_rows.append(row)
        for source_metric in per_source_metrics(test_records, test_labels, predictions):
            source_rows.append(
                {
                    "method": method,
                    "calibration": calibration,
                    "n_labels": n_labels,
                    "draw": draw,
                    **source_metric,
                }
            )

    for method in METHODS:
        val_rows = [row for row in val_all if row["method"] == method]
        test_rows = [row for row in test_all if row["method"] == method]
        if [str(row["id"]) for row in val_rows] != expected_val_ids:
            raise RuntimeError(f"validation row order mismatch for {method}")
        if [str(row["id"]) for row in test_rows] != expected_test_ids:
            raise RuntimeError(f"test row order mismatch for {method}")
        val_logits = logits_matrix(val_rows)
        test_logits = logits_matrix(test_rows)
        method_parameters: dict[str, Any] = {}

        plain_predictions = np.argmax(test_logits, axis=1)
        add_result(method, "plain_argmax", 0, 0, plain_predictions, {})

        method_content = [row for row in content_rows if row["method"] == method]
        for calibration_name, row_name in (
            ("contextual_zhao2021", "contextual"),
            ("domain_context_fei2023", "domain_context"),
        ):
            relevant = [row for row in method_content if row["calibration"] == row_name]
            probabilities = softmax(logits_matrix(relevant), axis=1)
            prior = probabilities.mean(axis=0)
            prior = prior / prior.sum()
            calibrated = np.log(np.maximum(softmax(test_logits), 1e-300)) - np.log(
                np.maximum(prior, 1e-300)
            )
            predictions = np.argmax(calibrated, axis=1)
            method_parameters[calibration_name] = {"prior": prior.tolist(), "n_inputs": len(relevant)}
            add_result(
                method,
                calibration_name,
                0,
                0,
                predictions,
                {
                    "offset_neg": "",
                    "offset_neu": "",
                    "offset_pos": "",
                },
            )

        for budget in offset_budgets:
            if budget > len(val_records):
                raise ValueError(f"offset budget {budget} exceeds validation size {len(val_records)}")
            for draw in draws:
                selected = stratified(val_records, budget, draw)
                selected_ids = [str(record["id"]) for record in selected]
                index_by_id = {str(record["id"]): index for index, record in enumerate(val_records)}
                indices = np.asarray([index_by_id[value] for value in selected_ids], dtype=np.int64)
                offsets = fit_offsets(val_logits[indices], val_labels[indices])
                predictions = np.argmax(test_logits + offsets, axis=1)
                key = f"n{budget}_s{draw}"
                parameters["offset_subsets"][key] = selected_ids
                method_parameters.setdefault("class_offset", {})[key] = offsets.tolist()
                add_result(
                    method,
                    "class_offset",
                    budget,
                    draw,
                    predictions,
                    {
                        "offset_neg": float(offsets[0]),
                        "offset_neu": float(offsets[1]),
                        "offset_pos": float(offsets[2]),
                    },
                )
        parameters["methods"][method] = method_parameters

    calibration_fields = (
        "method",
        "calibration",
        "n_labels",
        "draw",
        "macro_f1",
        "accuracy",
        "recall_neg",
        "recall_neu",
        "recall_pos",
        "pred_neutral_share",
        "offset_neg",
        "offset_neu",
        "offset_pos",
    )
    source_fields = (
        "method",
        "calibration",
        "n_labels",
        "draw",
        "dataset",
        "n",
        "macro_f1",
        "accuracy",
        "recall_neg",
        "recall_neu",
        "recall_pos",
        "pred_neutral_share",
    )
    atomic_csv(output / "calibration.csv", calibration_rows, calibration_fields)
    atomic_csv(output / "calibration_by_source.csv", source_rows, source_fields)
    atomic_json(output / "calibration_parameters.json", parameters)
    atomic_json(
        output / "summary.json",
        {
            "n_val": len(val_records),
            "n_test": len(test_records),
            "methods": list(METHODS),
            "interpretation": "Compare prespecified calibration rows; do not select a method using test macro-F1.",
        },
    )


def validate_output(
    output: Path,
    n_val: int,
    n_test: int,
    offset_budgets: Sequence[int],
    draws: Sequence[int],
) -> dict[str, Any]:
    val_rows = load_jsonl(output / "logits_val.jsonl")
    test_rows = load_jsonl(output / "logits_test.jsonl")
    content_rows = load_jsonl(output / "calibration_inputs.jsonl")
    if len(val_rows) != len(METHODS) * n_val:
        raise RuntimeError(f"wrong val row count {len(val_rows)}")
    if len(test_rows) != len(METHODS) * n_test:
        raise RuntimeError(f"wrong test row count {len(test_rows)}")
    if len(content_rows) != len(METHODS) * (len(CONTENT_FREE) + 20):
        raise RuntimeError(f"wrong content-free row count {len(content_rows)}")
    for rows, expected_n, name in ((val_rows, n_val, "val"), (test_rows, n_test, "test")):
        keys = {(row["method"], str(row["id"])) for row in rows}
        if len(keys) != len(METHODS) * expected_n:
            raise RuntimeError(f"duplicate or missing {name} method/id keys")
        values = logits_matrix(rows)
        if not np.isfinite(values).all():
            raise RuntimeError(f"non-finite {name} logits")
    import csv

    with open(output / "calibration.csv", newline="", encoding="utf-8") as handle:
        calibration_rows = list(csv.DictReader(handle))
    expected_per_method = 3 + len(offset_budgets) * len(draws)
    if len(calibration_rows) != len(METHODS) * expected_per_method:
        raise RuntimeError(f"wrong calibration row count {len(calibration_rows)}")
    return {
        "n_val_logits": len(val_rows),
        "n_test_logits": len(test_rows),
        "n_calibration_inputs": len(content_rows),
        "n_calibration_rows": len(calibration_rows),
        "sha256": {
            name: sha256_file(output / name)
            for name in (
                "logits_val.jsonl",
                "logits_test.jsonl",
                "calibration.csv",
                "calibration_parameters.json",
            )
        },
    }


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results_v2" / "10_reviews" / "g1_calibrated_prompting",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-limit", type=int, default=0, help="smoke only")
    parser.add_argument("--max-val", type=int, default=0, help="smoke only")
    parser.add_argument("--max-test", type=int, default=0, help="smoke only")
    parser.add_argument("--offset-budgets", default="100,300")
    parser.add_argument("--draws", default="1,2,3")
    parser.add_argument("--fresh", action="store_true", help="remove only this run's prior work")
    args = parser.parse_args()

    output = args.output.resolve()
    if args.fresh and output.exists():
        if output == Path("/") or len(output.parts) < 4:
            raise RuntimeError(f"refusing unsafe --fresh target: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    failed = output / "FAILED.json"
    failed.unlink(missing_ok=True)
    if (output / "DONE").exists():
        log(f"already complete: {output}")
        return

    try:
        gpu = assert_a100()
        train_records = load_jsonl(ROOT / "data" / "merged" / "merged.train.jsonl")
        val_records = load_jsonl(ROOT / "data" / "merged" / "merged.val.jsonl")
        test_records = load_jsonl(ROOT / "data" / "merged" / "merged.test.jsonl")
        if args.pool_limit:
            train_records = stratified(train_records, args.pool_limit, args.seed)
        if args.max_val:
            val_records = stratified(val_records, args.max_val, args.seed)
        if args.max_test:
            test_records = stratified(test_records, args.max_test, args.seed)
        if len({str(row["id"]) for row in val_records}) != len(val_records):
            raise RuntimeError("validation ids are not unique")
        if len({str(row["id"]) for row in test_records}) != len(test_records):
            raise RuntimeError("test ids are not unique")

        offset_budgets = parse_ints(args.offset_budgets)
        draws = parse_ints(args.draws)
        domain_inputs, domain_length = sample_domain_contexts(val_records, 20, args.seed)

        log("preparing Clustering-ICL demonstrations and LLaMA-RAG retrieval")
        embedder = load_embedder(args.embedder)
        regular_demos = select_cluster_demos(
            train_records,
            embedder,
            {"negative": 2, "neutral": 2, "positive": 2},
            args.seed,
        )
        prior_demos = select_cluster_demos(
            train_records,
            embedder,
            {"negative": 1, "neutral": 3, "positive": 2},
            args.seed,
        )
        all_query_texts = (
            [record["text"] for record in val_records]
            + [record["text"] for record in test_records]
            + list(CONTENT_FREE)
            + domain_inputs
        )
        rag_contexts = prepare_rag_contexts(train_records, all_query_texts, embedder)
        del embedder
        gc.collect()
        import torch

        torch.cuda.empty_cache()

        tokenizer, model = load_llama(args.model)
        label_ids, label_tokens = label_token_metadata(tokenizer)
        prefixes = {
            "clustering_icl": demo_prefix(regular_demos),
            "clustering_icl_prior_matched": demo_prefix(prior_demos),
        }
        prompt_functions: dict[str, Callable[[str], str]] = {
            "untuned_base": untuned_prompt,
            "clustering_icl": lambda text: clustering_prompt(
                tokenizer, prefixes["clustering_icl"], text
            ),
            "clustering_icl_prior_matched": lambda text: clustering_prompt(
                tokenizer, prefixes["clustering_icl_prior_matched"], text
            ),
            "llama_rag": lambda text: rag_prompt(tokenizer, text, rag_contexts[text]),
        }

        val_all: list[dict[str, Any]] = []
        test_all: list[dict[str, Any]] = []
        content_all: list[dict[str, Any]] = []
        for method in METHODS:
            prompt_fn = prompt_functions[method]
            val_all.extend(
                resumable_score(
                    records=val_records,
                    method=method,
                    split="val",
                    prompt_fn=prompt_fn,
                    tokenizer=tokenizer,
                    model=model,
                    label_ids=label_ids,
                    output=output,
                    initial_batch_size=args.batch_size,
                    max_length=args.max_length,
                )
            )
            test_all.extend(
                resumable_score(
                    records=test_records,
                    method=method,
                    split="test",
                    prompt_fn=prompt_fn,
                    tokenizer=tokenizer,
                    model=model,
                    label_ids=label_ids,
                    output=output,
                    initial_batch_size=args.batch_size,
                    max_length=args.max_length,
                )
            )
            content_all.extend(
                score_content_free(
                    method=method,
                    prompt_fn=prompt_fn,
                    cc_inputs=CONTENT_FREE,
                    dc_inputs=domain_inputs,
                    tokenizer=tokenizer,
                    model=model,
                    label_ids=label_ids,
                    max_length=args.max_length,
                )
            )

        atomic_jsonl(output / "logits_val.jsonl", val_all)
        atomic_jsonl(output / "logits_test.jsonl", test_all)
        atomic_jsonl(output / "calibration_inputs.jsonl", content_all)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

        analyse(
            output=output,
            val_records=val_records,
            test_records=test_records,
            content_rows=content_all,
            offset_budgets=offset_budgets,
            draws=draws,
        )
        metadata = provenance(
            ROOT,
            {
                "experiment": "G1 calibrated prompting",
                "model": args.model,
                "embedder": args.embedder,
                "gpu": gpu,
                "seed": args.seed,
                "labels": list(LABELS),
                "label_tokens": label_tokens,
                "n_train_pool": len(train_records),
                "n_val": len(val_records),
                "n_test": len(test_records),
                "batch_size_requested": args.batch_size,
                "max_length": args.max_length,
                "contextual_inputs": list(CONTENT_FREE),
                "domain_context": {
                    "source": "validation text only",
                    "n_pseudo_texts": 20,
                    "words_per_pseudo_text": domain_length,
                    "sampling": "with replacement; NumPy RandomState(42); Fei et al. authors' code",
                },
                "clustering_demo_counts": {
                    "standard": Counter(row["label"] for row in regular_demos),
                    "prior_matched": Counter(row["label"] for row in prior_demos),
                },
                "clustering_demo_ids": {
                    "standard": [row["id"] for row in regular_demos],
                    "prior_matched": [row["id"] for row in prior_demos],
                },
                "rag": {"similarity": RAG_SIM, "duplicate": RAG_DUP, "max_contexts": RAG_MAX_CTX},
                "offset_budgets": list(offset_budgets),
                "draws": list(draws),
                "class_offset_fit": {
                    "objective": "validation macro-F1",
                    "identifiability": "neutral offset fixed to 0; negative and positive searched",
                    "search": "deterministic coarse-to-fine grid",
                    "test_labels_used": False,
                },
                "smoke_limits": {
                    "pool": args.pool_limit,
                    "val": args.max_val,
                    "test": args.max_test,
                },
            },
        )
        # Convert Counters nested in metadata to ordinary dictionaries.
        metadata["clustering_demo_counts"] = {
            key: dict(value) for key, value in metadata["clustering_demo_counts"].items()
        }
        atomic_json(output / "metadata.json", metadata)
        atomic_write_text(
            output / "run.env",
            "\n".join(
                (
                    f"MODEL={args.model}",
                    f"EMBEDDER={args.embedder}",
                    f"SEED={args.seed}",
                    f"BATCH_SIZE_REQUESTED={args.batch_size}",
                    f"MAX_LENGTH={args.max_length}",
                    f"OFFSET_BUDGETS={','.join(map(str, offset_budgets))}",
                    f"DRAWS={','.join(map(str, draws))}",
                )
            )
            + "\n",
        )
        validation = validate_output(
            output, len(val_records), len(test_records), offset_budgets, draws
        )
        atomic_json(output / "validation.json", validation)
        atomic_write_text(output / "DONE", "")
        log(f"SUCCESS G1 complete: {output}")
    except BaseException as error:
        atomic_json(
            failed,
            {
                "timestamp_utc": utc_now(),
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
