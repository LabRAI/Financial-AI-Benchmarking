"""Shared, dependency-light utilities for FinFrontier ARR review experiments.

This module intentionally does not import torch or transformers at import time so the
CPU-only preflight and result validators work on login nodes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


LABELS = ("negative", "neutral", "positive")
L2I = {label: i for i, label in enumerate(LABELS)}
SOURCES = (
    "financial_phrasebank",
    "fiqa_2018",
    "tfns",
    "sentfin_1_0",
    "biopharma_dive",
)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git_commit(root: Path | str = ".") -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def sha256_file(path: Path | str, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path | str, *, tolerate_truncated_tail: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError:
                if tolerate_truncated_tail:
                    remainder = handle.read()
                    if not remainder.strip():
                        break
                raise ValueError(f"invalid JSON at {path}:{line_no}")
    return rows


def atomic_write_text(path: Path | str, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_json(path: Path | str, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def atomic_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )


def atomic_csv(path: Path | str, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def stratified(records: Sequence[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Exact sampling algorithm used by pipeline/make_splits.py for 06_datasize."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        buckets[(record["label"], record["dataset"])].append(record)
    total = len(records)
    selected: list[dict[str, Any]] = []
    for key, items_original in sorted(buckets.items()):
        items = list(items_original)
        rng.shuffle(items)
        k = max(1, round(n * len(items) / total)) if n < total else len(items)
        selected.extend(items[:k])
    rng.shuffle(selected)
    return selected[:n] if n < total else selected


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    recalls = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_neg": float(recalls[0]),
        "recall_neu": float(recalls[1]),
        "recall_pos": float(recalls[2]),
        "pred_neutral_share": float(np.mean(np.asarray(y_pred) == 1)),
    }


def per_source_metrics(
    records: Sequence[dict[str, Any]], y_true: Sequence[int], y_pred: Sequence[int]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    datasets = np.asarray([record["dataset"] for record in records], dtype=object)
    for source in SOURCES:
        mask = datasets == source
        metrics = classification_metrics(y_true_arr[mask], y_pred_arr[mask])
        rows.append({"dataset": source, "n": int(mask.sum()), **metrics})
    return rows


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def assert_a100() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"expected exactly one visible CUDA GPU, found {torch.cuda.device_count()}"
        )
    name = torch.cuda.get_device_name(0)
    if "A100" not in name.upper():
        raise RuntimeError(f"A100-only experiment received {name!r}")
    props = torch.cuda.get_device_properties(0)
    return {
        "name": name,
        "total_memory_bytes": int(props.total_memory),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
    }


def provenance(repo_root: Path | str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {
        "timestamp_utc": utc_now(),
        "git_commit": git_commit(repo_root),
        "hostname": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    if extra:
        value.update(extra)
    return value
