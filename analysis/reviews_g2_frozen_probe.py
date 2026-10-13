#!/usr/bin/env python3
"""G2: frozen Llama-8B hidden-state linear probe for the ARR revision.

Embeddings are extracted in BF16 inference mode and saved as resumable, float16 NPY
shards under the result directory.  The CPU probe uses L2 multinomial logistic
regression, chooses C on the full validation set, and never touches test labels during
selection.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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
    stratified,
    utc_now,
)


DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LAYERS = (8, 16, 24, 32)


def log(message: str) -> None:
    print(f"[{utc_now()}] {message}", flush=True)


def prompt(text: str) -> str:
    return f"Text: {text}\nSentiment:"


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(temporary, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_model(model_id: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    if int(model.config.num_hidden_layers) < max(LAYERS):
        raise RuntimeError(
            f"model has {model.config.num_hidden_layers} layers; need at least {max(LAYERS)}"
        )
    return tokenizer, model


def validate_partial_manifest(
    embeddings_dir: Path, split: str, manifest: dict[str, Any], layers: Sequence[int]
) -> int:
    expected_start = 0
    for part in manifest.get("parts", []):
        if int(part["start"]) != expected_start:
            raise RuntimeError(f"non-contiguous {split} partial manifest")
        expected_end = int(part["end"])
        for layer in layers:
            filename = part["files"][str(layer)]["filename"]
            path = embeddings_dir / filename
            if not path.exists():
                raise RuntimeError(f"missing resumable shard: {path}")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.shape[0] != expected_end - expected_start:
                raise RuntimeError(f"bad row count in {path}")
            if sha256_file(path) != part["files"][str(layer)]["sha256"]:
                raise RuntimeError(f"hash mismatch in resumable shard: {path}")
        expected_start = expected_end
    return expected_start


def extract_split(
    *,
    split: str,
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    embeddings_dir: Path,
    layers: Sequence[int],
    initial_batch_size: int,
    shard_size: int,
    max_length: int,
) -> dict[str, Any]:
    import torch

    manifest_path = embeddings_dir / f"{split}_manifest.json"
    partial_path = embeddings_dir / f"{split}_manifest.partial.json"
    ids_path = embeddings_dir / f"{split}_ids.jsonl"
    expected_ids = [str(record["id"]) for record in records]
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("ids_sha256") != sha256_file(ids_path):
            raise RuntimeError(f"{split} ids changed after extraction")
        if int(manifest["n_rows"]) != len(records):
            raise RuntimeError(f"{split} manifest row count mismatch")
        log(f"{split}: complete embedding manifest found; skipping extraction")
        return manifest

    embeddings_dir.mkdir(parents=True, exist_ok=True)
    id_rows = [
        {
            "row": index,
            "id": record["id"],
            "dataset": record["dataset"],
            "label": record["label"],
        }
        for index, record in enumerate(records)
    ]
    if ids_path.exists():
        existing_ids = [str(row["id"]) for row in load_jsonl(ids_path)]
        if existing_ids != expected_ids:
            raise RuntimeError(f"{split} ids file does not match current data")
    else:
        atomic_jsonl(ids_path, id_rows)

    if partial_path.exists():
        manifest = json.loads(partial_path.read_text())
    else:
        manifest = {
            "split": split,
            "n_rows_expected": len(records),
            "layers": list(layers),
            "dtype": "float16",
            "parts": [],
        }
    start_row = validate_partial_manifest(embeddings_dir, split, manifest, layers)
    if start_row > len(records):
        raise RuntimeError(f"{split} partial manifest exceeds data")
    log(f"{split}: resume={start_row} pending={len(records) - start_row}")

    buffer: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    buffer_rows = 0
    cursor = start_row
    batch_size = initial_batch_size
    part_index = len(manifest["parts"])

    def flush_buffer() -> None:
        nonlocal buffer_rows, part_index
        if not buffer_rows:
            return
        part_start = cursor - buffer_rows
        part_end = cursor
        part: dict[str, Any] = {
            "part": part_index,
            "start": part_start,
            "end": part_end,
            "files": {},
        }
        for layer in layers:
            array = np.concatenate(buffer[layer], axis=0).astype(np.float16, copy=False)
            if array.shape[0] != buffer_rows:
                raise RuntimeError("embedding buffer row mismatch")
            filename = f"{split}_layer{layer}_part{part_index:03d}.npy"
            path = embeddings_dir / filename
            atomic_npy(path, array)
            part["files"][str(layer)] = {
                "filename": filename,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            buffer[layer].clear()
        manifest["parts"].append(part)
        atomic_json(partial_path, manifest)
        log(f"{split}: saved rows {part_start}:{part_end} in part {part_index}")
        part_index += 1
        buffer_rows = 0

    while cursor < len(records):
        take = min(batch_size, len(records) - cursor, shard_size - buffer_rows)
        batch = records[cursor : cursor + take]
        encoded = tokenizer(
            [prompt(record["text"]) for record in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to("cuda")
        try:
            with torch.inference_mode():
                output = model(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
                last_indices = encoded["attention_mask"].sum(dim=1) - 1
                rows = torch.arange(len(batch), device="cuda")
                for layer in layers:
                    selected = output.hidden_states[layer][rows, last_indices]
                    buffer[layer].append(selected.float().cpu().numpy().astype(np.float16))
            del output, encoded
        except torch.cuda.OutOfMemoryError:
            del encoded
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            log(f"{split}: CUDA OOM; retrying with batch={batch_size}")
            continue
        cursor += len(batch)
        buffer_rows += len(batch)
        if buffer_rows == shard_size or cursor == len(records):
            flush_buffer()
        if cursor % max(512, batch_size) < batch_size or cursor == len(records):
            log(f"{split}: {cursor}/{len(records)}")

    complete = {
        **manifest,
        "n_rows": len(records),
        "hidden_size": int(model.config.hidden_size),
        "ids_filename": ids_path.name,
        "ids_sha256": sha256_file(ids_path),
        "complete": True,
    }
    atomic_json(manifest_path, complete)
    partial_path.unlink(missing_ok=True)
    return complete


def load_layer(embeddings_dir: Path, manifest: dict[str, Any], layer: int) -> np.ndarray:
    arrays = [
        np.load(
            embeddings_dir / part["files"][str(layer)]["filename"],
            allow_pickle=False,
        )
        for part in manifest["parts"]
    ]
    result = np.concatenate(arrays, axis=0)
    if result.shape[0] != int(manifest["n_rows"]):
        raise RuntimeError(f"loaded layer {layer} row count mismatch")
    return result


def fit_best_c(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    c_grid: Sequence[float],
    seed: int,
    max_iter: int,
) -> tuple[float, float, LogisticRegression, StandardScaler]:
    scaler = StandardScaler(copy=True)
    train_scaled = scaler.fit_transform(x_train.astype(np.float32, copy=False))
    val_scaled = scaler.transform(x_val.astype(np.float32, copy=False))
    best: tuple[float, float, LogisticRegression] | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        for c_value in c_grid:
            classifier = LogisticRegression(
                penalty="l2",
                C=float(c_value),
                solver="lbfgs",
                max_iter=max_iter,
                tol=1e-4,
                random_state=seed,
            )
            classifier.fit(train_scaled, y_train)
            predictions = classifier.predict(val_scaled)
            score = classification_metrics(y_val, predictions)["macro_f1"]
            candidate = (score, -float(c_value), classifier)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    assert best is not None
    return -best[1], best[0], best[2], scaler


def run_probe(
    *,
    output: Path,
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
    manifests: dict[str, dict[str, Any]],
    layers: Sequence[int],
    budgets: Sequence[int | str],
    draws: Sequence[int],
    c_grid: Sequence[float],
    max_iter: int,
) -> None:
    embeddings_dir = output / "embeddings"
    y_train_all = np.asarray([L2I[row["label"]] for row in train_records], dtype=np.int64)
    y_val = np.asarray([L2I[row["label"]] for row in val_records], dtype=np.int64)
    y_test = np.asarray([L2I[row["label"]] for row in test_records], dtype=np.int64)
    train_index = {str(row["id"]): index for index, row in enumerate(train_records)}
    probe_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    subset_ids: dict[str, list[str]] = {}

    for layer in layers:
        log(f"probe: loading layer {layer}")
        x_train_all = load_layer(embeddings_dir, manifests["train"], layer)
        x_val = load_layer(embeddings_dir, manifests["val"], layer)
        x_test = load_layer(embeddings_dir, manifests["test"], layer)
        for budget in budgets:
            budget_is_all = str(budget) == "all"
            n_train = len(train_records) if budget_is_all else int(budget)
            budget_draws = (0,) if budget_is_all else tuple(draws)
            for draw in budget_draws:
                if budget_is_all:
                    indices = np.arange(len(train_records), dtype=np.int64)
                    selected_ids = [str(row["id"]) for row in train_records]
                else:
                    selected = stratified(train_records, n_train, draw)
                    selected_ids = [str(row["id"]) for row in selected]
                    indices = np.asarray([train_index[value] for value in selected_ids], dtype=np.int64)
                key = f"n{n_train}_s{draw}"
                subset_ids.setdefault(key, selected_ids)
                log(f"probe: layer={layer} n={n_train} draw={draw} C selection")
                c_value, val_f1, classifier, scaler = fit_best_c(
                    x_train_all[indices],
                    y_train_all[indices],
                    x_val,
                    y_val,
                    c_grid,
                    draw,
                    max_iter,
                )
                test_predictions = classifier.predict(
                    scaler.transform(x_test.astype(np.float32, copy=False))
                )
                metrics = classification_metrics(y_test, test_predictions)
                probe_rows.append(
                    {
                        "layer": layer,
                        "n_train": n_train,
                        "draw": draw,
                        "C": c_value,
                        "val_macro_f1": val_f1,
                        **metrics,
                    }
                )
                for source_metric in per_source_metrics(test_records, y_test, test_predictions):
                    source_rows.append(
                        {
                            "layer": layer,
                            "n_train": n_train,
                            "draw": draw,
                            "C": c_value,
                            **source_metric,
                        }
                    )
                log(
                    f"probe: layer={layer} n={n_train} draw={draw} "
                    f"val={val_f1:.4f} test={metrics['macro_f1']:.4f} C={c_value:g}"
                )
        del x_train_all, x_val, x_test
        gc.collect()

    fields = (
        "layer",
        "n_train",
        "draw",
        "C",
        "val_macro_f1",
        "macro_f1",
        "accuracy",
        "recall_neg",
        "recall_neu",
        "recall_pos",
        "pred_neutral_share",
    )
    source_fields = (
        "layer",
        "n_train",
        "draw",
        "C",
        "dataset",
        "n",
        "macro_f1",
        "accuracy",
        "recall_neg",
        "recall_neu",
        "recall_pos",
        "pred_neutral_share",
    )
    atomic_csv(output / "probe.csv", probe_rows, fields)
    atomic_csv(output / "probe_by_source.csv", source_rows, source_fields)
    atomic_json(output / "subset_ids.json", subset_ids)

    all_rows = [row for row in probe_rows if int(row["n_train"]) == len(train_records)]
    best = max(all_rows, key=lambda row: (row["val_macro_f1"], -int(row["layer"])))
    atomic_json(
        output / "summary.json",
        {
            "best_layer_selected_on_validation_full_train": int(best["layer"]),
            "best_row": best,
            "selection_rule": "highest full-train validation macro-F1; lower layer breaks ties",
            "optional_qwen": "not run in initial priority-1 delivery",
        },
    )


def validate_output(
    *,
    output: Path,
    n_train: int,
    n_val: int,
    n_test: int,
    layers: Sequence[int],
    budgets: Sequence[int | str],
    draws: Sequence[int],
) -> dict[str, Any]:
    import csv

    embeddings_dir = output / "embeddings"
    total_bytes = 0
    total_files = 0
    for split, expected in (("train", n_train), ("val", n_val), ("test", n_test)):
        manifest = json.loads((embeddings_dir / f"{split}_manifest.json").read_text())
        if not manifest.get("complete") or int(manifest["n_rows"]) != expected:
            raise RuntimeError(f"bad {split} manifest")
        if tuple(manifest["layers"]) != tuple(layers):
            raise RuntimeError(f"bad {split} layers")
        if manifest["ids_sha256"] != sha256_file(embeddings_dir / manifest["ids_filename"]):
            raise RuntimeError(f"bad {split} ids hash")
        expected_start = 0
        for part in manifest["parts"]:
            if int(part["start"]) != expected_start:
                raise RuntimeError(f"non-contiguous {split} parts")
            for layer in layers:
                info = part["files"][str(layer)]
                path = embeddings_dir / info["filename"]
                if path.stat().st_size >= 100_000_000:
                    raise RuntimeError(f"embedding shard exceeds GitHub file limit: {path}")
                if sha256_file(path) != info["sha256"]:
                    raise RuntimeError(f"embedding hash mismatch: {path}")
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if array.dtype != np.float16 or list(array.shape) != info["shape"]:
                    raise RuntimeError(f"embedding metadata mismatch: {path}")
                total_bytes += path.stat().st_size
                total_files += 1
            expected_start = int(part["end"])
        if expected_start != expected:
            raise RuntimeError(f"incomplete {split} parts")
    with open(output / "probe.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected_per_layer = sum(1 if str(budget) == "all" else len(draws) for budget in budgets)
    if len(rows) != len(layers) * expected_per_layer:
        raise RuntimeError(f"wrong probe row count {len(rows)}")
    keys = {(int(row["layer"]), int(row["n_train"]), int(row["draw"])) for row in rows}
    if len(keys) != len(rows):
        raise RuntimeError("duplicate probe rows")
    return {
        "n_probe_rows": len(rows),
        "embedding_files": total_files,
        "embedding_bytes": total_bytes,
        "probe_sha256": sha256_file(output / "probe.csv"),
        "summary_sha256": sha256_file(output / "summary.json"),
    }


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item.strip())


def parse_budgets(value: str) -> tuple[int | str, ...]:
    parsed: list[int | str] = []
    for item in value.split(","):
        item = item.strip().lower()
        if not item:
            continue
        parsed.append("all" if item == "all" else int(item))
    return tuple(parsed)


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in value.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results_v2" / "10_reviews" / "g2_frozen_probe",
    )
    parser.add_argument("--layers", default="8,16,24,32")
    parser.add_argument("--budgets", default="100,300,1000,all")
    parser.add_argument("--draws", default="1,2,3")
    parser.add_argument("--c-grid", default="1e-4,1e-3,1e-2,1e-1,1,10,100")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=4096)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--max-train", type=int, default=0, help="smoke only")
    parser.add_argument("--max-val", type=int, default=0, help="smoke only")
    parser.add_argument("--max-test", type=int, default=0, help="smoke only")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="remove only this run's prior work")
    args = parser.parse_args()
    if args.extract_only and args.probe_only:
        raise ValueError("--extract-only and --probe-only are mutually exclusive")

    output = args.output.resolve()
    if args.fresh and output.exists():
        if output == Path("/") or len(output.parts) < 4:
            raise RuntimeError(f"refusing unsafe --fresh target: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    failed = output / "FAILED.json"
    failed.unlink(missing_ok=True)
    if (output / "DONE").exists() and not args.extract_only and not args.probe_only:
        log(f"already complete: {output}")
        return

    try:
        layers = parse_ints(args.layers)
        budgets = parse_budgets(args.budgets)
        draws = parse_ints(args.draws)
        c_grid = parse_floats(args.c_grid)
        if tuple(layers) != LAYERS and not any((args.max_train, args.max_val, args.max_test)):
            raise ValueError(f"full protocol requires layers {LAYERS}, got {layers}")
        train_records = load_jsonl(ROOT / "data" / "merged" / "merged.train.jsonl")
        val_records = load_jsonl(ROOT / "data" / "merged" / "merged.val.jsonl")
        test_records = load_jsonl(ROOT / "data" / "merged" / "merged.test.jsonl")
        if args.max_train:
            train_records = stratified(train_records, args.max_train, 42)
        if args.max_val:
            val_records = stratified(val_records, args.max_val, 42)
        if args.max_test:
            test_records = stratified(test_records, args.max_test, 42)
        for name, records in (("train", train_records), ("val", val_records), ("test", test_records)):
            if len({str(row["id"]) for row in records}) != len(records):
                raise RuntimeError(f"{name} ids are not unique")
        for budget in budgets:
            if str(budget) != "all" and int(budget) > len(train_records):
                raise ValueError(f"budget {budget} exceeds train size {len(train_records)}")

        gpu: dict[str, Any] | None = None
        manifests: dict[str, dict[str, Any]] = {}
        if not args.probe_only:
            gpu = assert_a100()
            atomic_json(
                output / "extraction_metadata.json",
                provenance(ROOT, {"model": args.model, "gpu": gpu, "layers": list(layers)}),
            )
            tokenizer, model = load_model(args.model)
            for split, records in (
                ("train", train_records),
                ("val", val_records),
                ("test", test_records),
            ):
                manifests[split] = extract_split(
                    split=split,
                    records=records,
                    tokenizer=tokenizer,
                    model=model,
                    embeddings_dir=output / "embeddings",
                    layers=layers,
                    initial_batch_size=args.batch_size,
                    shard_size=args.shard_size,
                    max_length=args.max_length,
                )
            del model, tokenizer
            gc.collect()
            import torch

            torch.cuda.empty_cache()
        else:
            extraction = json.loads((output / "extraction_metadata.json").read_text())
            if extraction["model"] != args.model or extraction["layers"] != list(layers):
                raise RuntimeError("GPU extraction model/layers differ from CPU probe request")
            gpu = extraction["gpu"]
            for split in ("train", "val", "test"):
                manifests[split] = json.loads(
                    (output / "embeddings" / f"{split}_manifest.json").read_text()
                )
        if args.extract_only:
            log(f"embedding extraction complete: {output}")
            return

        run_probe(
            output=output,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            manifests=manifests,
            layers=layers,
            budgets=budgets,
            draws=draws,
            c_grid=c_grid,
            max_iter=args.max_iter,
        )
        metadata = provenance(
            ROOT,
            {
                "experiment": "G2 frozen-feature linear probe",
                "model": args.model,
                "prompt": "Text: <sentence>\\nSentiment:",
                "inference_dtype": "bfloat16",
                "saved_embedding_dtype": "float16",
                "embedding_note": (
                    "Float16 NPY shards preserve rerun capability while keeping every file below "
                    "GitHub's 100 MB per-file limit."
                ),
                "hidden_state_indexing": (
                    "Transformers output.hidden_states[layer]: output after that numbered "
                    "decoder block; layer 32 includes the model final norm."
                ),
                "layers": list(layers),
                "budgets": list(budgets),
                "draws": list(draws),
                "c_grid": list(c_grid),
                "probe": {
                    "classifier": "sklearn LogisticRegression",
                    "penalty": "L2",
                    "solver": "lbfgs",
                    "standardization": "StandardScaler fit on each training subset only",
                    "C_selection": "full validation macro-F1",
                    "max_iter": args.max_iter,
                    "sampling": "exact pipeline/make_splits.py stratified algorithm",
                },
                "gpu": gpu,
                "n_train": len(train_records),
                "n_val": len(val_records),
                "n_test": len(test_records),
                "batch_size_requested": args.batch_size,
                "shard_size": args.shard_size,
                "max_length": args.max_length,
                "smoke_limits": {
                    "train": args.max_train,
                    "val": args.max_val,
                    "test": args.max_test,
                },
                "optional_qwen": "deferred so it cannot delay the initial G1/G2 delivery",
            },
        )
        atomic_json(output / "metadata.json", metadata)
        atomic_write_text(
            output / "run.env",
            "\n".join(
                (
                    f"MODEL={args.model}",
                    f"LAYERS={','.join(map(str, layers))}",
                    f"BUDGETS={','.join(map(str, budgets))}",
                    f"DRAWS={','.join(map(str, draws))}",
                    f"C_GRID={','.join(map(str, c_grid))}",
                    f"BATCH_SIZE_REQUESTED={args.batch_size}",
                    f"SHARD_SIZE={args.shard_size}",
                    f"MAX_LENGTH={args.max_length}",
                )
            )
            + "\n",
        )
        validation = validate_output(
            output=output,
            n_train=len(train_records),
            n_val=len(val_records),
            n_test=len(test_records),
            layers=layers,
            budgets=budgets,
            draws=draws,
        )
        atomic_json(output / "validation.json", validation)
        atomic_write_text(output / "DONE", "")
        log(f"SUCCESS G2 complete: {output}")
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
