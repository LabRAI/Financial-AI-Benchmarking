#!/usr/bin/env python3
"""Merge a measured LoRA adapter into full BF16 weights on scratch2."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "eval"))
import ffcommon as ff  # noqa: E402
from reviews_common import assert_a100, atomic_json, atomic_write_text, provenance  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=("instruct_fingpt", "biofinbert"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--dest", required=True, type=Path)
    args = parser.parse_args()
    gpu = assert_a100()
    source, dest = args.source.resolve(), args.dest.resolve()
    permitted = Path("/scratch2") / os.environ["USER"]
    if permitted not in source.parents or permitted not in dest.parents:
        raise ValueError("merge source and destination must remain under scratch2")
    if not (source / "training_meta.json").is_file() or not any(
        (source / n).exists() for n in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise RuntimeError("G6 requires a real LoRA adapter and its training metadata")
    if (dest / "MERGED_DONE").is_file():
        print(f"merged weights already available: {dest}")
        return
    if args.method == "instruct_fingpt":
        tokenizer, model = ff.load_causal(adapter=str(source), p="bf16")
    else:
        tokenizer, model = ff.load_seqcls(adapter=str(source), p="bf16", num_labels=3)
    if not hasattr(model, "merge_and_unload"):
        raise RuntimeError("PEFT adapter was not loaded; cannot merge")
    merged = model.merge_and_unload(safe_merge=True)
    dest.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(dest, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(dest)
    shutil.copy2(source / "training_meta.json", dest / "training_meta.json")
    atomic_json(dest / "merge_manifest.json", provenance(ROOT, {
        "source": str(source), "dest": str(dest), "gpu": gpu,
        "config": json.loads((source / "adapter_config.json").read_text())}))
    atomic_write_text(dest / "MERGED_DONE", "Full merged model saved\n")
    print(f"G6 merged {args.method}: {dest}")


if __name__ == "__main__":
    main()
