#!/usr/bin/env python3
"""Fast CPU-only tests for deterministic protocol helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))

from reviews_common import classification_metrics, load_jsonl, stratified  # noqa: E402
from reviews_g1_calibrated_prompting import fit_offsets, sample_domain_contexts  # noqa: E402


def main() -> None:
    train = load_jsonl(ROOT / "data" / "merged" / "merged.train.jsonl")
    val = load_jsonl(ROOT / "data" / "merged" / "merged.val.jsonl")

    for n in (100, 300, 1000):
        first = stratified(train, n, 1)
        second = stratified(train, n, 1)
        third = stratified(train, n, 2)
        assert len(first) == n
        assert [row["id"] for row in first] == [row["id"] for row in second]
        assert [row["id"] for row in first] != [row["id"] for row in third]

    contexts_a, length_a = sample_domain_contexts(val, 20, 42)
    contexts_b, length_b = sample_domain_contexts(val, 20, 42)
    assert contexts_a == contexts_b
    assert length_a == length_b and length_a > 1
    assert len(contexts_a) == 20 and len(set(contexts_a)) == 20

    labels = np.asarray([0, 0, 1, 1, 2, 2])
    biased_logits = np.asarray(
        [
            [2.0, 4.0, 0.0],
            [1.5, 3.5, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 2.5, 0.0],
            [0.0, 4.0, 2.0],
            [0.0, 3.5, 1.5],
        ]
    )
    before = classification_metrics(labels, biased_logits.argmax(axis=1))["macro_f1"]
    offsets = fit_offsets(biased_logits, labels)
    after = classification_metrics(labels, (biased_logits + offsets).argmax(axis=1))["macro_f1"]
    assert after >= before
    assert offsets[1] == 0.0

    print("SELFTEST PASS")
    print(f"domain_context_words={length_a}")
    print(f"offset_macro_f1={before:.4f}->{after:.4f}")


if __name__ == "__main__":
    main()
