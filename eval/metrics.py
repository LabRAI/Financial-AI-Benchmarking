"""Shared metric functions for the benchmark. Pure functions, no I/O.

Canonical labels: negative=0, neutral=1, positive=2.
Predictions and gold are compared as label STRINGS (case-insensitive).
Requires scikit-learn + numpy.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef,
    precision_recall_fscore_support, confusion_matrix,
)

LABELS = ["negative", "neutral", "positive"]
L2I = {l: i for i, l in enumerate(LABELS)}


def to_ids(labels):
    """Map label strings -> 0/1/2. Unknown/garbage predictions map to neutral(1)."""
    out = []
    for l in labels:
        out.append(L2I.get(str(l).strip().lower(), 1))
    return out


def classification_metrics(y_true, y_pred):
    yt, yp = to_ids(y_true), to_ids(y_pred)
    p, r, f, s = precision_recall_fscore_support(
        yt, yp, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    n = len(yt)
    # macro-F1 over classes that actually occur in the gold labels (robust to a 2-example class)
    present = [i for i in range(3) if s[i] > 0]
    macro_present = float(np.mean([f[i] for i in present])) if present else 0.0
    gold_polar = sum(1 for y in yt if y != 1)
    hedged = sum(1 for y, yy in zip(yt, yp) if y != 1 and yy == 1)
    return {
        "n": n,
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "macro_f1_present_classes": macro_present,
        "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(yt, yp)),
        "per_class": {
            LABELS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                        "support": int(s[i])}
            for i in range(3)
        },
        "gold_neutral_share": float(sum(1 for y in yt if y == 1) / n) if n else 0.0,
        "pred_neutral_share": float(sum(1 for y in yp if y == 1) / n) if n else 0.0,
        "hedge_rate": float(hedged / gold_polar) if gold_polar else 0.0,
        "confusion_matrix": cm.tolist(),
    }


def bootstrap_macro_f1(y_true, y_pred, n=1000, seed=0):
    """95% bootstrap CI on macro-F1 by resampling the test set."""
    rng = np.random.default_rng(seed)
    yt = np.array(to_ids(y_true))
    yp = np.array(to_ids(y_pred))
    N = len(yt)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        scores.append(f1_score(yt[idx], yp[idx], average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return {
        "macro_f1_mean": float(np.mean(scores)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_resamples": n,
    }
