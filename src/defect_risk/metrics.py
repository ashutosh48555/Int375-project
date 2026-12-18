"""Business-oriented evaluation for defect triage.

Positive class (1) = high-defect batch. A *missed defect* is a high-defect
batch the model clears for fast-track release; a *false alarm* is an
acceptable batch sent to full QA unnecessarily.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

from .config import COST_FALSE_ALARM, COST_MISSED_DEFECT


def expected_cost(y, flag, c_miss=COST_MISSED_DEFECT, c_fa=COST_FALSE_ALARM) -> float:
    """Expected cost per 1,000 batches."""
    y = np.asarray(y).astype(int)
    flag = np.asarray(flag).astype(bool)
    fn = np.sum(~flag & (y == 1))
    fp = np.sum(flag & (y == 0))
    return float((c_miss * fn + c_fa * fp) / len(y) * 1000)


def best_threshold(y, proba, c_miss=COST_MISSED_DEFECT, c_fa=COST_FALSE_ALARM) -> float:
    """Threshold on P(defect) that minimises expected cost (ties -> higher threshold)."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    costs = [expected_cost(y, proba >= t, c_miss, c_fa) for t in grid]
    best = min(costs)
    return float(max(t for t, c in zip(grid, costs) if np.isclose(c, best)))


def evaluate(y, proba, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    flag = proba >= threshold
    n_def, n_ok = int((y == 1).sum()), int((y == 0).sum())
    fn = int(np.sum(~flag & (y == 1)))
    tn = int(np.sum(~flag & (y == 0)))
    fp = int(np.sum(flag & (y == 0)))
    tp = int(np.sum(flag & (y == 1)))
    has_scores = len(np.unique(proba)) > 2
    return {
        "threshold": round(float(threshold), 2),
        "roc_auc": round(roc_auc_score(y, proba), 4) if has_scores else None,
        "pr_auc_defect": round(average_precision_score(y, proba), 4) if has_scores else None,
        "pr_auc_ok": round(average_precision_score(1 - y, 1 - proba), 4) if has_scores else None,
        "brier": round(brier_score_loss(y, proba), 4) if has_scores else None,
        "accuracy": round(accuracy_score(y, flag), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y, flag), 4),
        "defect_recall": round(tp / n_def, 4),
        "missed_defect_rate": round(fn / n_def, 4),
        "ok_fast_track_rate": round(tn / n_ok, 4),
        "cost_per_1000": round(expected_cost(y, flag), 1),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def inspect_everything_cost(y) -> float:
    """Status quo: every batch goes to full QA (no misses, every OK batch is a false alarm)."""
    return expected_cost(y, np.ones(len(y), dtype=bool))


def bootstrap_ci(y, proba, threshold: float, n: int = 1000, seed: int = 0) -> dict:
    """95% percentile bootstrap intervals for the headline hold-out metrics."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(seed)
    keys = ["cost_per_1000", "missed_defect_rate", "ok_fast_track_rate", "accuracy"]
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        m = evaluate(y[idx], proba[idx], threshold)
        for k in keys:
            draws[k].append(m[k])
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in draws.items()}


def cost_curve(y, proba, c_miss=COST_MISSED_DEFECT, c_fa=COST_FALSE_ALARM) -> list[dict]:
    """Expected cost per 1,000 batches at every threshold on the 0.01 grid."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    return [{"threshold": float(t), "cost_per_1000": round(expected_cost(y, proba >= t, c_miss, c_fa), 2)}
            for t in grid]


def calibration_table(y, proba, edges=(0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)) -> list[dict]:
    """How often batches in each predicted-risk band were really high-defect.

    Bands are fixed (not quantiles) so they read as plain statements:
    "of the test batches scored 90-100%, 99% were high-defect".
    """
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (proba >= lo) & ((proba < hi) if hi < 1.0 else (proba <= hi))
        n = int(mask.sum())
        rows.append({
            "band": [lo, hi],
            "n": n,
            "mean_predicted": round(float(proba[mask].mean()), 4) if n else None,
            "observed_defect_rate": round(float(y[mask].mean()), 4) if n else None,
        })
    return rows


def expected_calibration_error(y, proba, bins: int = 10) -> float:
    """Weighted gap between predicted and observed defect rates (equal-width bins)."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    idx = np.minimum((proba * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(proba[m].mean() - y[m].mean())
    return round(float(ece), 4)
