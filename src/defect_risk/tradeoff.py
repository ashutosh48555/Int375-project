"""Re-pick the decision threshold for a different cost of a missed defect.

The threshold is always chosen on out-of-fold scores from the training split
(never on the hold-out), then reported on the hold-out. That is the same
protocol `train.py` uses, so moving the slider in the app is honest: it never
peeks at the test set to choose.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import ARTIFACTS_DIR, COST_FALSE_ALARM
from .metrics import best_threshold, cost_curve, evaluate, expected_cost


@lru_cache(maxsize=4)
def load_scores(scenario: str = "inspection_triage", artifacts_dir: str | Path = ARTIFACTS_DIR) -> pd.DataFrame:
    """Saved scores: split ('cv' = out-of-fold on the 80%, 'test' = hold-out), label, P(defect)."""
    return pd.read_csv(Path(artifacts_dir) / f"{scenario}_scores.csv")


def for_cost_ratio(miss_cost: float, scenario: str = "inspection_triage",
                   scores: pd.DataFrame | None = None) -> dict:
    """Threshold that minimises cost when a missed defect costs `miss_cost` false alarms."""
    s = load_scores(scenario) if scores is None else scores
    cv, te = s[s.split == "cv"], s[s.split == "test"]
    thr = best_threshold(cv.y, cv.p, miss_cost, COST_FALSE_ALARM)
    test = evaluate(te.y, te.p, thr)
    # `evaluate` uses the default 10:1 cost; recompute cost at this ratio.
    test["cost_per_1000"] = round(expected_cost(te.y, te.p >= thr, miss_cost, COST_FALSE_ALARM), 1)
    inspect_all = expected_cost(te.y, [True] * len(te), miss_cost, COST_FALSE_ALARM)
    rule_cost = (round(expected_cost(te.y, te.rule_flag.astype(bool), miss_cost, COST_FALSE_ALARM), 1)
                 if "rule_flag" in te and te.rule_flag.notna().all() else None)
    return {
        "miss_cost": miss_cost,
        "threshold": thr,
        "test": test,
        "inspect_everything_cost_per_1000": round(inspect_all, 1),
        "rule_cost_per_1000": rule_cost,
        "cv_curve": cost_curve(cv.y, cv.p, miss_cost, COST_FALSE_ALARM),
        "cv_inspect_everything_cost_per_1000": round(
            expected_cost(cv.y, [True] * len(cv), miss_cost, COST_FALSE_ALARM), 1),
    }
