"""Per-batch explanations: which signals pushed this batch's risk up or down.

Uses SHAP values from the tree model. A SHAP value is the change in the
model's log-odds of "high-defect" caused by this signal's value, compared
with an average batch. Positive = pushes toward full QA.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import shap

from .config import FEATURE_LABELS
from .predict import load_bundle


@lru_cache(maxsize=4)
def _explainer(scenario: str):
    model = load_bundle(scenario)["model"]
    final = model[-1] if hasattr(model, "steps") else model
    return shap.TreeExplainer(final)


def _transform(model, X: pd.DataFrame):
    return model[:-1].transform(X) if hasattr(model, "steps") else X


def contributions(rows: pd.DataFrame, scenario: str = "inspection_triage") -> pd.DataFrame:
    """SHAP log-odds contribution of every signal, one row per batch."""
    bundle = load_bundle(scenario)
    X = rows[bundle["features"]]
    sv = _explainer(scenario).shap_values(_transform(bundle["model"], X))
    sv = sv[1] if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 3:  # some versions return (rows, features, classes)
        sv = sv[..., 1]
    return pd.DataFrame(sv, columns=bundle["features"], index=rows.index)


def top_reasons(row: pd.Series | dict, scenario: str = "inspection_triage", k: int = 5) -> list[dict]:
    """The k signals that moved this one batch's risk the most, largest first."""
    frame = pd.DataFrame([dict(row)])
    c = contributions(frame, scenario).iloc[0]
    order = c.abs().sort_values(ascending=False).index[:k]
    return [{
        "feature": f,
        "label": FEATURE_LABELS.get(f, f),
        "value": float(frame.iloc[0][f]),
        "contribution": round(float(c[f]), 4),
        "direction": "raises risk" if c[f] > 0 else "lowers risk",
    } for f in order]
