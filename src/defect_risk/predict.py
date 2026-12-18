"""Load a trained bundle and score batches."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .config import ARTIFACTS_DIR
from .data import validate


@lru_cache(maxsize=4)
def load_bundle(scenario: str = "inspection_triage", artifacts_dir: str | Path = ARTIFACTS_DIR) -> dict:
    path = Path(artifacts_dir) / f"{scenario}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m defect_risk.train` first.")
    return joblib.load(path)


def score(records: pd.DataFrame | list[dict], scenario: str = "inspection_triage") -> pd.DataFrame:
    """Return P(defect), the decision and the threshold for each batch."""
    df = pd.DataFrame(records)
    bundle = load_bundle(scenario)
    checked = validate(df, require_target=False, columns=bundle["features"])
    proba = bundle["model"].predict_proba(checked[bundle["features"]])[:, 1]
    thr = bundle["threshold"]
    return pd.DataFrame({
        "defect_probability": proba.round(4),
        "decision": ["full_qa" if p >= thr else "fast_track" for p in proba],
        "threshold": thr,
    }, index=df.index)
