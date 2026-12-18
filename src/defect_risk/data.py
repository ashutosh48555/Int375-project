"""Loading and validating the batch dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DATA_PATH, RAW_FEATURES, SCHEMA, TARGET


class SchemaError(ValueError):
    """Raised when input data does not match the expected schema."""


def validate(df: pd.DataFrame, require_target: bool = True,
             columns: list[str] | None = None) -> pd.DataFrame:
    """Check columns, types, missing values and value ranges.

    Returns the frame restricted to ``columns`` (default: all raw features),
    in canonical order.
    """
    expected = list(columns or RAW_FEATURES) + ([TARGET] if require_target else [])
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing columns: {missing}")

    out = df[expected].copy()
    for col in expected:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    nulls = out.columns[out.isna().any()].tolist()
    if nulls:
        raise SchemaError(f"Null or non-numeric values in: {nulls}")

    for col, (lo, hi) in SCHEMA.items():
        if col not in out:
            continue
        bad = ~out[col].between(lo, hi)
        if bad.any():
            raise SchemaError(
                f"{col}: {int(bad.sum())} value(s) outside expected range [{lo}, {hi}]"
            )

    if require_target and not set(out[TARGET].unique()) <= {0, 1}:
        raise SchemaError(f"{TARGET} must be 0/1")
    return out


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    return validate(pd.read_csv(path))
