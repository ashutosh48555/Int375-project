"""Checks for the pieces the app leans on: saved scores, the cost slider,
SHAP reasons and the calibration numbers."""

import json

import numpy as np
import pandas as pd
import pytest

from defect_risk.config import ARTIFACTS_DIR, RAW_FEATURES
from defect_risk.explain import contributions, top_reasons
from defect_risk.metrics import (
    calibration_table,
    cost_curve,
    evaluate,
    expected_calibration_error,
)
from defect_risk.predict import load_bundle
from defect_risk.tradeoff import for_cost_ratio, load_scores

REPORT = json.loads((ARTIFACTS_DIR / "inspection_triage_metrics.json").read_text())


def test_saved_scores_match_report():
    s = load_scores("inspection_triage")
    assert set(s.split) == {"cv", "test"}
    assert (s.split == "test").sum() == REPORT["n_test"]
    assert (s.split == "cv").sum() == REPORT["n_train"]
    te = s[s.split == "test"]
    m = evaluate(te.y, te.p, REPORT["test"]["threshold"])
    assert m["confusion"] == REPORT["test"]["confusion"]


def test_saved_test_scores_come_from_committed_model(raw_df):
    s = load_scores("inspection_triage")
    te = s[s.split == "test"].head(50)
    bundle = load_bundle()
    p = bundle["model"].predict_proba(raw_df.loc[te.row, bundle["features"]])[:, 1]
    assert np.allclose(p, te.p, atol=1e-5)


def test_default_cost_ratio_reproduces_shipped_threshold():
    r = for_cost_ratio(10)
    assert r["threshold"] == REPORT["test"]["threshold"]
    assert r["test"]["confusion"] == REPORT["test"]["confusion"]
    assert r["test"]["cost_per_1000"] == REPORT["test"]["cost_per_1000"]
    assert r["inspect_everything_cost_per_1000"] == REPORT["reference"]["inspect_everything_cost_per_1000"]
    assert r["rule_cost_per_1000"] == REPORT["reference"]["threshold_rules_test"]["cost_per_1000"]


def test_higher_miss_cost_never_raises_threshold():
    thresholds = [for_cost_ratio(c)["threshold"] for c in (1, 5, 10, 20, 50)]
    assert thresholds == sorted(thresholds, reverse=True)


def test_cost_curve_minimum_is_chosen_threshold():
    s = load_scores("inspection_triage")
    cv = s[s.split == "cv"]
    curve = cost_curve(cv.y, cv.p)
    best = min(curve, key=lambda d: d["cost_per_1000"])
    assert best["threshold"] == pytest.approx(REPORT["cv"][REPORT["selected_model"]]["threshold"])


def test_calibration_table_counts_and_rates():
    y = np.array([0, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.05, 0.95, 0.95, 0.95, 0.05])
    rows = {tuple(r["band"]): r for r in calibration_table(y, p)}
    assert rows[(0.0, 0.1)]["n"] == 3
    assert rows[(0.0, 0.1)]["observed_defect_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert rows[(0.9, 1.0)]["observed_defect_rate"] == 1.0
    assert rows[(0.3, 0.5)]["n"] == 0


def test_ece_is_zero_when_perfect_and_large_when_wrong():
    y = np.array([0] * 50 + [1] * 50)
    assert expected_calibration_error(y, y.astype(float)) == pytest.approx(0.0)
    assert expected_calibration_error(y, 1 - y.astype(float)) > 0.9


def test_sanity_checks_recorded():
    sc = REPORT["sanity_checks"]
    assert sc["rows_in_both_train_and_test"] == 0
    assert sc["shuffled_label_cv_roc_auc"] < 0.6 < sc["real_label_cv_roc_auc"]


def test_shap_contributions_add_up_to_model_score(raw_df):
    bundle = load_bundle()
    rows = raw_df[RAW_FEATURES].head(5)
    c = contributions(rows)
    assert list(c.columns) == bundle["features"]
    # TreeExplainer on log-odds: base value + contributions = model log-odds.
    from defect_risk.explain import _explainer
    base = np.ravel(_explainer("inspection_triage").expected_value)[-1]
    p = bundle["model"].predict_proba(rows[bundle["features"]])[:, 1]
    assert np.allclose(1 / (1 + np.exp(-(base + c.sum(axis=1)))), p, atol=1e-3)


def test_top_reasons_shape(batch):
    reasons = top_reasons(batch, k=4)
    assert len(reasons) == 4
    assert all(r["direction"] in {"raises risk", "lowers risk"} for r in reasons)
    sizes = [abs(r["contribution"]) for r in reasons]
    assert sizes == sorted(sizes, reverse=True)
