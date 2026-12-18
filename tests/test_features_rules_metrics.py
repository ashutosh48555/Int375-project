import numpy as np
import pandas as pd

from defect_risk.config import RAW_FEATURES
from defect_risk.features import DomainFeatures
from defect_risk.metrics import best_threshold, evaluate, expected_cost
from defect_risk.rules import ThresholdRuleClassifier


def test_domain_features_are_finite_even_with_zeros(raw_df):
    X = raw_df[RAW_FEATURES].head(50).copy()
    X.loc[0, "ProductionVolume"] = 0
    out = DomainFeatures().fit(X).transform(X)
    assert out.shape[1] > X.shape[1]
    assert np.isfinite(out.to_numpy(dtype=float)).all()


def test_rule_baseline_recovers_known_drivers(raw_df):
    X, y = raw_df[RAW_FEATURES], raw_df["DefectStatus"]
    rule = ThresholdRuleClassifier().fit(X, y)
    drivers = {r.split()[0] for r in rule.describe()}
    assert {"MaintenanceHours", "DefectRate", "QualityScore"} <= drivers
    assert (rule.predict(X) == y).mean() > 0.9


def test_expected_cost_weights_misses_10x():
    y = np.array([1, 0])
    assert expected_cost(y, np.array([False, False])) == 10 / 2 * 1000  # one miss
    assert expected_cost(y, np.array([True, True])) == 1 / 2 * 1000     # one false alarm


def test_best_threshold_and_evaluate_are_consistent():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.15, 400), 0, 1)
    t = best_threshold(y, p)
    m = evaluate(y, p, t)
    assert 0 < t < 1
    assert m["cost_per_1000"] <= evaluate(y, p, 0.5)["cost_per_1000"]
    c = m["confusion"]
    assert c["tn"] + c["fp"] + c["fn"] + c["tp"] == len(y)
