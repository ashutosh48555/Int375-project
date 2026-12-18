"""Train, compare and select a defect-risk model for one scenario.

Protocol (no information from the test set reaches model choice):
1. Stratified 80/20 split; the 20% hold-out is touched exactly once.
2. 5-fold stratified CV on the 80%: out-of-fold P(defect) for every candidate.
3. For each candidate, pick the cost-minimising threshold on its OOF scores.
4. Select the candidate with the lowest OOF expected cost (ties -> PR-AUC).
5. Refit it on the full 80%, evaluate once on the hold-out, save the bundle.

Usage:  python -m defect_risk.train --scenario inspection_triage
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .config import (
    ARTIFACTS_DIR, COST_FALSE_ALARM, COST_MISSED_DEFECT, CV_FOLDS, DATA_PATH,
    RANDOM_STATE, SCENARIOS, TARGET, TEST_SIZE,
)
from .data import load_dataset
from .metrics import (
    best_threshold, bootstrap_ci, calibration_table, evaluate,
    expected_calibration_error, inspect_everything_cost,
)
from .models import candidates


def oof_proba(model, X, y, cv) -> np.ndarray:
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]


def run(scenario_name: str, data_path=DATA_PATH, out_dir=ARTIFACTS_DIR,
        only: list[str] | None = None, verbose: bool = True) -> dict:
    scenario = SCENARIOS[scenario_name]
    df = load_dataset(data_path)
    X, y = df[scenario.features], df[TARGET].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    cv_results, oof = {}, {}
    models = {k: v for k, v in candidates().items() if not only or k in only}
    for name, model in models.items():
        p = oof_proba(model, X_tr, y_tr, cv)
        oof[name] = p
        thr = 0.5 if len(np.unique(p)) <= 2 else best_threshold(y_tr, p)
        cv_results[name] = evaluate(y_tr, p, thr)
        if verbose:
            r = cv_results[name]
            print(f"  {name:24s} PR-AUC(ok)={r['pr_auc_ok']}  acc={r['accuracy']:.3f}  "
                  f"missed={r['missed_defect_rate']:.2%}  fast-track={r['ok_fast_track_rate']:.1%}  "
                  f"cost/1k={r['cost_per_1000']}")

    ranked = sorted(
        cv_results,
        key=lambda k: (cv_results[k]["cost_per_1000"], -(cv_results[k]["pr_auc_ok"] or 0)),
    )
    best_name = ranked[0]
    threshold = cv_results[best_name]["threshold"]

    final = clone(models[best_name]).fit(X_tr, y_tr)
    test_proba = final.predict_proba(X_te)[:, 1]
    test_metrics = evaluate(y_te, test_proba, threshold)
    test_metrics["ci95"] = bootstrap_ci(y_te, test_proba, threshold)

    # Hold-out reference points, so the headline number has context.
    rule = clone(models["threshold_rules"]) if "threshold_rules" in models else None
    reference = {"inspect_everything_cost_per_1000": round(inspect_everything_cost(y_te), 1),
                 "majority_class_accuracy": round(float((y_te == 1).mean()), 4)}
    rule_flag = None
    if rule is not None:
        rule.fit(X_tr, y_tr)
        rule_flag = rule.predict(X_te)
        reference["threshold_rules"] = rule.describe()
        reference["threshold_rules_test"] = evaluate(y_te, rule_flag, 0.5)

    # Checks that the score is real rather than an artefact of leakage.
    shuffled = np.random.default_rng(RANDOM_STATE).permutation(y_tr.to_numpy())
    p_shuffled = oof_proba(clone(models[best_name]), X_tr, shuffled, cv)
    sanity = {
        "duplicate_rows": int(df.duplicated().sum()),
        "rows_in_both_train_and_test": int(
            X_tr.merge(X_te, how="inner", on=list(X.columns)).shape[0]
        ),
        # Same model, same CV, labels randomly shuffled: should be ~0.5.
        "shuffled_label_cv_roc_auc": round(float(roc_auc_score(shuffled, p_shuffled)), 4),
        "real_label_cv_roc_auc": cv_results[best_name]["roc_auc"],
    }
    calibration = {
        "test_table": calibration_table(y_te, test_proba),
        "test_ece": expected_calibration_error(y_te, test_proba),
    }

    report = {
        "scenario": scenario.name,
        "description": scenario.description,
        "features": scenario.features,
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "defect_share": round(float(y.mean()), 4),
        "cost_model": {"missed_defect": COST_MISSED_DEFECT, "false_alarm": COST_FALSE_ALARM},
        "selected_model": best_name,
        "cv": cv_results,
        "test": test_metrics,
        "reference": reference,
        "calibration": calibration,
        "sanity_checks": sanity,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": final, "threshold": threshold, "features": scenario.features,
         "scenario": scenario.name, "model_name": best_name},
        out_dir / f"{scenario.name}.joblib",
    )
    (out_dir / f"{scenario.name}_metrics.json").write_text(json.dumps(report, indent=2))
    # Scores behind every number in the report, so the app can re-pick the
    # threshold for another cost ratio without retraining or touching the test set.
    pd.concat([
        pd.DataFrame({"split": "cv", "row": X_tr.index, "y": y_tr.to_numpy(), "p": oof[best_name].round(6),
                      "rule_flag": pd.NA}),
        pd.DataFrame({"split": "test", "row": X_te.index, "y": y_te.to_numpy(), "p": test_proba.round(6),
                      "rule_flag": rule_flag if rule_flag is not None else pd.NA}),
    ]).to_csv(out_dir / f"{scenario.name}_scores.csv", index=False)
    if verbose:
        t = test_metrics
        print(f"-> selected {best_name} @ threshold {threshold}: hold-out "
              f"missed={t['missed_defect_rate']:.2%}, fast-track={t['ok_fast_track_rate']:.1%}, "
              f"cost/1k={t['cost_per_1000']} vs inspect-everything "
              f"{reference['inspect_everything_cost_per_1000']}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    args = ap.parse_args()
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for name in names:
        print(f"\n=== {name} ===")
        run(name)


if __name__ == "__main__":
    main()
