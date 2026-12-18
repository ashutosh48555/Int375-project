"""Generate evaluation figures and SHAP explanations for a trained scenario.

Usage:  python -m defect_risk.report --scenario inspection_triage
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from .config import (  # noqa: E402
    ARTIFACTS_DIR, FIGURES_DIR, RANDOM_STATE, SCENARIOS, TARGET, TEST_SIZE,
)
from .data import load_dataset  # noqa: E402
from .metrics import expected_cost  # noqa: E402
from .predict import load_bundle  # noqa: E402

INK, ACCENT, MUTED = "#1f2933", "#c2410c", "#9aa5b1"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})


def holdout(scenario: str):
    s = SCENARIOS[scenario]
    df = load_dataset()
    X, y = df[s.features], df[TARGET].astype(int)
    _, X_te, _, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return X_te, y_te.to_numpy()


def cost_curve(y, p, thr, out):
    grid = np.arange(0.01, 1.0, 0.01)
    costs = [expected_cost(y, p >= t) for t in grid]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    base = expected_cost(y, np.ones_like(y, bool))
    ax.plot(grid, costs, color=INK, lw=1.8, label="Model")
    ax.axhline(base, color=MUTED, ls="--", lw=1.2, label="Inspect every batch")
    ax.set_ylim(0, base * 2.5)
    ax.axvline(thr, color=ACCENT, lw=1.2, label=f"Chosen threshold ({thr:.2f}, from CV)")
    ax.set(xlabel="Threshold on P(high-defect)", ylabel="Expected cost per 1,000 batches",
           title="Hold-out cost vs. decision threshold (miss = 10, false alarm = 1)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def pr_curve_ok(y, p, out):
    prec, rec, _ = precision_recall_curve(1 - y, 1 - p)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(rec, prec, color=INK, lw=1.8)
    ax.axhline((1 - y).mean(), color=MUTED, ls="--", lw=1.2, label="Random")
    ax.set(xlabel="Recall: acceptable batches fast-tracked",
           ylabel="Precision of fast-track", title="Precision-recall (acceptable batches)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def calibration(y, p, out):
    frac, mean = calibration_curve(y, p, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    ax.plot(mean, frac, marker="o", color=INK, lw=1.6)
    ax.set(xlabel="Predicted P(high-defect)", ylabel="Observed share high-defect",
           title="Calibration (hold-out)")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def shap_summary(bundle, X, out_png, out_json):
    model = bundle["model"]
    if hasattr(model, "steps"):  # explain the final estimator on transformed inputs
        X = model[:-1].transform(X)
        model = model[-1]
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    values = values[1] if isinstance(values, list) else values
    if values.ndim == 3:
        values = values[:, :, 1]
    plt.figure()
    shap.summary_plot(values, X, show=False, max_display=10, plot_size=(7, 4.5))
    plt.title("What drives defect risk (SHAP, hold-out batches)", fontsize=10)
    plt.tight_layout(); plt.savefig(out_png, dpi=160); plt.close("all")
    imp = pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)
    out_json.write_text(json.dumps(imp.round(4).to_dict(), indent=2))
    return imp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="inspection_triage")
    sc = ap.parse_args().scenario
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(sc)
    X, y = holdout(sc)
    p = bundle["model"].predict_proba(X)[:, 1]
    cost_curve(y, p, bundle["threshold"], FIGURES_DIR / f"{sc}_cost_curve.png")
    pr_curve_ok(y, p, FIGURES_DIR / f"{sc}_pr_curve.png")
    calibration(y, p, FIGURES_DIR / f"{sc}_calibration.png")
    try:
        imp = shap_summary(bundle, X, FIGURES_DIR / f"{sc}_shap.png",
                           ARTIFACTS_DIR / f"{sc}_shap_importance.json")
        print("Top drivers:", ", ".join(imp.index[:5]))
    except Exception as exc:  # SHAP has no tree explainer for pipelines/rules
        print(f"SHAP skipped for {bundle['model_name']}: {exc}")
    print(f"Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
