"""Interactive what-if demo: score one batch and see why.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets Streamlit Cloud run without installing the package

import pandas as pd  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402

from defect_risk.config import ARTIFACTS_DIR, FIGURES_DIR, SCHEMA  # noqa: E402
from defect_risk.data import load_dataset  # noqa: E402
from defect_risk.predict import load_bundle, score  # noqa: E402

SCENARIO = "inspection_triage"
st.set_page_config(page_title="Defect Risk", layout="wide")


@st.cache_resource
def resources():
    bundle = load_bundle(SCENARIO)
    report = json.loads((ARTIFACTS_DIR / f"{SCENARIO}_metrics.json").read_text())
    medians = load_dataset().median(numeric_only=True)
    return bundle, report, medians, shap.TreeExplainer(bundle["model"])


bundle, report, medians, explainer = resources()
t = report["test"]

st.title("Manufacturing batch defect risk")
st.caption(
    "Decides whether a batch needs full QA or can be fast-tracked. "
    f"Model: {report['selected_model']} · threshold {bundle['threshold']} "
    f"(a missed high-defect batch is weighted {report['cost_model']['missed_defect']:.0f}x "
    "an unnecessary inspection)."
)
c1, c2, c3 = st.columns(3)
c1.metric("Missed high-defect batches (hold-out)", f"{t['missed_defect_rate']:.1%}")
c2.metric("Acceptable batches fast-tracked", f"{t['ok_fast_track_rate']:.0%}")
c3.metric("QA cost vs inspecting everything",
          f"{t['cost_per_1000'] / report['reference']['inspect_everything_cost_per_1000'] - 1:+.0%}")

st.subheader("Try a batch")
key = ["MaintenanceHours", "DefectRate", "QualityScore", "ProductionVolume"]
inputs = {}
cols = st.columns(4)
for i, col in enumerate(key):
    lo, hi = SCHEMA[col]
    is_int = col in ("MaintenanceHours", "ProductionVolume")
    step = 1 if is_int else (hi - lo) / 100
    val = int(medians[col]) if is_int else float(medians[col])
    inputs[col] = cols[i].slider(col, int(lo) if is_int else float(lo),
                                 int(hi) if is_int else float(hi), val, step)
with st.expander("Other 12 signals (default: dataset median)"):
    cols = st.columns(4)
    for i, col in enumerate(c for c in bundle["features"] if c not in key):
        lo, hi = SCHEMA[col]
        inputs[col] = cols[i % 4].number_input(col, float(lo), float(hi), float(medians[col]))

row = pd.DataFrame([inputs])[bundle["features"]]
res = score(row, scenario=SCENARIO).iloc[0]
verdict = "Send to full QA" if res.decision == "full_qa" else "Fast-track release"
st.markdown(f"### {verdict}  \nP(high-defect) = **{res.defect_probability:.1%}** "
            f"(threshold {res.threshold:.0%})")

sv = explainer.shap_values(row)
sv = sv[1] if isinstance(sv, list) else sv
contrib = pd.Series(sv.reshape(-1, len(bundle["features"]))[0], index=bundle["features"])
top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:6]
st.bar_chart(top.rename("push toward high-defect (log-odds)"))

st.subheader("How the model was evaluated")
st.image(str(FIGURES_DIR / f"{SCENARIO}_cost_curve.png"))
