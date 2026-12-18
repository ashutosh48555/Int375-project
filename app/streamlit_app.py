"""Batch release check: the interactive front end for the defect-risk model.

Run:  streamlit run app/streamlit_app.py

Four tabs, one model:
- Check a batch      score one batch, see the call and the signals behind it
- Check a file       score a CSV of batches and download the decisions
- Set the trade-off  change how costly a missed defect is; the cut-off is
                     re-picked on training-fold scores only, never on test data
- Why trust it       how it was tested, against what, and where it falls short
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets Streamlit Cloud run without installing the package
sys.path.insert(0, str(ROOT / "app"))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import ui  # noqa: E402
from defect_risk.config import (  # noqa: E402
    ARTIFACTS_DIR, COST_MISSED_DEFECT, FEATURE_LABELS, INTEGER_FEATURES, SCHEMA, TARGET,
)
from defect_risk.data import SchemaError, load_dataset, validate  # noqa: E402
from defect_risk.explain import top_reasons  # noqa: E402
from defect_risk.metrics import evaluate  # noqa: E402
from defect_risk.predict import load_bundle, score  # noqa: E402
from defect_risk.tradeoff import for_cost_ratio, load_scores  # noqa: E402

SCENARIO = "inspection_triage"
KEY_SIGNALS = ["MaintenanceHours", "DefectRate", "QualityScore", "ProductionVolume"]

st.set_page_config(page_title="Batch release check", layout="wide")
st.html(ui.CSS)


@st.cache_resource
def resources():
    bundle = load_bundle(SCENARIO)
    report = json.loads((ARTIFACTS_DIR / f"{SCENARIO}_metrics.json").read_text())
    return bundle, report, load_dataset(), load_scores(SCENARIO)


@st.cache_data
def tradeoff(miss_cost: float) -> dict:
    return for_cost_ratio(miss_cost, SCENARIO)


FONT = "Archivo, Helvetica, Arial, sans-serif"


def _chart(c):
    return (c.configure_view(stroke=None)
            .configure_axis(labelFont=FONT, titleFont=FONT, gridColor=ui.RULE,
                            domainColor=ui.GRAPHITE, labelColor=ui.GRAPHITE, titleColor=ui.INK,
                            titleFontWeight=600)
            .configure_legend(labelFont=FONT, titleFont=FONT, labelColor=ui.GRAPHITE, titleColor=ui.INK)
            .configure_text(font=FONT))


bundle, report, data, scores = resources()
features = bundle["features"]
typical = data[features].median().to_dict()
test_scores = scores[scores.split == "test"]

# The cost setting lives on the trade-off tab but drives every tab.
miss_cost = float(st.session_state.get("miss_cost", COST_MISSED_DEFECT))
plan = tradeoff(miss_cost)
threshold = plan["threshold"]

default = tradeoff(COST_MISSED_DEFECT)
st.html(ui.masthead(
    default["test"]["missed_defect_rate"],
    default["test"]["ok_fast_track_rate"],
    1 - default["test"]["cost_per_1000"] / default["inspect_everything_cost_per_1000"],
))
if miss_cost != COST_MISSED_DEFECT:
    st.html(f'<div class="dr dr-note">You changed the cost setting: a missed high-defect batch now counts as '
            f'{miss_cost:g} unnecessary inspections, so the cut-off is {ui.pct(threshold)}. '
            f'The three figures above use the default of {COST_MISSED_DEFECT:g}.</div>')

tab_batch, tab_file, tab_trade, tab_trust = st.tabs(
    ["Check a batch", "Check a file", "Set the trade-off", "Why trust it"]
)


def calibration_line(p: float) -> str:
    """How often test batches with a similar score really were high-defect."""
    for row in report["calibration"]["test_table"]:
        lo, hi = row["band"]
        if lo <= p < hi or (hi == 1.0 and p == 1.0):
            if not row["n"]:
                return (f"No test batch scored between {ui.pct(lo)} and {ui.pct(hi)}, so scores in this "
                        "range have no track record yet.")
            return (f"Track record: of the {row['n']} test batches scored between {ui.pct(lo)} and "
                    f"{ui.pct(hi)}, {ui.pct(row['observed_defect_rate'])} really were high-defect.")
    return ""


# ---------------------------------------------------------------- Check a batch
def _example_rows() -> dict[str, pd.Series]:
    """Three real test batches: clearly fine, clearly bad, and one near the default cut-off."""
    te = test_scores.assign(gap=(test_scores.p - default["threshold"]).abs())
    picks = {
        "Clearly good": te[te.y == 0].sort_values("p").iloc[0].row,
        "Clearly bad": te[te.y == 1].sort_values("p").iloc[-1].row,
        "Near the cut-off": te.sort_values("gap").iloc[0].row,
    }
    return {name: data.loc[int(r), features] for name, r in picks.items()}


def _load_example(values: pd.Series) -> None:
    for f in features:
        st.session_state[f"in_{f}"] = int(values[f]) if f in INTEGER_FEATURES else float(values[f])


for f in features:  # first visit: start from the median batch
    if f"in_{f}" not in st.session_state:
        v = typical[f]
        st.session_state[f"in_{f}"] = int(round(v)) if f in INTEGER_FEATURES else float(v)


def _input(f: str) -> None:
    lo, hi = SCHEMA[f]
    helptext = f"Valid range {lo:g} to {hi:g}. A typical batch has {typical[f]:,.4g}."
    if f in INTEGER_FEATURES:
        st.slider(FEATURE_LABELS[f], int(lo), int(hi), key=f"in_{f}", help=helptext)
    else:
        st.slider(FEATURE_LABELS[f], float(lo), float(hi), key=f"in_{f}", step=(hi - lo) / 200,
                  help=helptext)


with tab_batch:
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.html('<div class="dr"><h2>Describe the batch</h2>'
                '<p class="muted">Load a real batch from the test set, or move the sliders. The four '
                'signals shown first drive most decisions.</p></div>')
        cols = st.columns(3)
        for col, (name, values) in zip(cols, _example_rows().items()):
            col.button(name, on_click=_load_example, args=(values,), width="stretch")
        for f in KEY_SIGNALS:
            _input(f)
        with st.expander("The other 12 signals"):
            for f in [c for c in features if c not in KEY_SIGNALS]:
                _input(f)

    row = {f: st.session_state[f"in_{f}"] for f in features}
    p = float(score([row], scenario=SCENARIO).iloc[0].defect_probability)
    with right:
        st.html(ui.tag(p, threshold))
        st.html(ui.scale(p, threshold, calibration_line(p)))
        st.html('<div class="dr"><h2>What drove this call</h2><p class="muted">Each bar shows how far '
                'that signal moved this batch\'s risk compared with an average batch. Red pushes toward '
                'full QA, green toward release. The shares come from SHAP, which splits the model\'s '
                'score into one part per signal.</p></div>')
        st.html(ui.reasons(top_reasons(row, scenario=SCENARIO, k=6), typical, INTEGER_FEATURES))


# ----------------------------------------------------------------- Check a file
with tab_file:
    st.html('<div class="dr"><h2>Score a file of batches</h2><p class="muted">Upload a CSV with the 16 '
            'signal columns, one batch per row. If it also has a DefectStatus column (1 = high-defect), '
            'you\'ll also see how the decisions compare with what really happened.</p></div>')
    sample = data.loc[test_scores.row.head(25).astype(int)].reset_index(drop=True)
    st.download_button("Download a sample file", sample.to_csv(index=False),
                       "sample_batches.csv", "text/csv")
    upload = st.file_uploader("Batch file", type="csv", label_visibility="collapsed")
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
            checked = validate(raw, require_target=False, columns=features)
        except SchemaError as exc:
            st.error(f"This file can't be scored. {exc}. Fix that and upload it again; the sample file "
                     "shows the expected layout.")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
            st.error("This file isn't a readable CSV. Save it as comma-separated values and upload it again.")
        else:
            out = raw.copy()
            out["defect_probability"] = score(checked, scenario=SCENARIO).defect_probability.values
            out["decision"] = ["Full QA" if q >= threshold else "Fast-track" for q in out.defect_probability]
            n_hold = int((out.decision == "Full QA").sum())
            items = [("batches scored", f"{len(out):,}"), ("sent to full QA", f"{n_hold:,}"),
                     ("fast-tracked", f"{len(out) - n_hold:,}")]
            labels = pd.to_numeric(raw[TARGET], errors="coerce") if TARGET in raw else None
            if labels is not None and labels.notna().all() and set(labels.unique()) <= {0, 1}:
                m = evaluate(labels.astype(int), out.defect_probability, threshold)
                items.append(("high-defect batches missed", str(m["confusion"]["fn"])))
            st.html(ui.facts(items))
            st.dataframe(
                out[["decision", "defect_probability", *features]],
                column_config={
                    "decision": st.column_config.TextColumn("Decision"),
                    "defect_probability": st.column_config.ProgressColumn(
                        "Risk", min_value=0.0, max_value=1.0, format="percent"),
                    **{f: st.column_config.NumberColumn(FEATURE_LABELS[f]) for f in features},
                },
                hide_index=True, width="stretch",
            )
            buf = io.StringIO()
            out.to_csv(buf, index=False)
            st.download_button("Download decisions", buf.getvalue(), "batch_decisions.csv", "text/csv")


# ------------------------------------------------------------ Set the trade-off
with tab_trade:
    st.html('<div class="dr"><h2>How costly is a missed defect?</h2><p class="muted">The model gives a '
            'risk score and the cut-off turns it into a decision. Where the cut-off sits depends on one '
            'business number: how many unnecessary full inspections one shipped high-defect batch is '
            'worth. Change it and the cut-off is picked again from training-fold scores only, then '
            'checked on the 648 held-out batches.</p></div>')
    st.slider("A missed high-defect batch costs as much as this many unnecessary inspections",
              1, 50, int(COST_MISSED_DEFECT), key="miss_cost")
    t, c = plan["test"], plan["test"]["confusion"]
    saving = 1 - t["cost_per_1000"] / plan["inspect_everything_cost_per_1000"]
    st.html(ui.facts([
        ("cut-off on the risk score", ui.pct(threshold)),
        (f"high-defect batches missed ({c['fn']} of {c['fn'] + c['tp']})", ui.pct(t["missed_defect_rate"], 2)),
        (f"good batches fast-tracked ({c['tn']} of {c['tn'] + c['fp']})", ui.pct(t["ok_fast_track_rate"])),
        ("inspection cost compared with checking every batch",
         f"{abs(saving):.0%} {'less' if saving >= 0 else 'more'}"),
    ]))
    if saving < 0:
        st.html('<div class="dr dr-note">At this setting the model costs more than inspecting every batch '
                'on the test set. When a miss is this expensive, inspecting everything is the safer '
                'policy, and the cut-off picked on training folds doesn\'t carry over.</div>')

    curve = pd.DataFrame(plan["cv_curve"])
    ceiling = plan["cv_inspect_everything_cost_per_1000"] * 1.8  # the far right climbs steeply; keep the useful part readable
    line = alt.Chart(curve).mark_line(color=ui.INK, strokeWidth=2, clip=True).encode(
        x=alt.X("threshold:Q", title="Cut-off on the risk score", axis=alt.Axis(format="%")),
        y=alt.Y("cost_per_1000:Q", title="Expected cost per 1,000 batches",
                scale=alt.Scale(domain=[0, ceiling])),
        tooltip=[alt.Tooltip("threshold:Q", format=".0%", title="Cut-off"),
                 alt.Tooltip("cost_per_1000:Q", format=",.1f", title="Cost")],
    )
    cut = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color=ui.TAPE, strokeWidth=4).encode(x="t:Q")
    everything = pd.DataFrame({"c": [plan["cv_inspect_everything_cost_per_1000"]],
                               "label": ["Inspect every batch"]})
    flat = alt.Chart(everything).mark_rule(color=ui.GRAPHITE, strokeDash=[5, 4]).encode(y="c:Q")
    flat_label = alt.Chart(everything).mark_text(
        align="left", dx=4, dy=-8, color=ui.GRAPHITE, fontSize=12).encode(
        x=alt.datum(0.02), y="c:Q", text="label:N")
    st.html('<div class="dr"><h3>Cost at every possible cut-off</h3><p class="muted">Measured on '
            'out-of-fold scores from the training split. The yellow line marks the cheapest point, '
            'which becomes the cut-off. The dashed line is the cost of inspecting every batch.</p></div>')
    st.altair_chart(_chart((flat + flat_label + line + cut).properties(height=280)), width="stretch")
    rows = [["This model", f"{t['cost_per_1000']:,.1f}"],
            ["Inspect every batch", f"{plan['inspect_everything_cost_per_1000']:,.1f}"]]
    if plan["rule_cost_per_1000"] is not None:
        rows.append(["Four simple rules", f"{plan['rule_cost_per_1000']:,.1f}"])
    st.html('<div class="dr"><h3>On the 648 held-out batches</h3></div>'
            + ui.table(["Policy", "Cost per 1,000 batches"], rows, pick=0))


# ----------------------------------------------------------------- Why trust it
with tab_trust:
    tt, ref, sanity = report["test"], report["reference"], report["sanity_checks"]
    ci, rt = tt["ci95"], report["reference"]["threshold_rules_test"]
    n_all = report["n_train"] + report["n_test"]
    st.html(f"""<div class="dr"><h2>How it was tested</h2>
<ol class="dr-steps">
<li>The {n_all:,} batches were split once: {report['n_train']:,} for building the model and
{report['n_test']} locked away for the final test.</li>
<li>Eight approaches, from "flag everything" to gradient boosting, were compared with 5-fold
cross-validation inside the {report['n_train']:,} only.</li>
<li>For each approach the cut-off was set where expected inspection cost is lowest, using scores the
model gave batches it hadn't trained on.</li>
<li>The cheapest approach was retrained on all {report['n_train']:,} batches and scored on the locked
{report['n_test']} once. Every number on this page comes from that single test.</li>
</ol>
<h2>Against the simple alternatives</h2>
<p class="muted">Accuracy alone misleads here: {ui.pct(report['defect_share'])} of batches are
high-defect, so flagging everything is already {ui.pct(ref['majority_class_accuracy'])} accurate.
Misses and cost are what matter.</p></div>""")
    st.html(ui.table(
        ["Policy", "Accuracy", "High-defect missed", "Good fast-tracked", "Cost per 1,000"],
        [["This model", ui.pct(tt["accuracy"], 1), str(tt["confusion"]["fn"]),
          ui.pct(tt["ok_fast_track_rate"]), f"{tt['cost_per_1000']:.1f}"],
         ["Four simple rules", ui.pct(rt["accuracy"], 1), str(rt["confusion"]["fn"]),
          ui.pct(rt["ok_fast_track_rate"]), f"{rt['cost_per_1000']:.1f}"],
         ["Inspect every batch", ui.pct(ref["majority_class_accuracy"], 1), "0", "0%",
          f"{ref['inspect_everything_cost_per_1000']:.1f}"]],
        pick=0))
    n_ok = tt["confusion"]["tn"] + tt["confusion"]["fp"]
    st.html(f"""<div class="dr"><p class="muted">The four rules were learned from the training data:
{', '.join(ref['threshold_rules'])}. A batch that breaks any one of them goes to full QA.</p>
<h2>How much the numbers could move</h2>
<p>{report['n_test']} test batches is not many, and only {n_ok} of them are good batches, so each figure
has a range. Resampling the test set 1,000 times gives these 95% ranges.</p></div>""")
    st.html(ui.table(["Figure", "Measured", "95% range"], [
        ["Cost per 1,000 batches", f"{tt['cost_per_1000']:.1f}",
         f"{ci['cost_per_1000'][0]:.0f} to {ci['cost_per_1000'][1]:.0f}"],
        ["High-defect batches missed", ui.pct(tt["missed_defect_rate"], 2),
         f"{ui.pct(ci['missed_defect_rate'][0], 1)} to {ui.pct(ci['missed_defect_rate'][1], 1)}"],
        ["Good batches fast-tracked", ui.pct(tt["ok_fast_track_rate"]),
         f"{ui.pct(ci['ok_fast_track_rate'][0])} to {ui.pct(ci['ok_fast_track_rate'][1])}"],
    ]))
    st.html(f"""<div class="dr"><p class="muted">The top of the cost range
({ci['cost_per_1000'][1]:.0f}) is above inspecting everything ({ref['inspect_everything_cost_per_1000']:.0f}),
so a saving is likely but its size is uncertain on a test set this small.</p>
<h2>Does a 70% score mean 70%?</h2>
<p>A score is only useful if it means what it says. The chart compares the average score in each band
with how often those test batches really were high-defect. Points on the dashed diagonal are honest
scores. The average gap is {ui.pct(report['calibration']['test_ece'], 1)}.</p></div>""")
    cal = pd.DataFrame([{**r, "band_label": f"{ui.pct(r['band'][0])} to {ui.pct(r['band'][1])}"}
                        for r in report["calibration"]["test_table"] if r["n"]])
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        color=ui.GRAPHITE, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
    pts = alt.Chart(cal).mark_circle(color=ui.INK, opacity=.85).encode(
        x=alt.X("mean_predicted:Q", title="Average score in the band", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("observed_defect_rate:Q", title="Share really high-defect", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        size=alt.Size("n:Q", title="Test batches", scale=alt.Scale(range=[40, 900])),
        tooltip=[alt.Tooltip("band_label:N", title="Score band"), alt.Tooltip("n:Q", title="Batches"),
                 alt.Tooltip("observed_defect_rate:Q", format=".0%", title="Really high-defect")],
    )
    st.altair_chart(_chart((diag + pts).properties(height=320)), width="stretch")
    st.html('<div class="dr"><h2>Is it learning something real?</h2>'
            '<p>Three checks rule out the usual ways a score gets inflated.</p></div>')
    st.html(ui.table(["Check", "Result", "What it shows"], [
        ["Same model, labels shuffled at random", f"ROC-AUC {sanity['shuffled_label_cv_roc_auc']:.2f}",
         f"Chance level is 0.50. With the real labels it reaches {sanity['real_label_cv_roc_auc']:.2f}, "
         "so the signal is in the data, not in the pipeline."],
        ["Batches in both training and test", str(sanity["rows_in_both_train_and_test"]),
         "No overlap, so the test really is unseen."],
        ["Duplicate rows in the dataset", str(sanity["duplicate_rows"]), "Nothing is counted twice."],
    ]))
    st.html("""<div class="dr"><h2>What it can't tell you</h2>
<ul class="dr-steps">
<li>The data is synthetic (a public Kaggle dataset). Its labels follow four simple thresholds almost
exactly, so about 96% accuracy is the ceiling for any model. Real plant data will be messier.</li>
<li>The three high-defect test batches the model missed look normal on every signal, and the four rules
miss them too. Catching them would mean inspecting everything.</li>
<li>Defect rate and quality score are only known after sample inspection. Without them, predicting
before a run starts, no model beat inspecting everything, which is why this app scores finished
batches.</li>
<li>The cost of a miss is an assumption. The trade-off tab shows how the decision changes if it's wrong.</li>
</ul>
<p class="muted">The full write-up, with every term defined, is in docs/EXPLAINER.md in the repository.</p></div>""")
