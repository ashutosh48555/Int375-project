import json

from defect_risk import train
from defect_risk.predict import load_bundle, score


def test_training_smoke(tmp_path):
    report = train.run("inspection_triage", out_dir=tmp_path,
                       only=["majority_class", "threshold_rules", "hist_gradient_boosting"],
                       verbose=False)
    assert report["selected_model"] == "hist_gradient_boosting"
    assert report["test"]["cost_per_1000"] < report["reference"]["inspect_everything_cost_per_1000"]
    assert (tmp_path / "inspection_triage.joblib").exists()
    json.loads((tmp_path / "inspection_triage_metrics.json").read_text())


def test_committed_model_scores_batches(raw_df, batch):
    out = score([batch, batch])
    assert list(out.columns) == ["defect_probability", "decision", "threshold"]
    assert out["defect_probability"].between(0, 1).all()
    assert set(out["decision"]) <= {"full_qa", "fast_track"}
    assert out["threshold"].iloc[0] == load_bundle()["threshold"]


def test_committed_metrics_match_committed_model(raw_df):
    """Guards against the README/metrics drifting away from the shipped model."""
    from sklearn.model_selection import train_test_split

    from defect_risk.config import RANDOM_STATE, TEST_SIZE
    from defect_risk.config import ARTIFACTS_DIR
    from defect_risk.metrics import evaluate

    bundle = load_bundle()
    report = json.loads((ARTIFACTS_DIR / "inspection_triage_metrics.json").read_text())
    X, y = raw_df[bundle["features"]], raw_df["DefectStatus"]
    _, X_te, _, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                        random_state=RANDOM_STATE)
    m = evaluate(y_te, bundle["model"].predict_proba(X_te)[:, 1], bundle["threshold"])
    assert m["confusion"] == report["test"]["confusion"]
