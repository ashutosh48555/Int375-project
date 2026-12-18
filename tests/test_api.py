from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict(batch):
    r = client.post("/predict", json=[batch])
    assert r.status_code == 200
    body = r.json()[0]
    assert 0 <= body["defect_probability"] <= 1
    assert body["decision"] in {"full_qa", "fast_track"}


def test_predict_rejects_out_of_range(batch):
    r = client.post("/predict", json=[{**batch, "QualityScore": 250}])
    assert r.status_code == 422


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200 and "selected_model" in r.json()


def test_predict_returns_reasons(batch):
    body = client.post("/predict", json=[batch]).json()[0]
    assert len(body["reasons"]) == 3
    assert {"feature", "label", "value", "contribution", "direction"} <= set(body["reasons"][0])
