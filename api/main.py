"""REST API for batch defect-risk scoring.

Run:  uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from defect_risk import __version__
from defect_risk.config import ARTIFACTS_DIR, SCHEMA
from defect_risk.data import SchemaError
from defect_risk.explain import top_reasons
from defect_risk.predict import load_bundle, score

SCENARIO = "inspection_triage"

app = FastAPI(
    title="Defect Risk API",
    version=__version__,
    description="Scores manufacturing batches and recommends full QA or fast-track release.",
)


def _field(col: str):
    lo, hi = SCHEMA[col]
    return Field(..., ge=lo, le=hi)


class Batch(BaseModel):
    ProductionVolume: int = _field("ProductionVolume")
    ProductionCost: float = _field("ProductionCost")
    SupplierQuality: float = _field("SupplierQuality")
    DeliveryDelay: int = _field("DeliveryDelay")
    DefectRate: float = _field("DefectRate")
    QualityScore: float = _field("QualityScore")
    MaintenanceHours: int = _field("MaintenanceHours")
    DowntimePercentage: float = _field("DowntimePercentage")
    InventoryTurnover: float = _field("InventoryTurnover")
    StockoutRate: float = _field("StockoutRate")
    WorkerProductivity: float = _field("WorkerProductivity")
    SafetyIncidents: int = _field("SafetyIncidents")
    EnergyConsumption: float = _field("EnergyConsumption")
    EnergyEfficiency: float = _field("EnergyEfficiency")
    AdditiveProcessTime: float = _field("AdditiveProcessTime")
    AdditiveMaterialCost: float = _field("AdditiveMaterialCost")


class Reason(BaseModel):
    feature: str
    label: str
    value: float
    contribution: float  # SHAP log-odds; > 0 pushes toward full QA
    direction: str


class Prediction(BaseModel):
    defect_probability: float
    decision: str
    threshold: float
    reasons: list[Reason]  # the 3 signals that moved this batch's risk most


@app.get("/health")
def health() -> dict:
    load_bundle(SCENARIO)
    return {"status": "ok", "version": __version__}


@app.get("/model-info")
def model_info() -> dict:
    report = json.loads((ARTIFACTS_DIR / f"{SCENARIO}_metrics.json").read_text())
    return {k: report[k] for k in ("scenario", "selected_model", "cost_model", "test", "trained_at")}


@app.post("/predict", response_model=list[Prediction])
def predict(batches: list[Batch]) -> list[dict]:
    if not batches:
        raise HTTPException(status_code=422, detail="Send at least one batch.")
    try:
        rows = [b.model_dump() for b in batches]
        out = score(rows, scenario=SCENARIO).to_dict(orient="records")
    except SchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    for rec, row in zip(out, rows):
        rec["reasons"] = top_reasons(row, scenario=SCENARIO, k=3)
    return out
