"""Central configuration: schema, scenarios, business costs and paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "manufacturing_defect_dataset.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "reports" / "figures"

TARGET = "DefectStatus"  # 1 = high-defect batch, 0 = acceptable batch
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Expected range of every raw input column (from the dataset documentation).
# Used to validate both training data and API requests.
SCHEMA: dict[str, tuple[float, float]] = {
    "ProductionVolume": (100, 1000),
    "ProductionCost": (5000, 20000),
    "SupplierQuality": (80, 100),
    "DeliveryDelay": (0, 5),
    "DefectRate": (0.5, 5.0),
    "QualityScore": (60, 100),
    "MaintenanceHours": (0, 24),
    "DowntimePercentage": (0, 5),
    "InventoryTurnover": (2, 10),
    "StockoutRate": (0, 0.1),
    "WorkerProductivity": (80, 100),
    "SafetyIncidents": (0, 10),
    "EnergyConsumption": (1000, 5000),
    "EnergyEfficiency": (0.1, 0.5),
    "AdditiveProcessTime": (1, 10),
    "AdditiveMaterialCost": (100, 500),
}
RAW_FEATURES: list[str] = list(SCHEMA)

# Columns that are only known after a batch has been (sample-)inspected.
INSPECTION_OUTCOMES = ["DefectRate", "QualityScore"]


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    features: list[str]


SCENARIOS: dict[str, Scenario] = {
    "inspection_triage": Scenario(
        name="inspection_triage",
        description=(
            "End-of-line triage: after sample inspection, decide which batches "
            "need full QA and which can be fast-tracked. Uses all 16 signals."
        ),
        features=RAW_FEATURES,
    ),
    "pre_production": Scenario(
        name="pre_production",
        description=(
            "Before a run starts: predict defect risk from plan, supply-chain and "
            "maintenance signals only (no inspection outcomes)."
        ),
        features=[c for c in RAW_FEATURES if c not in INSPECTION_OUTCOMES],
    ),
}

# Business cost model (relative units). A high-defect batch that ships without
# full QA is assumed to cost 10x an unnecessary full inspection.
COST_MISSED_DEFECT = 10.0
COST_FALSE_ALARM = 1.0

# Plain-English names for every signal, used by the app, the API explanations
# and the docs. The dataset ships without units we could verify, so the app
# shows each signal's valid range instead of a unit.
FEATURE_LABELS: dict[str, str] = {
    "ProductionVolume": "Production volume",
    "ProductionCost": "Production cost",
    "SupplierQuality": "Supplier quality",
    "DeliveryDelay": "Delivery delay",
    "DefectRate": "Defect rate in sample",
    "QualityScore": "Quality score",
    "MaintenanceHours": "Maintenance hours",
    "DowntimePercentage": "Downtime %",
    "InventoryTurnover": "Inventory turnover",
    "StockoutRate": "Stockout rate",
    "WorkerProductivity": "Worker productivity",
    "SafetyIncidents": "Safety incidents",
    "EnergyConsumption": "Energy consumption",
    "EnergyEfficiency": "Energy efficiency",
    "AdditiveProcessTime": "Additive process time",
    "AdditiveMaterialCost": "Additive material cost",
}
# Signals stored as whole numbers in the dataset.
INTEGER_FEATURES = {"ProductionVolume", "DeliveryDelay", "MaintenanceHours", "SafetyIncidents"}
