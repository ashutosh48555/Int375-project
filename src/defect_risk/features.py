"""Domain feature engineering as a scikit-learn transformer.

These are the ratios from the original exploration notebook, rewritten so they
are fitted inside the pipeline (no leakage) and never divide by zero. The
training script keeps them only if cross-validation shows they help.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

EPS = 1e-9


def _div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / (b.where(b.abs() > EPS, np.nan)).fillna(EPS)


class DomainFeatures(TransformerMixin, BaseEstimator):
    """Adds manufacturing KPIs; columns that are absent are skipped."""

    RECIPES = {
        "CostPerUnit": ("ProductionCost", "ProductionVolume", "div"),
        "MaintenancePerUnit": ("MaintenanceHours", "ProductionVolume", "div"),
        "QualityDefectRatio": ("QualityScore", "DefectRate", "div"),
        "ProductivityDefectRatio": ("WorkerProductivity", "DefectRate", "div"),
        "DefectRatePerEnergyUnit": ("DefectRate", "EnergyConsumption", "div"),
        "AdditiveEfficiency": ("AdditiveProcessTime", "AdditiveMaterialCost", "div"),
        "IncidentsPerWorker": ("SafetyIncidents", "WorkerProductivity", "div"),
        "DowntimeImpact": ("DowntimePercentage", "ProductionVolume", "mul"),
    }

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.array(list(X.columns))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        for name, (a, b, op) in self.RECIPES.items():
            if a in X and b in X:
                X[name] = _div(X[a], X[b]) if op == "div" else X[a] * X[b]
        if {"SupplierQuality", "DeliveryDelay"} <= set(X):
            X["SupplierEfficiency"] = X["SupplierQuality"] / (1 + X["DeliveryDelay"])
        if {"InventoryTurnover", "StockoutRate"} <= set(X):
            X["EffectiveInventoryTurnover"] = X["InventoryTurnover"] * (1 - X["StockoutRate"])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.transform(pd.DataFrame(
            np.ones((1, len(self.feature_names_in_))), columns=self.feature_names_in_
        )).columns))
