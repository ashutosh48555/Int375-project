"""A transparent rule-based baseline.

The model flags a batch as high-defect when ANY monitored signal crosses its
threshold, e.g. ``MaintenanceHours > 10.5 or DefectRate > 3.0 ...``.
Thresholds and directions are learned from the training data only, by greedy
search that maximises balanced accuracy (plain accuracy would just flag
everything, because 84% of batches are high-defect). It is the "what a process engineer
would write by hand" benchmark every ML model has to beat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.validation import check_is_fitted


class ThresholdRuleClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, max_rules: int = 4, n_candidates: int = 50):
        self.max_rules = max_rules
        self.n_candidates = n_candidates

    @staticmethod
    def _apply(X: np.ndarray, rules) -> np.ndarray:
        flag = np.zeros(len(X), dtype=bool)
        for j, op, thr in rules:
            flag |= X[:, j] > thr if op == ">" else X[:, j] < thr
        return flag

    def fit(self, X, y):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.array([str(c) for c in X_df.columns])
        Xa = X_df.to_numpy(dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])

        rules: list[tuple[int, str, float]] = []
        best_acc = 0.5  # balanced accuracy of predicting "ok" everywhere
        for _ in range(self.max_rules):
            best = None
            for j in range(Xa.shape[1]):
                if any(r[0] == j for r in rules):
                    continue
                qs = np.unique(
                    np.quantile(Xa[:, j], np.linspace(0.02, 0.98, self.n_candidates))
                )
                for thr in qs:
                    for op in (">", "<"):
                        acc = balanced_accuracy_score(y, self._apply(Xa, rules + [(j, op, thr)]))
                        if best is None or acc > best[0]:
                            best = (acc, (j, op, float(thr)))
            if best is None or best[0] <= best_acc + 1e-4:
                break
            best_acc = best[0]
            rules.append(best[1])
        self.rules_ = rules
        return self

    def predict(self, X):
        check_is_fitted(self, "rules_")
        Xa = (X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float))
        return self._apply(Xa, self.rules_).astype(int)

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])

    def describe(self) -> list[str]:
        check_is_fitted(self, "rules_")
        return [f"{self.feature_names_in_[j]} {op} {thr:.3g}" for j, op, thr in self.rules_]
