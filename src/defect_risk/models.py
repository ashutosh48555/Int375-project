"""Candidate models compared in cross-validation."""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .features import DomainFeatures
from .rules import ThresholdRuleClassifier


def candidates() -> dict:
    rs = RANDOM_STATE
    return {
        "majority_class": DummyClassifier(strategy="prior"),
        "threshold_rules": ThresholdRuleClassifier(max_rules=4),
        "logistic_regression": Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=rs
        ),
        # SMOTE lives inside the pipeline so it only ever sees training folds.
        "random_forest_smote": ImbPipeline(
            [
                ("smote", SMOTE(random_state=rs)),
                ("clf", RandomForestClassifier(
                    n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=rs
                )),
            ]
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            l2_regularization=1.0, early_stopping=False, random_state=rs,
        ),
        "hgb_domain_features": Pipeline(
            [
                ("features", DomainFeatures()),
                ("clf", HistGradientBoostingClassifier(
                    learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                    l2_regularization=1.0, early_stopping=False, random_state=rs,
                )),
            ]
        ),
        "xgboost": XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.9,
            colsample_bytree=0.9, eval_metric="logloss", n_jobs=2, random_state=rs,
        ),
    }
