"""Classifier implementations for SPY next-day direction prediction."""

from .logistic_regression import LogisticRegressionClassifier
from .random_forest import RandomForestClassifierModel
# Import xgboost before torch (mlp_model) to avoid macOS dual-libomp runtime collision.
from .xgboost_model import XGBoostClassifierModel
from .mlp_model import PyTorchMLPClassifier

__all__ = [
    "LogisticRegressionClassifier",
    "RandomForestClassifierModel",
    "XGBoostClassifierModel",
    "PyTorchMLPClassifier",
]
