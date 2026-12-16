"""L2-regularized Logistic Regression classifier for SPY next-day direction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


class LogisticRegressionClassifier:
    """Scikit-learn L2 Logistic Regression benchmark with standardized save/load."""

    model_name: str = "logistic_regression"

    def __init__(
        self,
        C: float = 0.1,
        max_iter: int = 1000,
        class_weight: str | dict[int, float] | None = None,
        seed: int = 42,
    ) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.class_weight = class_weight
        self.seed = int(seed)
        self.model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            solver="lbfgs",
            random_state=self.seed,
        )
        self.is_fitted = False

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "C": self.C,
            "max_iter": self.max_iter,
            "class_weight": self.class_weight,
            "seed": self.seed,
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "LogisticRegressionClassifier":
        del X_val, y_val
        self.model.fit(np.asarray(X_train, dtype=np.float64), np.asarray(y_train, dtype=np.int64))
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LogisticRegressionClassifier must be fitted before predict_proba.")
        probs = self.model.predict_proba(np.asarray(X, dtype=np.float64))[:, 1]
        return np.asarray(probs, dtype=np.float64)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def save(self, run_dir: Path | str) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted LogisticRegressionClassifier.")
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "model.joblib"
        joblib.dump(self.model, weights_path)
        (out_dir / "model_config.json").write_text(
            json.dumps(self.get_params(), indent=2) + "\n", encoding="utf-8"
        )
        return weights_path

    @classmethod
    def load(cls, run_dir: Path | str) -> "LogisticRegressionClassifier":
        in_dir = Path(run_dir)
        cfg = json.loads((in_dir / "model_config.json").read_text(encoding="utf-8"))
        inst = cls(
            C=cfg["C"],
            max_iter=cfg["max_iter"],
            class_weight=cfg.get("class_weight"),
            seed=cfg.get("seed", 42),
        )
        inst.model = joblib.load(in_dir / "model.joblib")
        inst.is_fitted = True
        return inst
