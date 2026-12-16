"""Random Forest classifier for SPY next-day direction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class RandomForestClassifierModel:
    """Scikit-learn Random Forest classifier with standardized save/load."""

    model_name: str = "random_forest"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int | None = 6,
        min_samples_leaf: int = 20,
        max_features: str | float | int | None = "sqrt",
        class_weight: str | dict[int, float] | None = None,
        seed: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.class_weight = class_weight
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            class_weight=self.class_weight,
            random_state=self.seed,
            n_jobs=self.n_jobs,
        )
        self.is_fitted = False

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "class_weight": self.class_weight,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "RandomForestClassifierModel":
        del X_val, y_val
        self.model.fit(np.asarray(X_train, dtype=np.float64), np.asarray(y_train, dtype=np.int64))
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("RandomForestClassifierModel must be fitted before predict_proba.")
        probs = self.model.predict_proba(np.asarray(X, dtype=np.float64))[:, 1]
        return np.asarray(probs, dtype=np.float64)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def save(self, run_dir: Path | str) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted RandomForestClassifierModel.")
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "model.joblib"
        joblib.dump(self.model, weights_path)
        (out_dir / "model_config.json").write_text(
            json.dumps(self.get_params(), indent=2) + "\n", encoding="utf-8"
        )
        return weights_path

    @classmethod
    def load(cls, run_dir: Path | str) -> "RandomForestClassifierModel":
        in_dir = Path(run_dir)
        cfg = json.loads((in_dir / "model_config.json").read_text(encoding="utf-8"))
        inst = cls(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg.get("max_depth"),
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg.get("max_features", "sqrt"),
            class_weight=cfg.get("class_weight"),
            seed=cfg.get("seed", 42),
            n_jobs=cfg.get("n_jobs", 1),
        )
        inst.model = joblib.load(in_dir / "model.joblib")
        inst.is_fitted = True
        return inst
