"""XGBoost gradient-boosted tree classifier for SPY next-day direction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from xgboost import XGBClassifier


class XGBoostClassifierModel:
    """XGBoost binary classifier with standardized save/load."""

    model_name: str = "xgboost"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 3,
        learning_rate: float = 0.03,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: float = 10.0,
        reg_lambda: float = 5.0,
        reg_alpha: float = 0.0,
        seed: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.min_child_weight = float(min_child_weight)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=self.seed,
            n_jobs=self.n_jobs,
            tree_method="hist",
        )
        self.is_fitted = False

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "XGBoostClassifierModel":
        del X_val, y_val
        self.model.fit(
            np.asarray(X_train, dtype=np.float32),
            np.asarray(y_train, dtype=np.int64),
            verbose=False,
        )
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("XGBoostClassifierModel must be fitted before predict_proba.")
        probs = self.model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]
        return np.asarray(probs, dtype=np.float64)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def save(self, run_dir: Path | str) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted XGBoostClassifierModel.")
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "model.ubj"
        self.model.save_model(str(weights_path))
        (out_dir / "model_config.json").write_text(
            json.dumps(self.get_params(), indent=2) + "\n", encoding="utf-8"
        )
        return weights_path

    @classmethod
    def load(cls, run_dir: Path | str) -> "XGBoostClassifierModel":
        in_dir = Path(run_dir)
        cfg = json.loads((in_dir / "model_config.json").read_text(encoding="utf-8"))
        inst = cls(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            min_child_weight=cfg["min_child_weight"],
            reg_lambda=cfg["reg_lambda"],
            reg_alpha=cfg["reg_alpha"],
            seed=cfg.get("seed", 42),
            n_jobs=cfg.get("n_jobs", 1),
        )
        inst.model.load_model(str(in_dir / "model.ubj"))
        inst.is_fitted = True
        return inst
