"""Train all SPY next-day direction classifiers on the 2016-2022 train split."""

from __future__ import annotations

import os

# Keep OpenMP single-threaded so scikit-learn, XGBoost, and PyTorch coexist cleanly on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from datetime import datetime, timezone
import itertools
from pathlib import Path
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from features import FeatureScaler, NUM_FEATURES, build_split_dataset
from file_env import (
    PROCESSED_DIR,
    RUNS_DIR,
    clear_train_outputs,
    ensure_dir,
    load_json,
    load_yaml,
    model_run_dir,
    save_json,
    save_predictions_csv,
)
from metrics import compute_classification_metrics, compute_yearly_metrics
from models.logistic_regression import LogisticRegressionClassifier
from models.random_forest import RandomForestClassifierModel
# Import xgboost before torch (mlp_model) to avoid macOS dual-libomp runtime collision.
from models.xgboost_model import XGBoostClassifierModel
from models.mlp_model import PyTorchMLPClassifier
from trading_env import TradingEnvironment

ALL_MODEL_NAMES: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "mlp",
)

MODEL_REGISTRY = {
    "logistic_regression": LogisticRegressionClassifier,
    "random_forest": RandomForestClassifierModel,
    "xgboost": XGBoostClassifierModel,
    "mlp": PyTorchMLPClassifier,
}

_PARAM_SHORT_NAMES: dict[str, str] = {
    "C": "C",
    "class_weight": "cw",
    "n_estimators": "n",
    "max_depth": "d",
    "min_samples_leaf": "leaf",
    "learning_rate": "lr",
    "reg_lambda": "lam",
    "hidden_dims": "h",
    "dropout": "drop",
    "lr": "lr",
    "weight_decay": "wd",
    "val_frac": "cut",
}


def load_trained_run(run_dir: Path | str) -> tuple[Any, FeatureScaler, dict[str, Any]]:
    """Reload a saved model's weights, train-fitted FeatureScaler, and run metadata."""
    in_dir = Path(run_dir)
    model_cfg = load_json(in_dir / "model_config.json")
    model = MODEL_REGISTRY[model_cfg["model_name"]].load(in_dir)
    scaler = FeatureScaler.load(in_dir / "scaler.json")
    metadata = load_json(in_dir / "run_metadata.json")
    return model, scaler, metadata


def _format_val(val: Any) -> str:
    if val is None:
        return "none"
    if isinstance(val, str):
        return "bal" if val == "balanced" else val
    if isinstance(val, (list, tuple)):
        return "x".join(str(x) for x in val)
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def expand_hyperparameter_grids(
    grids_by_model: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Expand hyperparameter grids into named setups via Cartesian product."""
    expanded: dict[str, dict[str, dict[str, Any]]] = {}
    for model_name, spec in grids_by_model.items():
        fixed = dict(spec.get("fixed", {}))
        grid = dict(spec.get("grid", {}))
        keys = list(grid.keys())

        setups: dict[str, dict[str, Any]] = {}
        for combo in itertools.product(*(grid[k] for k in keys)):
            varied = dict(zip(keys, combo))
            setup_name = "_".join(f"{_PARAM_SHORT_NAMES.get(k, k)}={_format_val(v)}" for k, v in varied.items())
            setups[setup_name or "default"] = {**fixed, **varied}
        expanded[model_name] = setups
    return expanded


def train(cfg: dict[str, Any]) -> None:
    """Prepare the training split and fit every hyperparameter setup from experiment.yaml."""
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    lookback = int(data_cfg.get("lookback", 84))
    label_mode = str(data_cfg.get("label_mode", "open_to_close"))
    warmup_mode = str(data_cfg.get("warmup_mode", "drop"))
    clip_value = float(data_cfg.get("clip_value", 10.0))

    env = TradingEnvironment(lookback=lookback, label_mode=label_mode)
    train_ds = build_split_dataset(env, split="train", scaler=None, warmup_mode=warmup_mode, clip_value=clip_value)
    resolved_data_cfg = {
        "processed_dir": str(PROCESSED_DIR),
        "lookback": lookback,
        "label_mode": label_mode,
        "warmup_mode": warmup_mode,
        "clip_value": clip_value,
        "num_features": NUM_FEATURES,
        "feature_names": list(train_ds.feature_names),
    }

    models = train_cfg.get("models", list(ALL_MODEL_NAMES))
    seed = int(train_cfg.get("seed", 42))
    clear_train_outputs(ALL_MODEL_NAMES)
    ensure_dir(RUNS_DIR)

    setups_by_model = expand_hyperparameter_grids(cfg["hyperparameter_grids"])
    total_runs = 0

    for model_name in models:
        model_cls = MODEL_REGISTRY[model_name]
        for setup_name, hp in setups_by_model.get(model_name, {}).items():
            clf = model_cls(seed=seed, **hp)
            clf.fit(train_ds.X_scaled, train_ds.y)

            run_dir = model_run_dir(model_name, setup_name)
            weights_path = clf.save(run_dir)
            train_ds.scaler.save(run_dir / "scaler.json")

            tr_probs = clf.predict_proba(train_ds.X_scaled)
            tr_preds = (tr_probs >= 0.5).astype(int)
            save_predictions_csv(run_dir / "train_predictions.csv", train_ds.dates, train_ds.years, train_ds.y, tr_probs, tr_preds)

            tr_overall = compute_classification_metrics(train_ds.y, tr_probs, y_pred=tr_preds)
            save_json(
                run_dir / "run_metadata.json",
                {
                    "run_id": setup_name,
                    "setup_name": setup_name,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "model_name": model_name,
                    "weights_file": weights_path.name,
                    "hyperparams": clf.get_params(),
                    "data_config": resolved_data_cfg,
                    "train_split_summary": train_ds.summary(),
                    "train_metrics": {
                        "overall": tr_overall,
                        "by_year": compute_yearly_metrics(train_ds.years, train_ds.y, tr_probs, y_pred=tr_preds),
                    },
                },
            )
            print(
                f"[TRAIN] {model_name:19s} | setup={setup_name:22s} | "
                f"Train Acc={tr_overall['accuracy']:.4f} BalAcc={tr_overall['balanced_accuracy']:.4f} "
                f"Brier={tr_overall['brier_score']:.4f} -> {model_name}/{setup_name}"
            )
            total_runs += 1

    print(f"Completed training {total_runs} runs under {RUNS_DIR}")


def main() -> None:
    train(load_yaml())


if __name__ == "__main__":
    main()
