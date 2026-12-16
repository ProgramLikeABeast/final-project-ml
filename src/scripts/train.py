"""Training script for SPY next-day direction classifiers across hyperparameter setups.

- Trains models strictly on `train` (2016-2022) via TradingEnvironment -> features.py.
- Keeps `val` (2023-2024) and `test` (2025-2026) untouched during training (MLP early stopping
  uses an internal chronological tail of `train`).
- Saves every training run into its own subdirectory under `src/runs/`.
- Exposes `load_trained_run(run_dir)` for `validation.py` and `test.py`.
"""

from __future__ import annotations

import os

# Keep OpenMP single-threaded so scikit-learn, XGBoost, and PyTorch coexist cleanly on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from features import FeatureScaler, NUM_FEATURES, SplitDataset, build_split_dataset
from metrics import compute_classification_metrics, compute_yearly_metrics, save_json, save_predictions_csv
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


def resolve_path(path_like: Path | str) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _make_unique_run_dir(output_root: Path, model_name: str, setup_name: str | None = None) -> Path:
    model_root = output_root / model_name
    model_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base_name = setup_name if setup_name else timestamp
    candidate = model_root / base_name
    suffix = 1
    while candidate.exists():
        candidate = model_root / f"{base_name}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def load_trained_run(run_dir: Path | str) -> tuple[Any, FeatureScaler, dict[str, Any]]:
    """Reload a saved model's weights, train-fitted FeatureScaler, and run metadata."""
    in_dir = Path(run_dir)
    model_cfg = json.loads((in_dir / "model_config.json").read_text(encoding="utf-8"))
    model_name = model_cfg["model_name"]
    model = MODEL_REGISTRY[model_name].load(in_dir)
    scaler = FeatureScaler.load(in_dir / "scaler.json")
    metadata = json.loads((in_dir / "run_metadata.json").read_text(encoding="utf-8"))
    return model, scaler, metadata


def _fit_and_save_one(
    model_name: str,
    params: dict[str, Any],
    train_ds: SplitDataset,
    data_config: dict[str, Any],
    output_root: Path,
    setup_name: str | None,
    seed: int,
    mlp_internal_val_frac: float,
) -> dict[str, Any]:
    kwargs = {"seed": seed, **params}
    if model_name == "mlp":
        kwargs.setdefault("input_dim", NUM_FEATURES)
    clf = MODEL_REGISTRY[model_name](**kwargs)

    if model_name == "mlp" and 0.0 < mlp_internal_val_frac < 0.5:
        cut = int(len(train_ds) * (1.0 - mlp_internal_val_frac))
        clf.fit(train_ds.X_scaled[:cut], train_ds.y[:cut], X_val=train_ds.X_scaled[cut:], y_val=train_ds.y[cut:])
    else:
        clf.fit(train_ds.X_scaled, train_ds.y)

    run_dir = _make_unique_run_dir(output_root, model_name=model_name, setup_name=setup_name)
    weights_path = clf.save(run_dir)
    train_ds.scaler.save(run_dir / "scaler.json")

    tr_probs = clf.predict_proba(train_ds.X_scaled)
    tr_preds = (tr_probs >= 0.5).astype(int)
    save_predictions_csv(run_dir / "train_predictions.csv", train_ds.dates, train_ds.years, train_ds.y, tr_probs, tr_preds)

    tr_overall = compute_classification_metrics(train_ds.y, tr_probs, y_pred=tr_preds)
    metadata: dict[str, Any] = {
        "run_id": run_dir.name,
        "setup_name": setup_name or "default",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "weights_file": weights_path.name,
        "hyperparams": clf.get_params(),
        "data_config": data_config,
        "train_split_summary": train_ds.summary(),
        "train_metrics": {
            "overall": tr_overall,
            "by_year": compute_yearly_metrics(train_ds.years, train_ds.y, tr_probs, y_pred=tr_preds),
        },
    }
    save_json(run_dir / "run_metadata.json", metadata)

    print(
        f"[TRAIN] {model_name:19s} | setup={metadata['setup_name']:22s} | "
        f"Train Acc={tr_overall['accuracy']:.4f} BalAcc={tr_overall['balanced_accuracy']:.4f} "
        f"Brier={tr_overall['brier_score']:.4f} -> {model_name}/{run_dir.name}"
    )
    return {"run_dir": str(run_dir), "weights_path": str(weights_path), "metadata": metadata}


def _load_train_dataset(data_cfg: dict[str, Any]) -> tuple[SplitDataset, dict[str, Any]]:
    proc_path = resolve_path(data_cfg.get("processed_dir", "data/processed"))
    lookback = int(data_cfg.get("lookback", 84))
    label_mode = str(data_cfg.get("label_mode", "open_to_close"))
    warmup_mode = str(data_cfg.get("warmup_mode", "drop"))
    clip_value = float(data_cfg.get("clip_value", 10.0))

    env = TradingEnvironment(processed_dir=proc_path, lookback=lookback, label_mode=label_mode)
    train_ds = build_split_dataset(env, split="train", scaler=None, warmup_mode=warmup_mode, clip_value=clip_value)
    resolved_cfg = {
        "processed_dir": str(proc_path),
        "lookback": lookback,
        "label_mode": label_mode,
        "warmup_mode": warmup_mode,
        "clip_value": clip_value,
        "num_features": NUM_FEATURES,
        "feature_names": list(train_ds.feature_names),
    }
    return train_ds, resolved_cfg


def train(
    models: Sequence[str] = ALL_MODEL_NAMES,
    model_params: dict[str, dict[str, Any]] | None = None,
    data_cfg: dict[str, Any] | None = None,
    output_root: Path | str = "src/runs",
    seed: int = 42,
    mlp_internal_val_frac: float = 0.15,
    setup_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Train one setup per requested model strictly on `train` and save each run to its own folder."""
    out_root = resolve_path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    train_ds, resolved_data_cfg = _load_train_dataset(data_cfg or {})
    params_by_model = model_params or {}

    return {
        model_name: _fit_and_save_one(
            model_name=model_name,
            params=params_by_model.get(model_name, {}),
            train_ds=train_ds,
            data_config=resolved_data_cfg,
            output_root=out_root,
            setup_name=setup_name,
            seed=seed,
            mlp_internal_val_frac=mlp_internal_val_frac,
        )
        for model_name in models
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
}


def _format_val(val: Any) -> str:
    if val is None:
        return "none"
    if isinstance(val, str):
        return "bal" if val == "balanced" else val
    if isinstance(val, (list, tuple)):
        return "x".join(str(x) for x in val)
    if isinstance(val, float):
        return f"{val:g}".replace(".", "p").replace("-", "m")
    return str(val)


def expand_hyperparameter_grids(
    grids_by_model: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Expand `hyperparameter_grids` into named setups via Cartesian product of each parameter's values."""
    expanded: dict[str, dict[str, dict[str, Any]]] = {}
    for model_name, spec in grids_by_model.items():
        fixed = dict(spec.get("fixed", {}))
        grid = dict(spec.get("grid", {}))
        keys = list(grid.keys())
        value_lists = [grid[k] for k in keys]

        setups: dict[str, dict[str, Any]] = {}
        for combo in itertools.product(*value_lists):
            varied = dict(zip(keys, combo))
            name_parts = [f"{_PARAM_SHORT_NAMES.get(k, k)}{_format_val(v)}" for k, v in varied.items()]
            setup_name = "_".join(name_parts) if name_parts else "default"
            setups[setup_name] = {**fixed, **varied}
        expanded[model_name] = setups
    return expanded


def train_hyperparameter_setups(
    setups_by_model: dict[str, dict[str, dict[str, Any]]],
    models: Sequence[str] = ALL_MODEL_NAMES,
    data_cfg: dict[str, Any] | None = None,
    output_root: Path | str = "src/runs",
    seed: int = 42,
    mlp_internal_val_frac: float = 0.15,
) -> list[dict[str, Any]]:
    """Train all named hyperparameter setups for each requested model, loading data only once."""
    out_root = resolve_path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    train_ds, resolved_data_cfg = _load_train_dataset(data_cfg or {})

    runs: list[dict[str, Any]] = []
    for model_name in models:
        for setup_name, hp in setups_by_model.get(model_name, {}).items():
            runs.append(
                _fit_and_save_one(
                    model_name=model_name,
                    params=hp,
                    train_ds=train_ds,
                    data_config=resolved_data_cfg,
                    output_root=out_root,
                    setup_name=setup_name,
                    seed=seed,
                    mlp_internal_val_frac=mlp_internal_val_frac,
                )
            )
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SPY direction classifiers on the train split.")
    parser.add_argument("--config", type=Path, default=SRC_DIR / "configs/experiment.yaml")
    parser.add_argument("--models", nargs="+", default=None, choices=list(ALL_MODEL_NAMES))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--all-setups", action="store_true", help="Train all setups defined in experiment.yaml.")
    parser.add_argument("--setup-name", type=str, default=None, help="Subdirectory tag for a single run.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_cfg = cfg["training"]
    common = {
        "models": args.models or train_cfg.get("models", list(ALL_MODEL_NAMES)),
        "data_cfg": cfg["data"],
        "output_root": args.output_root or train_cfg.get("output_root", "src/runs"),
        "seed": int(args.seed if args.seed is not None else train_cfg.get("seed", 42)),
        "mlp_internal_val_frac": float(train_cfg.get("mlp_internal_val_frac", 0.15)),
    }

    if args.all_setups:
        if "hyperparameter_grids" in cfg:
            setups_by_model = expand_hyperparameter_grids(cfg["hyperparameter_grids"])
        else:
            setups_by_model = cfg.get("hyperparameter_setups", {})
        runs = train_hyperparameter_setups(setups_by_model=setups_by_model, **common)
        print(f"Completed training {len(runs)} runs under {resolve_path(common['output_root'])}")
    else:
        train(model_params=cfg.get("models", {}), setup_name=args.setup_name, **common)


if __name__ == "__main__":
    main()
