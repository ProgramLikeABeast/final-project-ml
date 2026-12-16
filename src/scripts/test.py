"""Frozen test split (2025-2026) evaluation across 5 random seeds using best validation setups.

Protocol (strictly leak-free):
1. Reads the best hyperparameter setup per classifier frozen in `src/runs/validation_summary.json`.
2. For each of 5 random seeds (default: 42, 43, 44, 45, 46):
   - Seed 42 reloads the already-trained checkpoint from `src/runs/<model>/<best_setup>/`.
   - Seeds 43-46 train strictly on `train` (2016-2022) with identical frozen hyperparameters
     and save their weights under `src/runs/frozen_test/<model>/seed_<seed>/`.
3. Evaluates every frozen model once on the 2025-2026 `test` split (489 valid days).
4. Saves per-seed and 5-seed mean +/- std summaries plus the single-page `src/figures/test.png`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from features import NUM_FEATURES, build_split_dataset
from metrics import compute_classification_metrics, compute_yearly_metrics, save_json, save_predictions_csv
from plotting import plot_test_results
from trading_env import TradingEnvironment
from train import ALL_MODEL_NAMES, MODEL_REGISTRY, load_trained_run, resolve_path

DEFAULT_TEST_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


def _strip_non_init_params(model_name: str, hyperparams: dict[str, Any]) -> dict[str, Any]:
    """Remove metadata-only keys saved in model_config.json before re-instantiating a model."""
    skip = {"model_name", "seed", "best_epoch"}
    cleaned = {k: v for k, v in hyperparams.items() if k not in skip}
    if model_name == "mlp":
        cleaned.setdefault("input_dim", NUM_FEATURES)
    return cleaned


def _train_frozen_setup_for_seed(
    model_name: str,
    init_params: dict[str, Any],
    train_ds: Any,
    seed: int,
    mlp_internal_val_frac: float,
    save_dir: Path,
) -> Any:
    """Train one frozen best setup from scratch on `train` for a given seed and save weights."""
    clf = MODEL_REGISTRY[model_name](seed=seed, **init_params)
    if model_name == "mlp" and 0.0 < mlp_internal_val_frac < 0.5:
        cut = int(len(train_ds) * (1.0 - mlp_internal_val_frac))
        clf.fit(train_ds.X_scaled[:cut], train_ds.y[:cut], X_val=train_ds.X_scaled[cut:], y_val=train_ds.y[cut:])
    else:
        clf.fit(train_ds.X_scaled, train_ds.y)

    save_dir.mkdir(parents=True, exist_ok=True)
    clf.save(save_dir)
    train_ds.scaler.save(save_dir / "scaler.json")
    return clf


def run_frozen_test(
    output_root: Path | str = "src/runs",
    figures_dir: Path | str = "src/figures",
    seeds: Sequence[int] = DEFAULT_TEST_SEEDS,
    mlp_internal_val_frac: float = 0.15,
) -> dict[str, Any]:
    """Evaluate all 4 classifiers' best validation setups across 5 random seeds on frozen Test."""
    out_root = resolve_path(output_root)
    fig_dir = resolve_path(figures_dir)
    val_summary_path = out_root / "validation_summary.json"
    if not val_summary_path.is_file():
        raise FileNotFoundError(f"Missing {val_summary_path}. Run validation.py before test.py.")

    val_summary = json.loads(val_summary_path.read_text(encoding="utf-8"))
    best_per_model: dict[str, dict[str, Any]] = val_summary["best_per_model"]

    # Load data config from the first best run so test uses identical lookback/label/warmup settings
    first_best_dir = Path(next(iter(best_per_model.values()))["run_dir"])
    first_meta = json.loads((first_best_dir / "run_metadata.json").read_text(encoding="utf-8"))
    data_cfg = first_meta["data_config"]

    env = TradingEnvironment(
        processed_dir=data_cfg["processed_dir"],
        lookback=int(data_cfg["lookback"]),
        label_mode=str(data_cfg["label_mode"]),
    )
    train_ds = build_split_dataset(
        env=env,
        split="train",
        scaler=None,
        warmup_mode=str(data_cfg["warmup_mode"]),
        clip_value=float(data_cfg["clip_value"]),
    )
    test_ds = build_split_dataset(
        env=env,
        split="test",
        scaler=train_ds.scaler,
        warmup_mode=str(data_cfg["warmup_mode"]),
        clip_value=float(data_cfg["clip_value"]),
    )

    test_root = out_root / "frozen_test"
    test_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for model_name in ALL_MODEL_NAMES:
        if model_name not in best_per_model:
            continue
        best_info = best_per_model[model_name]
        best_run_dir = Path(best_info["run_dir"])
        setup_name = str(best_info["setup_name"])
        base_model, base_scaler, base_meta = load_trained_run(best_run_dir)
        base_seed = int(base_meta["hyperparams"].get("seed", 42))
        init_params = _strip_non_init_params(model_name, base_meta["hyperparams"])

        for seed in seeds:
            seed_dir = test_root / model_name / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)

            if int(seed) == base_seed:
                model = base_model
                scaler = base_scaler
                model.save(seed_dir)
                scaler.save(seed_dir / "scaler.json")
                source = f"reloaded:{best_run_dir.relative_to(out_root)}"
            else:
                model = _train_frozen_setup_for_seed(
                    model_name=model_name,
                    init_params=init_params,
                    train_ds=train_ds,
                    seed=int(seed),
                    mlp_internal_val_frac=mlp_internal_val_frac,
                    save_dir=seed_dir,
                )
                scaler = train_ds.scaler
                source = "retrained_on_train_split"

            X_test = scaler.transform(test_ds.X_raw)
            probs = model.predict_proba(X_test)
            preds = (probs >= 0.5).astype(int)

            save_predictions_csv(
                path=seed_dir / "test_predictions.csv",
                dates=test_ds.dates,
                years=test_ds.years,
                y_true=test_ds.y,
                y_prob=probs,
                y_pred=preds,
            )
            overall = compute_classification_metrics(test_ds.y, probs, y_pred=preds)
            by_year = compute_yearly_metrics(test_ds.years, test_ds.y, probs, y_pred=preds)

            seed_payload = {
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_name": model_name,
                "setup_name": setup_name,
                "seed": int(seed),
                "source": source,
                "hyperparams": model.get_params(),
                "test_split_summary": test_ds.summary(),
                "test_metrics": {"overall": overall, "by_year": by_year},
            }
            save_json(seed_dir / "test_metrics.json", seed_payload)

            rows.append(
                {
                    "model_name": model_name,
                    "setup_name": setup_name,
                    "seed": int(seed),
                    "test_acc": overall["accuracy"],
                    "test_bal_acc": overall["balanced_accuracy"],
                    "test_brier": overall["brier_score"],
                    "test_log_loss": overall["log_loss"],
                    "test_roc_auc": overall["roc_auc"],
                    "test_pred_up_rate": overall["pred_up_rate"],
                    "acc_2025": by_year.get("2025", {}).get("accuracy"),
                    "acc_2026": by_year.get("2026", {}).get("accuracy"),
                }
            )
            print(
                f"[TEST ] {model_name:19s} | setup={setup_name:24s} | seed={seed} | "
                f"Acc={overall['accuracy']:.4f} BalAcc={overall['balanced_accuracy']:.4f} "
                f"Brier={overall['brier_score']:.4f} AUC={overall['roc_auc']:.4f}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(test_root / "test_summary.csv", index=False)

    # 5-seed mean +/- std aggregation per classifier (ddof=0 matches RL report convention)
    agg_rows: list[dict[str, Any]] = []
    for model_name in ALL_MODEL_NAMES:
        grp = df[df["model_name"] == model_name]
        if grp.empty:
            continue
        agg_row = {
            "model_name": model_name,
            "setup_name": str(grp["setup_name"].iloc[0]),
            "num_seeds": int(len(grp)),
            "acc_mean": float(grp["test_acc"].mean()),
            "acc_std": float(grp["test_acc"].std(ddof=0)),
            "bal_acc_mean": float(grp["test_bal_acc"].mean()),
            "bal_acc_std": float(grp["test_bal_acc"].std(ddof=0)),
            "brier_mean": float(grp["test_brier"].mean()),
            "brier_std": float(grp["test_brier"].std(ddof=0)),
            "log_loss_mean": float(grp["test_log_loss"].mean()),
            "log_loss_std": float(grp["test_log_loss"].std(ddof=0)),
            "roc_auc_mean": float(grp["test_roc_auc"].mean()),
            "roc_auc_std": float(grp["test_roc_auc"].std(ddof=0)),
            "pred_up_mean": float(grp["test_pred_up_rate"].mean()),
            "acc_2025_mean": float(grp["acc_2025"].mean()),
            "acc_2026_mean": float(grp["acc_2026"].mean()),
        }
        agg_rows.append(agg_row)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(test_root / "test_summary_agg.csv", index=False)

    baselines_test_path = out_root / "baselines_test" / "summary.json"
    test_baselines = (
        json.loads(baselines_test_path.read_text(encoding="utf-8")).get("metrics")
        if baselines_test_path.is_file()
        else None
    )

    test_fig = str(plot_test_results(df, figures_dir=fig_dir, test_baselines=test_baselines))

    payload: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": [int(s) for s in seeds],
        "test_split_summary": test_ds.summary(),
        "test_baselines": test_baselines,
        "aggregated_5seed": agg_rows,
        "per_seed_runs": rows,
        "figure_path": test_fig,
    }
    save_json(test_root / "test_summary.json", payload)

    print("\nFrozen Test (2025-2026) — 5-Seed Mean +/- Std Summary:")
    for r in agg_rows:
        print(
            f"  * {r['model_name']:19s} ({r['setup_name']:24s}) | "
            f"Acc={r['acc_mean']:.4f} +/- {r['acc_std']:.4f} | "
            f"BalAcc={r['bal_acc_mean']:.4f} +/- {r['bal_acc_std']:.4f} | "
            f"Brier={r['brier_mean']:.4f} +/- {r['brier_std']:.4f}"
        )
    if test_baselines:
        print("\nTest Baselines (2025-2026):")
        for k in ("always_up", "train_base_rate", "previous_direction", "random_guess"):
            if k in test_baselines:
                m = test_baselines[k]
                print(
                    f"  - {k:19s} | Acc={m['accuracy']:.4f} | "
                    f"BalAcc={m['balanced_accuracy']:.4f} | Brier={m['brier_score']:.4f}"
                )
    print(f"\nSaved test summary -> {test_root / 'test_summary.json'}")
    print(f"Saved test figure  -> {test_fig}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 5-seed frozen test evaluation on the 2025-2026 test split."
    )
    parser.add_argument("--config", type=Path, default=SRC_DIR / "configs/experiment.yaml")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=SRC_DIR / "figures")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_TEST_SEEDS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_cfg = cfg["training"]
    run_frozen_test(
        output_root=args.output_root or train_cfg.get("output_root", "src/runs"),
        figures_dir=args.figures_dir,
        seeds=args.seeds,
        mlp_internal_val_frac=float(train_cfg.get("mlp_internal_val_frac", 0.15)),
    )


if __name__ == "__main__":
    main()
