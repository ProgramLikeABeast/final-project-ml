"""Evaluate saved training runs on the 2023-2024 validation split, pick the best setup per model, and plot comparisons."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from features import FeatureScaler, build_split_dataset
from file_env import (
    FIGURES_DIR,
    VAL_SUMMARY_CSV,
    VAL_SUMMARY_JSON,
    clear_validation_outputs,
    discover_model_run_dirs,
    load_baselines_metrics,
    load_yaml,
    save_json,
    save_predictions_csv,
)
from metrics import compute_classification_metrics, compute_yearly_metrics
from plotting import plot_model_validation
from trading_env import TradingEnvironment
from train import load_trained_run


def validate(cfg: dict[str, Any]) -> None:
    """Evaluate all saved runs for the configured models on `val`, write summaries, and plot comparisons."""
    data_cfg = cfg["data"]
    select_metric = str(cfg.get("validation", {}).get("select_metric", "val_brier"))

    targets = discover_model_run_dirs(models=cfg["training"].get("models"))
    clear_validation_outputs(run_dirs=targets)
    val_baselines = load_baselines_metrics("val")

    env = TradingEnvironment(
        lookback=int(data_cfg.get("lookback", 84)),
        label_mode=str(data_cfg.get("label_mode", "open_to_close")),
    )
    val_ds = build_split_dataset(
        env=env,
        split="val",
        scaler=FeatureScaler.load(targets[0] / "scaler.json"),
        warmup_mode=str(data_cfg.get("warmup_mode", "drop")),
        clip_value=float(data_cfg.get("clip_value", 10.0)),
    )
    val_split_summary = val_ds.summary()

    rows: list[dict[str, Any]] = []
    for run_dir in targets:
        model, scaler, meta = load_trained_run(run_dir)
        val_probs = model.predict_proba(scaler.transform(val_ds.X_raw))
        val_preds = (val_probs >= 0.5).astype(int)

        save_predictions_csv(run_dir / "val_predictions.csv", val_ds.dates, val_ds.years, val_ds.y, val_probs, val_preds)

        overall = compute_classification_metrics(val_ds.y, val_probs, y_pred=val_preds)
        by_year = compute_yearly_metrics(val_ds.years, val_ds.y, val_probs, y_pred=val_preds)
        save_json(
            run_dir / "val_metrics.json",
            {
                "run_id": run_dir.name,
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_name": meta["model_name"],
                "setup_name": meta.get("setup_name", "default"),
                "hyperparams": meta["hyperparams"],
                "val_split_summary": val_split_summary,
                "val_metrics": {"overall": overall, "by_year": by_year},
            },
        )

        tr_overall = meta.get("train_metrics", {}).get("overall", {})
        row = {
            "run_id": run_dir.name,
            "model_name": meta["model_name"],
            "setup_name": meta.get("setup_name", "default"),
            "train_acc": tr_overall.get("accuracy"),
            "train_brier": tr_overall.get("brier_score"),
            "val_acc": overall["accuracy"],
            "val_bal_acc": overall["balanced_accuracy"],
            "val_brier": overall["brier_score"],
            "val_log_loss": overall["log_loss"],
            "val_roc_auc": overall["roc_auc"],
            "val_pred_up_rate": overall["pred_up_rate"],
            "run_dir": str(run_dir),
        }
        rows.append(row)
        print(
            f"[VAL  ] {row['model_name']:19s} | setup={row['setup_name']:22s} | "
            f"Acc={row['val_acc']:.4f} BalAcc={row['val_bal_acc']:.4f} "
            f"Brier={row['val_brier']:.4f} AUC={row['val_roc_auc']:.4f}"
        )

    ascending = select_metric in ("val_brier", "val_log_loss")
    df = pd.DataFrame(rows).sort_values(by=select_metric, ascending=ascending).reset_index(drop=True)
    df.to_csv(VAL_SUMMARY_CSV, index=False)

    best_per_model: dict[str, dict[str, Any]] = {}
    model_figures: dict[str, str] = {}
    for model_name, group in df.groupby("model_name", sort=True):
        best_per_model[str(model_name)] = group.sort_values(by=select_metric, ascending=ascending).iloc[0].to_dict()
        fig_path = plot_model_validation(str(model_name), group, figures_dir=FIGURES_DIR, val_baselines=val_baselines)
        model_figures[str(model_name)] = str(fig_path)

    save_json(
        VAL_SUMMARY_JSON,
        {
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "select_metric": select_metric,
            "num_runs_evaluated": len(rows),
            "best_per_model": best_per_model,
            "val_baselines": val_baselines,
            "model_figures": model_figures,
            "all_runs": df.to_dict(orient="records"),
        },
    )

    print(f"\nBest setup per model (selected by {select_metric}):")
    for model_name, best in best_per_model.items():
        print(
            f"  * {model_name:19s} -> {model_name}/{best['run_id']:24s} | "
            f"Val Acc={best['val_acc']:.4f} BalAcc={best['val_bal_acc']:.4f} Brier={best['val_brier']:.4f}"
        )
    print(f"Saved validation summary -> {VAL_SUMMARY_CSV} and {VAL_SUMMARY_JSON}")
    print(f"Saved {len(model_figures)} per-classifier validation figures -> {FIGURES_DIR}")


def main() -> None:
    validate(load_yaml())


if __name__ == "__main__":
    main()
