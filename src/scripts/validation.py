"""Validation script for evaluating saved model runs on the 2023-2024 validation split.

Responsibilities:
- Discovers saved model runs under `src/runs/` (or explicit `--run-dirs`).
- Reloads each run's frozen weights and train-fitted `FeatureScaler` via `load_trained_run()`.
- Evaluates strictly on the `val` split (2023-2024) produced by TradingEnvironment -> features.py.
- Saves `val_predictions.csv` and `val_metrics.json` inside each evaluated run directory.
- Writes aggregated comparison tables (`validation_summary.csv` and `validation_summary.json`)
  and identifies the best hyperparameter setup per model (ranked by Validation Brier Score).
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

import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from features import build_split_dataset
from metrics import compute_classification_metrics, compute_yearly_metrics, save_json, save_predictions_csv
from plotting import plot_model_validation
from trading_env import TradingEnvironment
from train import ALL_MODEL_NAMES, load_trained_run, resolve_path


def discover_model_run_dirs(output_root: Path, models: Sequence[str] | None = None) -> list[Path]:
    """Find all saved training run directories under `src/runs/<model_name>/<setup>/` (skipping frozen_test)."""
    if not output_root.is_dir():
        return []
    allowed = set(models) if models else None
    found: list[Path] = []
    for cfg_path in sorted(output_root.rglob("model_config.json")):
        run_dir = cfg_path.parent
        if "frozen_test" in run_dir.relative_to(output_root).parts:
            continue
        if not ((run_dir / "scaler.json").is_file() and (run_dir / "run_metadata.json").is_file()):
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if allowed is not None and cfg.get("model_name") not in allowed:
            continue
        found.append(run_dir)
    return found


def validate_run(run_dir: Path, env: TradingEnvironment | None = None) -> dict[str, Any]:
    """Load one saved training run and evaluate it on the validation split."""
    model, scaler, meta = load_trained_run(run_dir)
    data_cfg = meta["data_config"]

    active_env = env or TradingEnvironment(
        processed_dir=data_cfg["processed_dir"],
        lookback=int(data_cfg["lookback"]),
        label_mode=str(data_cfg["label_mode"]),
    )
    val_ds = build_split_dataset(
        env=active_env,
        split="val",
        scaler=scaler,
        warmup_mode=str(data_cfg["warmup_mode"]),
        clip_value=float(data_cfg["clip_value"]),
    )

    val_probs = model.predict_proba(val_ds.X_scaled)
    val_preds = (val_probs >= 0.5).astype(int)

    save_predictions_csv(
        path=run_dir / "val_predictions.csv",
        dates=val_ds.dates,
        years=val_ds.years,
        y_true=val_ds.y,
        y_prob=val_probs,
        y_pred=val_preds,
    )

    overall = compute_classification_metrics(val_ds.y, val_probs, y_pred=val_preds)
    by_year = compute_yearly_metrics(val_ds.years, val_ds.y, val_probs, y_pred=val_preds)

    val_payload: dict[str, Any] = {
        "run_id": run_dir.name,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": meta["model_name"],
        "setup_name": meta.get("setup_name", "default"),
        "hyperparams": meta["hyperparams"],
        "val_split_summary": val_ds.summary(),
        "val_metrics": {"overall": overall, "by_year": by_year},
    }
    save_json(run_dir / "val_metrics.json", val_payload)

    tr_overall = meta.get("train_metrics", {}).get("overall", {})
    return {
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


def run_validation(
    output_root: Path | str = "src/runs",
    figures_dir: Path | str | None = "src/figures",
    run_dirs: Sequence[Path | str] | None = None,
    models: Sequence[str] | None = None,
    select_metric: str = "val_brier",
) -> dict[str, Any]:
    """Evaluate all discovered (or specified) model runs on `val`, plot overview, and summarize."""
    out_root = resolve_path(output_root)
    fig_dir = resolve_path(figures_dir) if figures_dir is not None else None
    targets = [resolve_path(p) for p in run_dirs] if run_dirs else discover_model_run_dirs(out_root, models=models)
    if not targets:
        raise FileNotFoundError(f"No saved model runs found under {out_root}. Run train.py first.")

    baselines_val_path = out_root / "baselines_val" / "summary.json"
    val_baselines = (
        json.loads(baselines_val_path.read_text(encoding="utf-8")).get("metrics")
        if baselines_val_path.is_file()
        else None
    )

    rows: list[dict[str, Any]] = []
    cached_env: TradingEnvironment | None = None
    for run_dir in targets:
        if cached_env is None:
            meta0 = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
            dcfg = meta0["data_config"]
            cached_env = TradingEnvironment(
                processed_dir=dcfg["processed_dir"],
                lookback=int(dcfg["lookback"]),
                label_mode=str(dcfg["label_mode"]),
            )
        row = validate_run(run_dir, env=cached_env)
        rows.append(row)
        print(
            f"[VAL  ] {row['model_name']:19s} | setup={row['setup_name']:22s} | "
            f"Acc={row['val_acc']:.4f} BalAcc={row['val_bal_acc']:.4f} "
            f"Brier={row['val_brier']:.4f} AUC={row['val_roc_auc']:.4f}"
        )

    ascending = select_metric in ("val_brier", "val_log_loss")
    df = pd.DataFrame(rows).sort_values(by=select_metric, ascending=ascending).reset_index(drop=True)
    summary_csv = out_root / "validation_summary.csv"
    df.to_csv(summary_csv, index=False)

    best_per_model: dict[str, dict[str, Any]] = {}
    model_figures: dict[str, str] = {}
    for model_name, group in df.groupby("model_name", sort=True):
        best_row = group.sort_values(by=select_metric, ascending=ascending).iloc[0].to_dict()
        best_per_model[str(model_name)] = best_row
        if fig_dir is not None:
            fig_path = plot_model_validation(
                model_name=str(model_name),
                model_df=group,
                figures_dir=fig_dir,
                val_baselines=val_baselines,
            )
            model_figures[str(model_name)] = str(fig_path)

    payload: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "select_metric": select_metric,
        "num_runs_evaluated": len(rows),
        "best_per_model": best_per_model,
        "val_baselines": val_baselines,
        "model_figures": model_figures,
        "all_runs": df.to_dict(orient="records"),
    }
    summary_json = out_root / "validation_summary.json"
    save_json(summary_json, payload)

    print(f"\nBest setup per model (selected by {select_metric}):")
    for model_name, best in best_per_model.items():
        print(
            f"  * {model_name:19s} -> {model_name}/{best['run_id']:24s} | "
            f"Val Acc={best['val_acc']:.4f} BalAcc={best['val_bal_acc']:.4f} Brier={best['val_brier']:.4f}"
        )
    print(f"Saved validation summary -> {summary_csv} and {summary_json}")
    if model_figures:
        print(f"Saved {len(model_figures)} per-classifier validation figures -> {fig_dir}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved model runs on the 2023-2024 validation split."
    )
    parser.add_argument("--config", type=Path, default=SRC_DIR / "configs/experiment.yaml")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=SRC_DIR / "figures")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures.")
    parser.add_argument("--run-dirs", nargs="+", type=Path, default=None, help="Specific run directories to validate.")
    parser.add_argument("--models", nargs="+", default=None, choices=list(ALL_MODEL_NAMES))
    parser.add_argument(
        "--select-metric",
        default="val_brier",
        choices=["val_brier", "val_acc", "val_bal_acc", "val_log_loss", "val_roc_auc"],
        help="Metric used to rank setups and choose best per model (default: val_brier).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_root = args.output_root or cfg["training"].get("output_root", "src/runs")
    run_validation(
        output_root=output_root,
        figures_dir=None if args.no_plots else args.figures_dir,
        run_dirs=args.run_dirs,
        models=args.models,
        select_metric=args.select_metric,
    )


if __name__ == "__main__":
    main()
