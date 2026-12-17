"""Evaluate each classifier's best validation setup across 5 random seeds on the 2025-2026 frozen test split."""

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

from features import SplitDataset, build_split_dataset
from file_env import (
    FIGURES_DIR,
    FROZEN_TEST_DIR,
    RUNS_DIR,
    TEST_SUMMARY_AGG_CSV,
    TEST_SUMMARY_CSV,
    TEST_SUMMARY_JSON,
    VAL_SUMMARY_JSON,
    clear_test_outputs,
    ensure_dir,
    load_baselines_metrics,
    load_json,
    load_yaml,
    model_run_dir,
    save_json,
    save_predictions_csv,
    seed_run_dir,
)
from metrics import compute_classification_metrics, compute_yearly_metrics
from plotting import plot_test_results
from trading_env import TradingEnvironment
from train import ALL_MODEL_NAMES, MODEL_REGISTRY, load_trained_run

DEFAULT_TEST_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
NON_INIT_PARAM_KEYS: frozenset[str] = frozenset({"model_name", "seed", "best_epoch"})


def evaluate_model_seeds(
    model_name: str,
    setup_name: str,
    train_ds: SplitDataset,
    test_ds: SplitDataset,
    seeds: list[int],
) -> list[dict[str, Any]]:
    """Evaluate one classifier's frozen validation setup across all requested random seeds."""
    best_run_dir = model_run_dir(model_name, setup_name)
    base_model, base_scaler, base_meta = load_trained_run(best_run_dir)
    base_seed = int(base_meta["hyperparams"].get("seed", 42))
    init_params = {k: v for k, v in base_meta["hyperparams"].items() if k not in NON_INIT_PARAM_KEYS}

    model_rows: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = ensure_dir(seed_run_dir(model_name, seed))

        if seed == base_seed:
            model, scaler = base_model, base_scaler
            X_test = base_scaler.transform(test_ds.X_raw)
            source = f"reloaded:{best_run_dir.relative_to(RUNS_DIR)}"
        else:
            model = MODEL_REGISTRY[model_name](seed=seed, **init_params)
            model.fit(train_ds.X_scaled, train_ds.y)
            scaler = train_ds.scaler
            X_test = test_ds.X_scaled
            source = "retrained_on_train_split"

        model.save(seed_dir)
        scaler.save(seed_dir / "scaler.json")

        probs = model.predict_proba(X_test)
        preds = (probs >= 0.5).astype(int)
        save_predictions_csv(seed_dir / "test_predictions.csv", test_ds.dates, test_ds.years, test_ds.y, probs, preds)

        overall = compute_classification_metrics(test_ds.y, probs, y_pred=preds)
        by_year = compute_yearly_metrics(test_ds.years, test_ds.y, probs, y_pred=preds)
        save_json(
            seed_dir / "test_metrics.json",
            {
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_name": model_name,
                "setup_name": setup_name,
                "seed": seed,
                "source": source,
                "hyperparams": model.get_params(),
                "test_metrics": {"overall": overall, "by_year": by_year},
            },
        )

        model_rows.append(
            {
                "model_name": model_name,
                "setup_name": setup_name,
                "seed": seed,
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
    return model_rows


def aggregate_seed_metrics(df: pd.DataFrame, models: list[str]) -> list[dict[str, Any]]:
    """Aggregate per-seed test results into mean +/- population std (ddof=0) per classifier."""
    agg_rows: list[dict[str, Any]] = []
    for model_name in models:
        grp = df[df["model_name"] == model_name]
        if grp.empty:
            continue
        agg_row: dict[str, Any] = {
            "model_name": model_name,
            "setup_name": str(grp["setup_name"].iloc[0]),
            "num_seeds": int(len(grp)),
        }
        for col, prefix in (
            ("test_acc", "acc"),
            ("test_bal_acc", "bal_acc"),
            ("test_brier", "brier"),
            ("test_log_loss", "log_loss"),
            ("test_roc_auc", "roc_auc"),
        ):
            agg_row[f"{prefix}_mean"] = float(grp[col].mean())
            agg_row[f"{prefix}_std"] = float(grp[col].std(ddof=0))
        agg_row["pred_up_mean"] = float(grp["test_pred_up_rate"].mean())
        agg_row["acc_2025_mean"] = float(grp["acc_2025"].mean())
        agg_row["acc_2026_mean"] = float(grp["acc_2026"].mean())
        agg_rows.append(agg_row)
    return agg_rows


def test(cfg: dict[str, Any]) -> None:
    """Run multi-seed frozen test evaluation for all configured classifiers and save summaries/figure."""
    data_cfg = cfg["data"]
    models = list(cfg["training"].get("models", ALL_MODEL_NAMES))
    seeds = [int(s) for s in cfg.get("test", {}).get("seeds", DEFAULT_TEST_SEEDS)]

    best_per_model: dict[str, dict[str, Any]] = load_json(
        VAL_SUMMARY_JSON, hint="Run validation.py before test.py."
    )["best_per_model"]

    env = TradingEnvironment(
        lookback=int(data_cfg.get("lookback", 84)),
        label_mode=str(data_cfg.get("label_mode", "open_to_close")),
    )
    warmup_mode = str(data_cfg.get("warmup_mode", "drop"))
    clip_value = float(data_cfg.get("clip_value", 10.0))

    train_ds = build_split_dataset(env=env, split="train", scaler=None, warmup_mode=warmup_mode, clip_value=clip_value)
    test_ds = build_split_dataset(env=env, split="test", scaler=train_ds.scaler, warmup_mode=warmup_mode, clip_value=clip_value)

    clear_test_outputs()
    ensure_dir(FROZEN_TEST_DIR)

    rows: list[dict[str, Any]] = []
    for model_name in models:
        if model_name in best_per_model:
            setup_name = str(best_per_model[model_name]["setup_name"])
            rows.extend(evaluate_model_seeds(model_name, setup_name, train_ds, test_ds, seeds))

    df = pd.DataFrame(rows)
    df.to_csv(TEST_SUMMARY_CSV, index=False)

    agg_rows = aggregate_seed_metrics(df, models)
    pd.DataFrame(agg_rows).to_csv(TEST_SUMMARY_AGG_CSV, index=False)

    test_baselines = load_baselines_metrics("test")
    test_fig = str(plot_test_results(df, figures_dir=FIGURES_DIR, test_baselines=test_baselines))

    save_json(
        TEST_SUMMARY_JSON,
        {
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": seeds,
            "test_split_summary": test_ds.summary(),
            "test_baselines": test_baselines,
            "aggregated_5seed": agg_rows,
            "per_seed_runs": rows,
            "figure_path": test_fig,
        },
    )

    print("\nFrozen Test (2025-2026) — 5-Seed Mean +/- Std Summary:")
    for r in agg_rows:
        print(
            f"  * {r['model_name']:19s} ({r['setup_name']:24s}) | "
            f"Acc={r['acc_mean']:.4f} +/- {r['acc_std']:.4f} | "
            f"BalAcc={r['bal_acc_mean']:.4f} +/- {r['bal_acc_std']:.4f} | "
            f"Brier={r['brier_mean']:.4f} +/- {r['brier_std']:.4f}"
        )
    print(f"Saved test summary -> {TEST_SUMMARY_JSON} | figure -> {test_fig}")


def main() -> None:
    test(load_yaml())


if __name__ == "__main__":
    main()
