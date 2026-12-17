"""Run deterministic and reference classification baselines across splits (train / val / test)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from features import NUM_FEATURES, SplitDataset, build_split_dataset
from file_env import (
    RAW_SPY_METADATA,
    RUNS_DIR,
    baseline_dir,
    clear_baseline_outputs,
    ensure_dir,
    load_json,
    load_yaml,
    save_json,
    save_predictions_csv,
)
from metrics import compute_classification_metrics, compute_yearly_metrics
from trading_env import TradingEnvironment

SPLITS: tuple[str, ...] = ("train", "val", "test")


def run_baselines_for_split(split_ds: SplitDataset, train_up_rate: float, seed: int = 42) -> None:
    """Evaluate all four baselines on a single SplitDataset and save CSVs + summary.json."""
    clear_baseline_outputs(split_ds.split)
    out_dir = ensure_dir(baseline_dir(split_ds.split))

    n = len(split_ds)
    random_preds = np.random.default_rng(seed).integers(0, 2, size=n, dtype=np.int64)

    baselines: dict[str, tuple[str, np.ndarray, np.ndarray]] = {
        "always_up": ("Always Up (p=1.0)", np.ones(n, dtype=np.float64), np.ones(n, dtype=np.int64)),
        "train_base_rate": (
            f"Train Base Rate (p={train_up_rate:.3f})",
            np.full(n, train_up_rate, dtype=np.float64),
            np.full(n, int(train_up_rate >= 0.5), dtype=np.int64),
        ),
        "previous_direction": (
            "Previous Direction",
            split_ds.prev_directions.astype(np.float64),
            split_ds.prev_directions.astype(np.int64),
        ),
        "random_guess": (f"Random Guess (seed={seed})", np.full(n, 0.5, dtype=np.float64), random_preds),
    }

    summary_rows: dict[str, dict[str, Any]] = {}
    yearly_rows: dict[str, dict[str, Any]] = {}
    for key, (label, probs, preds) in baselines.items():
        save_predictions_csv(out_dir / f"{key}_predictions.csv", split_ds.dates, split_ds.years, split_ds.y, probs, preds)
        overall = compute_classification_metrics(split_ds.y, probs, y_pred=preds)
        summary_rows[key] = overall
        yearly_rows[key] = compute_yearly_metrics(split_ds.years, split_ds.y, probs, y_pred=preds)
        print(
            f"[{split_ds.split:5s}] {label:26s} | Acc={overall['accuracy']:.4f} | "
            f"BalAcc={overall['balanced_accuracy']:.4f} | Brier={overall['brier_score']:.4f} | "
            f"PredUp={overall['pred_up_rate']:.2%}"
        )

    raw_meta = load_json(RAW_SPY_METADATA, required=False) or {}
    save_json(
        out_dir / "summary.json",
        {
            "run_id": f"baselines_{split_ds.split}",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_sha256": raw_meta.get("csv_sha256"),
            "split": split_ds.split,
            "seed": seed,
            "train_up_rate": float(train_up_rate),
            "num_features": NUM_FEATURES,
            "split_summary": split_ds.summary(),
            "scaler": split_ds.scaler.to_dict(),
            "metrics": summary_rows,
            "by_year": yearly_rows,
        },
    )


def main() -> None:
    cfg = load_yaml()
    data_cfg = cfg["data"]
    seed = int(cfg["training"].get("seed", 42))

    env = TradingEnvironment(
        lookback=int(data_cfg.get("lookback", 84)),
        label_mode=str(data_cfg.get("label_mode", "open_to_close")),
    )
    warmup_mode = str(data_cfg.get("warmup_mode", "drop"))
    clip_value = float(data_cfg.get("clip_value", 10.0))

    train_ds = build_split_dataset(env, split="train", scaler=None, warmup_mode=warmup_mode, clip_value=clip_value)
    train_up_rate = float(train_ds.y.mean())

    for split_name in SPLITS:
        split_ds = (
            train_ds
            if split_name == "train"
            else build_split_dataset(env, split=split_name, scaler=train_ds.scaler, warmup_mode=warmup_mode, clip_value=clip_value)
        )
        run_baselines_for_split(split_ds, train_up_rate=train_up_rate, seed=seed)
    print(f"Saved baseline results under {RUNS_DIR}")


if __name__ == "__main__":
    main()
