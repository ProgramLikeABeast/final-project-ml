"""Run deterministic and reference classification baselines across splits (train / val / test).

Mirrors the structure of `final-project/src/scripts/run_baselines.py` while implementing
the classification baselines specified in the CS 6140 proposal:
- always_up:          predicts SPY closes above open every day (p_t = 1.0, y_hat = 1)
- train_base_rate:    predicts constant training up-rate probability (climatology Brier benchmark)
- previous_direction: uses day t's own direction as prediction for day t+1
- random_guess:       equal-probability random up/down reference (p_t = 0.5, seeded Bernoulli draw)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from features import NUM_FEATURES, SplitDataset, prepare_all_splits
from metrics import compute_classification_metrics, compute_yearly_metrics, save_json, save_predictions_csv
from trading_env import TradingEnvironment


def _resolve_path(path_like: Path | str) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def run_baselines_for_split(
    split_ds: SplitDataset,
    train_up_rate: float,
    output_root: Path,
    seed: int = 42,
    raw_metadata_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all baselines on a single SplitDataset and save CSVs + summary.json."""
    out_dir = output_root / f"baselines_{split_ds.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(split_ds)
    rng = np.random.default_rng(seed)
    random_preds = rng.integers(0, 2, size=n, dtype=np.int64)

    baselines: dict[str, tuple[str, np.ndarray, np.ndarray]] = {
        "always_up": (
            "Always Up (p=1.0)",
            np.ones(n, dtype=np.float64),
            np.ones(n, dtype=np.int64),
        ),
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
        "random_guess": (
            f"Random Guess (seed={seed})",
            np.full(n, 0.5, dtype=np.float64),
            random_preds,
        ),
    }

    summary_rows: dict[str, dict[str, Any]] = {}
    yearly_rows: dict[str, dict[str, Any]] = {}

    for key, (label, probs, preds) in baselines.items():
        save_predictions_csv(
            path=out_dir / f"{key}_predictions.csv",
            dates=split_ds.dates,
            years=split_ds.years,
            y_true=split_ds.y,
            y_prob=probs,
            y_pred=preds,
        )
        metrics = compute_classification_metrics(split_ds.y, probs, y_pred=preds)
        metrics["strategy"] = key
        metrics["label"] = label
        summary_rows[key] = metrics
        yearly_rows[key] = compute_yearly_metrics(split_ds.years, split_ds.y, probs, y_pred=preds)
        print(
            f"[{split_ds.split:5s}] {label:26s} | Acc={metrics['accuracy']:.4f} | "
            f"BalAcc={metrics['balanced_accuracy']:.4f} | Brier={metrics['brier_score']:.4f} | "
            f"PredUp={metrics['pred_up_rate']:.2%}"
        )

    data_sha256 = None
    if raw_metadata_path is not None and raw_metadata_path.is_file():
        raw_meta = json.loads(raw_metadata_path.read_text(encoding="utf-8"))
        data_sha256 = raw_meta.get("csv_sha256")

    payload: dict[str, Any] = {
        "run_id": f"baselines_{split_ds.split}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_sha256": data_sha256,
        "split": split_ds.split,
        "seed": seed,
        "train_up_rate": float(train_up_rate),
        "num_features": NUM_FEATURES,
        "split_summary": split_ds.summary(),
        "scaler": split_ds.scaler.to_dict(),
        "metrics": summary_rows,
        "by_year": yearly_rows,
    }
    save_json(out_dir / "summary.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run classification baselines across train/val/test splits.")
    parser.add_argument("--config", type=Path, default=SRC_DIR / "configs/experiment.yaml")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--label-mode", type=str, default=None, choices=["open_to_close", "close_to_close"])
    parser.add_argument("--warmup-mode", type=str, default=None, choices=["drop", "expanding"])
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    output_root = _resolve_path(args.output_root or train_cfg.get("output_root", "src/runs"))
    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    raw_meta_path = _resolve_path(data_cfg["raw_spy_metadata"]) if "raw_spy_metadata" in data_cfg else None

    env = TradingEnvironment(
        processed_dir=_resolve_path(data_cfg.get("processed_dir", "data/processed")),
        lookback=int(data_cfg.get("lookback", 84)),
        label_mode=args.label_mode or str(data_cfg.get("label_mode", "open_to_close")),
    )
    all_splits, _ = prepare_all_splits(
        env=env,
        warmup_mode=args.warmup_mode or str(data_cfg.get("warmup_mode", "drop")),
        clip_value=float(data_cfg.get("clip_value", 10.0)),
    )
    train_up_rate = float(all_splits["train"].y.mean())

    for split_name in args.splits:
        run_baselines_for_split(
            split_ds=all_splits[split_name],
            train_up_rate=train_up_rate,
            output_root=output_root,
            seed=seed,
            raw_metadata_path=raw_meta_path,
        )
    print(f"Saved baseline results under {output_root}")


if __name__ == "__main__":
    main()
