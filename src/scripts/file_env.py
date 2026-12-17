"""Centralized project paths, file I/O, discovery, safeguards, and cleanup helpers."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

# Hardcoded canonical project paths
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

CONFIG_PATH = SRC_DIR / "configs/experiment.yaml"
RAW_DIR = PROJECT_ROOT / "data/raw"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
RAW_SPY_METADATA = RAW_DIR / "spy_daily_raw.metadata.json"

RUNS_DIR = SRC_DIR / "runs"
FROZEN_TEST_DIR = RUNS_DIR / "frozen_test"
FIGURES_DIR = SRC_DIR / "figures"

VAL_SUMMARY_CSV = RUNS_DIR / "validation_summary.csv"
VAL_SUMMARY_JSON = RUNS_DIR / "validation_summary.json"
TEST_SUMMARY_CSV = FROZEN_TEST_DIR / "test_summary.csv"
TEST_SUMMARY_AGG_CSV = FROZEN_TEST_DIR / "test_summary_agg.csv"
TEST_SUMMARY_JSON = FROZEN_TEST_DIR / "test_summary.json"
TEST_FIGURE_PATH = FIGURES_DIR / "test.png"


# Dynamic path builders (by split / model / setup / seed)
def baseline_dir(split: str) -> Path:
    return RUNS_DIR / f"baselines_{split}"


def model_run_dir(model_name: str, setup_name: str) -> Path:
    return RUNS_DIR / model_name / setup_name


def seed_run_dir(model_name: str, seed: int) -> Path:
    return FROZEN_TEST_DIR / model_name / f"seed_{seed}"


# Reusable directory / file safeguards & I/O helpers
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_file(path: Path, hint: str = "") -> Path:
    if not path.is_file():
        suffix = f" {hint}" if hint else ""
        raise FileNotFoundError(f"Missing required file: {path}.{suffix}")
    return path


def require_dir(path: Path, hint: str = "") -> Path:
    if not path.is_dir():
        suffix = f" {hint}" if hint else ""
        raise FileNotFoundError(f"Missing required directory: {path}.{suffix}")
    return path


def load_yaml(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(require_file(path).read_text(encoding="utf-8"))


def load_json(path: Path, required: bool = True, hint: str = "") -> dict[str, Any] | None:
    if not path.is_file():
        if required:
            require_file(path, hint=hint)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> Path:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def save_predictions_csv(
    path: Path,
    dates: list[str],
    years: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray | None = None,
    threshold: float = 0.5,
) -> Path:
    """Save per-day predictions to CSV."""
    ensure_dir(path.parent)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    yhat = np.asarray(y_pred, dtype=np.int64) if y_pred is not None else (yp >= threshold).astype(np.int64)
    pd.DataFrame(
        {
            "Date": dates,
            "year": np.asarray(years, dtype=np.int64),
            "y_true": np.asarray(y_true, dtype=np.int64),
            "y_prob": yp,
            "y_pred": yhat,
        }
    ).to_csv(path, index=False)
    return path


def list_split_csvs(split: str, prefix: str, processed_dir: Path = PROCESSED_DIR) -> list[Path]:
    """Return sorted yearly CSV paths for a split, raising if directory or files are missing."""
    split_dir = require_dir(processed_dir / split, hint="Run src/data/split_by_year.py first.")
    csv_files = sorted(split_dir.glob(f"{prefix}_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No '{prefix}_*.csv' files found in {split_dir}.")
    return csv_files


def discover_model_run_dirs(models: Sequence[str] | None = None) -> list[Path]:
    """Find all saved training run directories under `src/runs/<model>/<setup>/`."""
    require_dir(RUNS_DIR, hint="Run train.py first.")
    allowed = set(models) if models else None
    found: list[Path] = []
    for cfg_path in sorted(RUNS_DIR.rglob("model_config.json")):
        run_dir = cfg_path.parent
        if "frozen_test" in run_dir.relative_to(RUNS_DIR).parts:
            continue
        if not ((run_dir / "scaler.json").is_file() and (run_dir / "run_metadata.json").is_file()):
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if allowed is not None and cfg.get("model_name") not in allowed:
            continue
        found.append(run_dir)
    if not found:
        raise FileNotFoundError(f"No saved model runs found under {RUNS_DIR}. Run train.py first.")
    return found


def load_baselines_metrics(split: str) -> dict[str, Any] | None:
    """Load saved baseline metrics dict for a split if available."""
    summary = load_json(baseline_dir(split) / "summary.json", required=False)
    return summary.get("metrics") if summary is not None else None


# Cleanup helpers (strict sequential invalidation)
def remove_path(path: Path) -> None:
    """Delete a file or directory tree if it exists."""
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def clear_baseline_outputs(split: str) -> None:
    remove_path(baseline_dir(split))


def clear_test_outputs() -> None:
    remove_path(FROZEN_TEST_DIR)
    remove_path(TEST_FIGURE_PATH)


def clear_validation_outputs(run_dirs: Sequence[Path] = ()) -> None:
    for run_dir in run_dirs:
        remove_path(run_dir / "val_predictions.csv")
        remove_path(run_dir / "val_metrics.json")
    remove_path(VAL_SUMMARY_CSV)
    remove_path(VAL_SUMMARY_JSON)
    if FIGURES_DIR.is_dir():
        for old_fig in FIGURES_DIR.glob("validation_*.png"):
            old_fig.unlink()
    clear_test_outputs()


def clear_train_outputs(model_names: Sequence[str]) -> None:
    for model_name in model_names:
        remove_path(RUNS_DIR / model_name)
    clear_validation_outputs()
