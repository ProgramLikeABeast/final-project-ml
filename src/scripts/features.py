"""Strictly causal 22-D SPY + VIX feature extraction and preprocessing built on TradingEnvironment.

Architecture:
- Pulls lookback windows directly from `TradingEnvironment.get_window(idx)` (up to 84 prior days + day t).
- Computes a fixed 22-D feature vector (19 SPY OHLCV features including `ret_5d` + 3 VIX features).
- Handles warm-up windows (< 85 rows during the first 84 days) cleanly without crashing or leaking:
  - `warmup_mode="drop"` (default): computes strict lookback features (NaN when history < required horizon)
    and drops incomplete warm-up rows during preprocessing so every feature keeps exact horizon semantics.
  - `warmup_mode="expanding"`: computes adaptive expanding-prefix warm-up features using available rows so
    even early warm-up rows yield finite 22-D vectors.
- Fits Z-score preprocessing (`FeatureScaler`, clipped to [-clip_value, clip_value]) strictly on `train`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_env import TradingEnvironment

VALID_WARMUP_MODES: tuple[str, ...] = ("drop", "expanding")
RET_HORIZONS: tuple[int, ...] = (1, 3, 5, 7, 10, 21, 42, 84)
MA_HORIZONS: tuple[int, ...] = (10, 21, 42, 84)
VOL_HORIZONS: tuple[int, ...] = (7, 21, 42, 84)

FEATURE_COLUMNS: tuple[str, ...] = (
    *(f"ret_{k}d" for k in RET_HORIZONS),
    *(f"ma_ratio_{k}" for k in MA_HORIZONS),
    *(f"vol_{k}d" for k in VOL_HORIZONS),
    "rel_vol_21",
    "hl_range",
    "oc_ret",
    "vix_close",
    "vix_ret_1d",
    "vix_ma_ratio_21",
)
NUM_FEATURES: int = len(FEATURE_COLUMNS)  # 22


@dataclass(frozen=True)
class FeatureScaler:
    """Z-score scaler fitted strictly on the training split."""

    feature_names: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    clip_value: float = 10.0

    def transform(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        scaled = (arr - self.mean) / self.std
        return np.clip(scaled, -self.clip_value, self.clip_value).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
            "clip_value": float(self.clip_value),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureScaler":
        return cls(
            feature_names=tuple(payload["feature_names"]),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            clip_value=float(payload.get("clip_value", 10.0)),
        )

    def save(self, path: Path | str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "FeatureScaler":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


@dataclass
class SplitDataset:
    """Container for one chronological split's aligned 22-D features, labels, and metadata."""

    split: str
    indices: np.ndarray
    dates: list[str]
    years: np.ndarray
    X_raw: np.ndarray
    X_scaled: np.ndarray
    y: np.ndarray
    prev_directions: np.ndarray
    feature_names: tuple[str, ...]
    scaler: FeatureScaler
    warmup_mode: str
    num_warmup_dropped: int
    num_boundary_dropped: int

    def __len__(self) -> int:
        return int(len(self.y))

    def summary(self) -> dict[str, Any]:
        pos = int(self.y.sum())
        neg = int(len(self.y) - pos)
        return {
            "split": self.split,
            "num_samples": int(len(self.y)),
            "num_features": int(self.X_scaled.shape[1]),
            "first_date": self.dates[0] if self.dates else None,
            "last_date": self.dates[-1] if self.dates else None,
            "class_1_up": pos,
            "class_0_down_or_flat": neg,
            "up_rate": float(pos / len(self.y)) if len(self.y) > 0 else 0.0,
            "warmup_mode": self.warmup_mode,
            "num_warmup_dropped": int(self.num_warmup_dropped),
            "num_boundary_dropped": int(self.num_boundary_dropped),
        }


def compute_log_return(prices: np.ndarray, k: int, expanding: bool = False) -> float:
    """Compute k-day log return: log(P_t / P_{t-k})."""
    n = len(prices)
    if n > k:
        return float(np.log(prices[-1] / prices[-1 - k]))
    if expanding:
        return float(np.log(prices[-1] / prices[0])) if n > 1 else 0.0
    return float("nan")


def compute_ma_ratio(prices: np.ndarray, k: int, expanding: bool = False) -> float:
    """Compute relative price deviation from k-day simple moving average: P_t / SMA_k(P)_t - 1."""
    n = len(prices)
    if n >= k:
        sma = float(np.mean(prices[-k:]))
        return float((prices[-1] / sma) - 1.0)
    if expanding:
        sma = float(np.mean(prices))
        return float((prices[-1] / sma) - 1.0)
    return float("nan")


def compute_rolling_volatility(daily_log_rets: np.ndarray, k: int, expanding: bool = False) -> float:
    """Compute k-day realized rolling volatility of daily log returns (ddof=1)."""
    if len(daily_log_rets) >= k:
        return float(np.std(daily_log_rets[-k:], ddof=1))
    if expanding:
        return float(np.std(daily_log_rets, ddof=1)) if len(daily_log_rets) >= 2 else 0.0
    return float("nan")


def compute_relative_volume(volume: np.ndarray, window: int = 21, expanding: bool = False) -> float:
    """Compute log relative trading volume vs. moving average: log(Vol_t / SMA_window(Vol)_t)."""
    n = len(volume)
    if n >= window:
        return float(np.log(volume[-1] / float(np.mean(volume[-window:]))))
    if expanding:
        return float(np.log(volume[-1] / float(np.mean(volume))))
    return float("nan")


def compute_hl_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    """Compute normalized intraday trading range: (High_t - Low_t) / Close_t."""
    return float((high[-1] - low[-1]) / close[-1])


def compute_oc_return(open_p: np.ndarray, close: np.ndarray) -> float:
    """Compute intraday open-to-close return: (Close_t - Open_t) / Open_t."""
    return float((close[-1] - open_p[-1]) / open_p[-1])


def compute_vix_close(vix: np.ndarray) -> float:
    """Return day-t Cboe VIX closing level."""
    return float(vix[-1])


def compute_vix_ret_1d(vix: np.ndarray, expanding: bool = False) -> float:
    """Compute 1-day VIX log change: log(VIX_t / VIX_{t-1})."""
    if len(vix) >= 2 and vix[-1] > 0.0 and vix[-2] > 0.0:
        return float(np.log(vix[-1] / vix[-2]))
    return 0.0 if expanding else float("nan")


def compute_vix_ma_ratio(vix: np.ndarray, window: int = 21, expanding: bool = False) -> float:
    """Compute VIX relative deviation from its rolling mean: VIX_t / SMA_window(VIX)_t - 1."""
    if len(vix) >= window:
        vix_sma = float(np.mean(vix[-window:]))
        return float((vix[-1] / vix_sma) - 1.0) if vix_sma > 0.0 else float("nan")
    if expanding:
        vix_sma = float(np.mean(vix))
        return float((vix[-1] / vix_sma) - 1.0) if vix_sma > 0.0 else 0.0
    return float("nan")


def compute_features_from_window(
    window_df: pd.DataFrame,
    warmup_mode: str = "drop",
) -> np.ndarray:
    """Aggregate all 22 individual causal features from a window provided by TradingEnvironment."""
    if warmup_mode not in VALID_WARMUP_MODES:
        raise ValueError(f"Unknown warmup_mode '{warmup_mode}'; expected one of {VALID_WARMUP_MODES}")
    if window_df is None or window_df.empty:
        raise ValueError("window_df must contain at least 1 row.")

    close = window_df["Close"].to_numpy(dtype=np.float64)
    open_p = window_df["Open"].to_numpy(dtype=np.float64)
    high = window_df["High"].to_numpy(dtype=np.float64)
    low = window_df["Low"].to_numpy(dtype=np.float64)
    volume = np.clip(window_df["Volume"].to_numpy(dtype=np.float64), 1.0, None)
    vix = window_df["VIX_Close"].to_numpy(dtype=np.float64)

    expanding = warmup_mode == "expanding"
    daily_log_rets = np.log(close[1:] / close[:-1]) if len(close) >= 2 else np.empty(0, dtype=np.float64)

    feats: list[float] = [
        *[compute_log_return(close, k, expanding) for k in RET_HORIZONS],
        *[compute_ma_ratio(close, k, expanding) for k in MA_HORIZONS],
        *[compute_rolling_volatility(daily_log_rets, k, expanding) for k in VOL_HORIZONS],
        compute_relative_volume(volume, window=21, expanding=expanding),
        compute_hl_range(high, low, close),
        compute_oc_return(open_p, close),
        compute_vix_close(vix),
        compute_vix_ret_1d(vix, expanding=expanding),
        compute_vix_ma_ratio(vix, window=21, expanding=expanding),
    ]

    vec = np.asarray(feats, dtype=np.float64)
    if vec.shape != (NUM_FEATURES,):
        raise RuntimeError(f"Expected {NUM_FEATURES} features, got shape {vec.shape}")
    return vec


def fit_scaler(X_train_raw: np.ndarray, clip_value: float = 10.0) -> FeatureScaler:
    """Fit Z-score scaler exclusively on finite training rows."""
    arr = np.asarray(X_train_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != NUM_FEATURES:
        raise ValueError(f"Expected 2D array with {NUM_FEATURES} columns, got shape {arr.shape}")
    finite_mask = np.isfinite(arr).all(axis=1)
    valid = arr[finite_mask]
    if len(valid) < 50:
        raise ValueError(f"Insufficient finite training rows to fit scaler: {len(valid)}")
    mean = valid.mean(axis=0)
    std = valid.std(axis=0, ddof=0)
    std = np.where(std < 1e-8, 1.0, std)
    return FeatureScaler(
        feature_names=FEATURE_COLUMNS,
        mean=mean,
        std=std,
        clip_value=clip_value,
    )


def build_split_dataset(
    env: TradingEnvironment,
    split: str,
    scaler: FeatureScaler | None = None,
    warmup_mode: str = "drop",
    clip_value: float = 10.0,
) -> SplitDataset:
    """Pull windows from TradingEnvironment for `split`, compute 22-D features, and preprocess.

    - Boundary-crossing samples are excluded by `env.get_split_indices(split)`.
    - Warm-up windows (< 85 rows) are passed into `compute_features_from_window(window_df, warmup_mode)`.
      In `"drop"` mode, rows with any NaN (first 84 days of 2016) are dropped during preprocessing.
      In `"expanding"` mode, adaptive warm-up values are computed and retained.
    - If `scaler` is None, fits `FeatureScaler` strictly on this split (only permitted when `split == "train"`).
    """
    if scaler is None and split != "train":
        raise ValueError(
            f"Refusing to fit FeatureScaler on split='{split}'. "
            "Fit scaler on 'train' first and pass it in to prevent data leakage."
        )

    valid_indices = env.get_split_indices(split)
    dropped_boundary = env.get_dropped_boundary_indices(split)

    kept_indices: list[int] = []
    kept_dates: list[str] = []
    kept_years: list[int] = []
    kept_features: list[np.ndarray] = []
    kept_labels: list[int] = []
    kept_prev_dirs: list[int] = []
    num_warmup_dropped = 0

    for idx in valid_indices:
        window_df = env.get_window(idx)
        feat_vec = compute_features_from_window(window_df, warmup_mode=warmup_mode)
        if not np.isfinite(feat_vec).all():
            num_warmup_dropped += 1
            continue
        label = env.get_label(idx)
        info = env.get_row_info(idx)
        kept_indices.append(idx)
        kept_dates.append(info["date"])
        kept_years.append(info["year"])
        kept_features.append(feat_vec)
        kept_labels.append(label)
        kept_prev_dirs.append(info["prev_direction"])

    if not kept_features:
        raise ValueError(f"No valid feature rows produced for split '{split}' (warmup_mode='{warmup_mode}').")

    X_raw = np.vstack(kept_features).astype(np.float64)
    y = np.asarray(kept_labels, dtype=np.int64)
    prev_dirs = np.asarray(kept_prev_dirs, dtype=np.int64)
    years_arr = np.asarray(kept_years, dtype=np.int64)
    idx_arr = np.asarray(kept_indices, dtype=np.int64)

    fitted_scaler = scaler if scaler is not None else fit_scaler(X_raw, clip_value=clip_value)
    X_scaled = fitted_scaler.transform(X_raw)

    return SplitDataset(
        split=split,
        indices=idx_arr,
        dates=kept_dates,
        years=years_arr,
        X_raw=X_raw,
        X_scaled=X_scaled,
        y=y,
        prev_directions=prev_dirs,
        feature_names=FEATURE_COLUMNS,
        scaler=fitted_scaler,
        warmup_mode=warmup_mode,
        num_warmup_dropped=num_warmup_dropped,
        num_boundary_dropped=len(dropped_boundary),
    )


def prepare_all_splits(
    env: TradingEnvironment,
    warmup_mode: str = "drop",
    clip_value: float = 10.0,
) -> tuple[dict[str, SplitDataset], FeatureScaler]:
    """Build train, val, and test SplitDatasets using a single train-fitted FeatureScaler."""
    train_ds = build_split_dataset(
        env, split="train", scaler=None, warmup_mode=warmup_mode, clip_value=clip_value
    )
    val_ds = build_split_dataset(
        env, split="val", scaler=train_ds.scaler, warmup_mode=warmup_mode, clip_value=clip_value
    )
    test_ds = build_split_dataset(
        env, split="test", scaler=train_ds.scaler, warmup_mode=warmup_mode, clip_value=clip_value
    )
    return {"train": train_ds, "val": val_ds, "test": test_ds}, train_ds.scaler
