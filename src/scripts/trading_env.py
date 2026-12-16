"""Data-driven TradingEnvironment for strictly causal SPY + VIX window access and split boundaries.

Responsibilities:
1. Load cleaned yearly SPY and VIX CSVs from data/processed/{train,val,test}/ (or raw CSV fallback),
   aligning SPY and VIX strictly by Date with causal forward-fill on VIX.
2. Provide strictly causal lookback windows up to day t's close via `get_window(idx)`:
   - For idx < lookback (warm-up period), returns all available historical rows [0 .. idx] (< lookback + 1 rows).
   - For idx >= lookback, returns exact (lookback + 1) rows [idx - lookback .. idx], covering day t-84 through day t.
3. Enforce split-boundary integrity:
   - Any day t whose next-day target y_t (day t+1) falls into a different split or past the end of the dataset
     is excluded from valid labeled indices for that split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_RAW_SPY_CSV = Path("data/raw/spy_daily_raw.csv")
DEFAULT_RAW_VIX_CSV = Path("data/raw/vix_daily_raw.csv")
DEFAULT_LOOKBACK = 84

VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
VALID_LABEL_MODES: tuple[str, ...] = ("open_to_close", "close_to_close")

SPLIT_YEAR_RANGES: dict[str, tuple[int, int]] = {
    "train": (2016, 2022),
    "val": (2023, 2024),
    "test": (2025, 2026),
}


def _resolve_split_from_year(year: int) -> str:
    for split_name, (start_y, end_y) in SPLIT_YEAR_RANGES.items():
        if start_y <= year <= end_y:
            return split_name
    raise ValueError(f"Year {year} does not belong to any configured split: {SPLIT_YEAR_RANGES}")


def _load_split_csvs(processed_dir: Path, prefix: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for split_name in VALID_SPLITS:
        split_dir = processed_dir / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected split directory not found: {split_dir}")
        csv_files = sorted(split_dir.glob(f"{prefix}_*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No '{prefix}_*.csv' files found in {split_dir}")
        for csv_path in csv_files:
            df_part = pd.read_csv(csv_path)
            df_part["split"] = split_name
            frames.append(df_part)
    combined = pd.concat(frames, ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"]).dt.strftime("%Y-%m-%d")
    combined = combined.sort_values("Date", kind="mergesort").drop_duplicates(subset=["Date"], keep="last")
    return combined.reset_index(drop=True)


class TradingEnvironment:
    """Strictly causal market data environment serving 84-day lookback windows and boundary-safe labels."""

    def __init__(
        self,
        processed_dir: Path | str | None = DEFAULT_PROCESSED_DIR,
        raw_spy_csv: Path | str | None = None,
        raw_vix_csv: Path | str | None = None,
        lookback: int = DEFAULT_LOOKBACK,
        label_mode: str = "open_to_close",
    ) -> None:
        if lookback < 1:
            raise ValueError(f"lookback must be >= 1, got {lookback}")
        if label_mode not in VALID_LABEL_MODES:
            raise ValueError(f"Unknown label_mode '{label_mode}'; expected one of {VALID_LABEL_MODES}")

        self.lookback = int(lookback)
        self.label_mode = label_mode

        if raw_spy_csv is not None and raw_vix_csv is not None:
            spy_df = pd.read_csv(Path(raw_spy_csv))
            vix_df = pd.read_csv(Path(raw_vix_csv))
            spy_df["Date"] = pd.to_datetime(spy_df["Date"]).dt.strftime("%Y-%m-%d")
            spy_df = spy_df.sort_values("Date", kind="mergesort").reset_index(drop=True)
            spy_df["split"] = pd.to_datetime(spy_df["Date"]).dt.year.map(_resolve_split_from_year)
            vix_df["Date"] = pd.to_datetime(vix_df["Date"]).dt.strftime("%Y-%m-%d")
            vix_df = vix_df.sort_values("Date", kind="mergesort").drop_duplicates(subset=["Date"], keep="last")
        else:
            base_dir = Path(processed_dir or DEFAULT_PROCESSED_DIR)
            spy_df = _load_split_csvs(base_dir, prefix="spy_daily")
            vix_df = _load_split_csvs(base_dir, prefix="vix_daily")

        vix_col = "VIX_Close" if "VIX_Close" in vix_df.columns else "Close"
        vix_aligned = vix_df[["Date", vix_col]].rename(columns={vix_col: "VIX_Close"})

        merged = spy_df.drop(columns=["VIX_Close"], errors="ignore").merge(vix_aligned, on="Date", how="left")
        # Strictly causal forward-fill only if a rare holiday mismatch exists (never backfill)
        merged["VIX_Close"] = merged["VIX_Close"].ffill()
        merged["year"] = pd.to_datetime(merged["Date"]).dt.year.astype(int)

        if merged["VIX_Close"].isna().any():
            missing_dates = merged.loc[merged["VIX_Close"].isna(), "Date"].tolist()[:5]
            raise ValueError(f"VIX_Close has unfillable leading NaNs on dates: {missing_dates}")

        self.df: pd.DataFrame = merged.reset_index(drop=True)
        self._num_rows: int = len(self.df)

    def __len__(self) -> int:
        return self._num_rows

    def get_window(self, idx: int) -> pd.DataFrame:
        """Return strictly causal historical window ending at day `idx` (inclusive).

        Returns:
            DataFrame containing rows [max(0, idx - lookback) .. idx].
            - When idx < lookback (first 84 trading days), returns fewer than (lookback + 1) rows
              so downstream feature engineering computes warm-up values without future leakage.
            - When idx >= lookback, returns exact (lookback + 1) rows (84 prior days + day idx).
        """
        if idx < 0 or idx >= self._num_rows:
            raise IndexError(f"Index {idx} out of bounds for TradingEnvironment of length {self._num_rows}")
        start_idx = max(0, idx - self.lookback)
        return self.df.iloc[start_idx : idx + 1].copy()

    def is_warmup_index(self, idx: int) -> bool:
        """Return True if day `idx` has fewer than `lookback` prior trading days available."""
        if idx < 0 or idx >= self._num_rows:
            raise IndexError(f"Index {idx} out of bounds for TradingEnvironment of length {self._num_rows}")
        return idx < self.lookback

    def is_boundary_crossing(self, idx: int) -> bool:
        """Return True if day `idx`'s target label (day idx+1) crosses a split boundary or dataset end."""
        if idx < 0 or idx >= self._num_rows:
            raise IndexError(f"Index {idx} out of bounds for TradingEnvironment of length {self._num_rows}")
        if idx + 1 >= self._num_rows:
            return True
        current_split = self.df.at[idx, "split"]
        next_split = self.df.at[idx + 1, "split"]
        return bool(current_split != next_split)

    def get_split_indices(self, split: str) -> list[int]:
        """Return all chronologically sorted valid labeled indices strictly inside `split`.

        Drops any index whose next-day label (idx + 1) crosses into another split or past the dataset.
        """
        if split not in VALID_SPLITS:
            raise ValueError(f"Unknown split '{split}'; expected one of {VALID_SPLITS}")
        raw_indices = self.df.index[self.df["split"] == split].tolist()
        return [int(idx) for idx in raw_indices if not self.is_boundary_crossing(int(idx))]

    def get_dropped_boundary_indices(self, split: str) -> list[int]:
        """Return indices in `split` dropped due to the split-boundary label rule."""
        if split not in VALID_SPLITS:
            raise ValueError(f"Unknown split '{split}'; expected one of {VALID_SPLITS}")
        raw_indices = self.df.index[self.df["split"] == split].tolist()
        return [int(idx) for idx in raw_indices if self.is_boundary_crossing(int(idx))]

    def get_label(self, idx: int) -> int:
        """Return the binary next-day direction label y_t for decision day `idx`.

        Raises ValueError if `idx` crosses a split boundary or is the last row in the dataset.
        """
        if self.is_boundary_crossing(idx):
            date_str = self.df.at[idx, "Date"]
            split_name = self.df.at[idx, "split"]
            raise ValueError(
                f"Index {idx} ({date_str}, split='{split_name}') crosses a split boundary "
                "and has no valid in-split next-day label."
            )
        next_row = self.df.iloc[idx + 1]
        if self.label_mode == "open_to_close":
            # Proposal Eq. (1): y_t = 1(Close_{t+1} > Open_{t+1})
            return int(float(next_row["Close"]) > float(next_row["Open"]))
        # Optional close-to-close direction: y_t = 1(Close_{t+1} > Close_t)
        curr_close = float(self.df.at[idx, "Close"])
        return int(float(next_row["Close"]) > curr_close)

    def get_window_and_label(self, idx: int) -> tuple[pd.DataFrame, int]:
        """Convenience method returning (causal_window_df, y_t) for a valid labeled index."""
        return self.get_window(idx), self.get_label(idx)

    def get_row_info(self, idx: int) -> dict[str, Any]:
        """Return strictly causal day-t metadata for logging and baseline evaluation."""
        if idx < 0 or idx >= self._num_rows:
            raise IndexError(f"Index {idx} out of bounds for TradingEnvironment of length {self._num_rows}")
        row = self.df.iloc[idx]
        if self.label_mode == "open_to_close":
            prev_direction = int(float(row["Close"]) > float(row["Open"]))
        else:
            if idx == 0:
                prev_direction = 1
            else:
                prev_direction = int(float(row["Close"]) > float(self.df.at[idx - 1, "Close"]))
        return {
            "idx": int(idx),
            "date": str(row["Date"]),
            "split": str(row["split"]),
            "year": int(row["year"]),
            "open": float(row["Open"]),
            "close": float(row["Close"]),
            "vix_close": float(row["VIX_Close"]),
            "prev_direction": prev_direction,
            "is_warmup": self.is_warmup_index(idx),
            "window_len": min(idx + 1, self.lookback + 1),
        }

    def summary(self) -> dict[str, Any]:
        """Return per-split row counts, valid counts, and boundary-dropped counts."""
        splits_info: dict[str, Any] = {}
        for split_name in VALID_SPLITS:
            mask = self.df["split"] == split_name
            raw_count = int(mask.sum())
            valid_indices = self.get_split_indices(split_name)
            dropped_indices = self.get_dropped_boundary_indices(split_name)
            first_date = str(self.df.loc[valid_indices[0], "Date"]) if valid_indices else None
            last_date = str(self.df.loc[valid_indices[-1], "Date"]) if valid_indices else None
            splits_info[split_name] = {
                "raw_days": raw_count,
                "valid_labeled_days": len(valid_indices),
                "boundary_dropped_days": len(dropped_indices),
                "boundary_dropped_dates": [str(self.df.at[i, "Date"]) for i in dropped_indices],
                "first_valid_date": first_date,
                "last_valid_date": last_date,
            }
        return {
            "total_rows": self._num_rows,
            "lookback": self.lookback,
            "label_mode": self.label_mode,
            "splits": splits_info,
        }


# Backward-friendly alias
SpyMarketEnv = TradingEnvironment
