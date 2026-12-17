"""Download raw daily SPY and ^VIX data from Yahoo Finance into data/raw/."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

RAW_DIR = Path("data/raw")
START_DATE = "2016-01-01"
TARGETS = (
    ("SPY", RAW_DIR / "spy_daily_raw.csv"),
    ("^VIX", RAW_DIR / "vix_daily_raw.csv"),
)
REQUIRED_OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def normalize_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns if present and standardize the Date column."""
    if df is None or df.empty:
        raise ValueError("Downloaded DataFrame is empty; no market data returned.")

    cleaned = df.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)

    cleaned = cleaned.reset_index()
    if "Date" not in cleaned.columns and "index" in cleaned.columns:
        cleaned = cleaned.rename(columns={"index": "Date"})
    if "Date" not in cleaned.columns:
        raise ValueError(f"Expected 'Date' column in downloaded data, got {list(cleaned.columns)}")

    cleaned["Date"] = pd.to_datetime(cleaned["Date"]).dt.strftime("%Y-%m-%d")
    return cleaned.sort_values("Date", kind="mergesort").reset_index(drop=True)


def validate_raw_ohlcv(df: pd.DataFrame) -> dict[str, Any]:
    """Validate basic integrity of raw daily OHLCV data and return summary stats."""
    missing_cols = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required OHLCV columns: {missing_cols}")
    if df.empty:
        raise ValueError("OHLCV DataFrame is empty.")
    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Dates are not sorted in ascending order.")
    if df["Date"].duplicated().any():
        raise ValueError(f"Found {int(df['Date'].duplicated().sum())} duplicate dates in raw data.")

    null_counts = {col: int(df[col].isna().sum()) for col in REQUIRED_OHLCV_COLUMNS}
    if any(count > 0 for count in null_counts.values()):
        raise ValueError(f"Found null values in OHLCV columns: {null_counts}")

    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Found non-positive prices in OHLCV data.")
    if (df["Volume"] < 0).any():
        raise ValueError("Found negative volume in OHLCV data.")

    ohlc_valid = (
        (df["Low"] <= df["Open"])
        & (df["Low"] <= df["Close"])
        & (df["Open"] <= df["High"])
        & (df["Close"] <= df["High"])
    )
    if not ohlc_valid.all():
        invalid_dates = df.loc[~ohlc_valid, "Date"].tolist()[:5]
        raise ValueError(f"OHLC consistency check failed on dates (first 5): {invalid_dates}")

    return {
        "row_count": int(len(df)),
        "first_date": str(df["Date"].iloc[0]),
        "last_date": str(df["Date"].iloc[-1]),
        "columns": list(df.columns),
        "checks_passed": True,
    }


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clear_existing_raw() -> None:
    """Remove previously downloaded raw CSV and metadata files if they exist."""
    for _, csv_path in TARGETS:
        for path in (csv_path, csv_path.with_suffix(".metadata.json")):
            if path.exists():
                path.unlink()
                print(f"Removed existing file: {path}")


def download_ticker(ticker: str, output_path: Path, end_date: date) -> dict[str, Any]:
    """Download one ticker's daily OHLCV + corporate actions and save CSV + metadata."""
    end_exclusive = (end_date + timedelta(days=1)).isoformat()
    yf_params: dict[str, Any] = {
        "tickers": ticker,
        "start": START_DATE,
        "end": end_exclusive,
        "interval": "1d",
        "auto_adjust": False,
        "actions": True,
        "multi_level_index": False,
        "progress": False,
    }

    raw_df = yf.download(**yf_params)
    cleaned_df = normalize_raw_dataframe(raw_df)
    summary = validate_raw_ohlcv(cleaned_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    metadata_path = output_path.with_suffix(".metadata.json")
    metadata: dict[str, Any] = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "start_date_inclusive": START_DATE,
        "end_date_inclusive_requested": end_date.isoformat(),
        "end_date_exclusive_yfinance": end_exclusive,
        "yfinance_params": yf_params,
        "package_versions": {
            "yfinance": getattr(yf, "__version__", "unknown"),
            "pandas": getattr(pd, "__version__", "unknown"),
        },
        "csv_path": str(output_path),
        "csv_sha256": compute_sha256(output_path),
        **summary,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def download_all() -> None:
    """Download fresh raw CSVs and metadata for SPY and ^VIX."""
    today = date.today()
    for ticker, csv_path in TARGETS:
        meta = download_ticker(ticker, csv_path, end_date=today)
        print(
            f"Saved {ticker}: {csv_path} "
            f"({meta['row_count']} rows, {meta['first_date']} -> {meta['last_date']})"
        )


def main() -> None:
    clear_existing_raw()
    download_all()


if __name__ == "__main__":
    main()
