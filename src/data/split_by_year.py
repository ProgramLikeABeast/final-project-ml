"""Split raw daily SPY and ^VIX CSVs into per-year files under data/processed/{train,val,test}/."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("data/processed")
TARGETS = (
    (Path("data/raw/spy_daily_raw.csv"), "spy_daily"),
    (Path("data/raw/vix_daily_raw.csv"), "vix_daily"),
)
SPLIT_YEAR_RANGES: dict[str, tuple[int, int]] = {
    "train": (2016, 2022),
    "val": (2023, 2024),
    "test": (2025, 2026),
}


def resolve_split_for_year(year: int) -> str:
    """Return the split folder ('train', 'val', or 'test') for a given year."""
    for split_name, (start_year, end_year) in SPLIT_YEAR_RANGES.items():
        if start_year <= year <= end_year:
            return split_name
    raise ValueError(f"Year {year} does not fall into any configured split: {SPLIT_YEAR_RANGES}")


def clear_existing_processed() -> None:
    """Remove previously split yearly CSVs under data/processed/{train,val,test}/ if present."""
    for split_name in SPLIT_YEAR_RANGES:
        split_dir = PROCESSED_DIR / split_name
        if not split_dir.is_dir():
            continue
        for _, prefix in TARGETS:
            for path in sorted(split_dir.glob(f"{prefix}_*.csv")):
                path.unlink()


def split_csv_by_year(raw_csv_path: Path, prefix: str) -> list[tuple[str, int, Path, int]]:
    """Read one raw CSV and write per-year CSVs into train/val/test folders."""
    if not raw_csv_path.is_file():
        raise FileNotFoundError(f"Raw CSV not found: {raw_csv_path}")

    df = pd.read_csv(raw_csv_path)
    if "Date" not in df.columns:
        raise ValueError(f"Expected 'Date' column in {raw_csv_path}, got {list(df.columns)}")

    df = df.assign(_year=pd.to_datetime(df["Date"]).dt.year).sort_values("Date", kind="mergesort")

    for split_name in SPLIT_YEAR_RANGES:
        (PROCESSED_DIR / split_name).mkdir(parents=True, exist_ok=True)

    written: list[tuple[str, int, Path, int]] = []
    for year, group in df.groupby("_year", sort=True):
        year_int = int(year)
        split_name = resolve_split_for_year(year_int)
        out_path = PROCESSED_DIR / split_name / f"{prefix}_{year_int}.csv"
        group.drop(columns=["_year"]).to_csv(out_path, index=False)
        written.append((split_name, year_int, out_path, len(group)))
    return written


def split_all() -> None:
    """Split both SPY and VIX raw CSVs into yearly files."""
    for raw_csv_path, prefix in TARGETS:
        written = split_csv_by_year(raw_csv_path, prefix)
        total_rows = sum(rows for _, _, _, rows in written)
        print(f"Split {raw_csv_path} ({total_rows} rows) into {len(written)} yearly CSVs:")
        for split_name, year, path, rows in written:
            print(f"  [{split_name}] {year}: {path} ({rows} rows)")


def main() -> None:
    clear_existing_processed()
    split_all()


if __name__ == "__main__":
    main()
