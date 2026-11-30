"""
storage.py  (updated: month-wise + city-wise partitioning)

Partition scheme:
    data/raw/<location>/<YYYY-MM>.csv       -- raw records, grouped by city and month
    data/cleaned/<location>/<YYYY-MM>.csv   -- after noise filtering

Why month-wise?
  - For a 365-day window, day-level files (365 × 5 cities = 1,825 tiny CSVs)
    create excessive I/O overhead. Month-level files (12 × 5 = 60 files) are
    far more manageable while still supporting per-city, per-month analysis.
  - Mirrors real data-lake layouts (e.g., Hive-style s3://bucket/city=Mumbai/month=2025-08/).
  - Allows direct monthly trend analysis without assembling the full timeline.
"""

from pathlib import Path
import pandas as pd


def _month_str(date) -> str:
    """Return YYYY-MM string from any date-like value."""
    return pd.to_datetime(date).strftime("%Y-%m")


def write_partitioned(df: pd.DataFrame, base_dir: str,
                      location_col: str = "location", date_col: str = "date") -> int:
    """Splits df by (location, month) and writes each group to its own CSV
    partition file, appending if the partition already exists.

    Directory structure:  <base_dir>/<location>/<YYYY-MM>.csv
    """
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["_month"] = df[date_col].apply(_month_str)

    n_written = 0
    for (location, month), group in df.groupby([location_col, "_month"]):
        group = group.drop(columns=["_month"])
        loc_dir = base / str(location)
        loc_dir.mkdir(parents=True, exist_ok=True)
        path = loc_dir / f"{month}.csv"
        if path.exists():
            existing = pd.read_csv(path)
            group = pd.concat([existing, group], ignore_index=True).drop_duplicates()
        group.to_csv(path, index=False)
        n_written += len(group)

    return n_written


def partition_summary(base_dir: str) -> dict:
    """Sanity-check summary: locations, month-partitions, records, and a
    city × month breakdown table.
    """
    base = Path(base_dir)
    if not base.exists():
        return dict(locations=0, partitions=0, records=0, breakdown=pd.DataFrame())

    locations = sorted(d for d in base.iterdir() if d.is_dir())
    partitions = list(base.glob("*/*.csv"))
    records = sum(len(pd.read_csv(p)) for p in partitions) if partitions else 0

    # Build a city × month breakdown
    rows = []
    for loc_dir in locations:
        for f in sorted(loc_dir.glob("*.csv")):
            n = len(pd.read_csv(f))
            rows.append({"city": loc_dir.name, "month": f.stem, "records": n})
    breakdown = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["city", "month", "records"])

    return dict(
        locations=len(locations),
        partitions=len(partitions),
        records=records,
        breakdown=breakdown,
    )
