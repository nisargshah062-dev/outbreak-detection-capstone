"""
ingest.py  (real-data-first pipeline)

Collection priority:
  1. real_data_collector.py  — Google News RSS + TOI RSS (always works),
                               plus NewsAPI / Reddit / Google Trends if configured.
  2. generate_synthetic_data.py — fills any gaps (social stream, search trends)
                                   anchored to the same window (schema.WINDOW_DAYS).
  3. Merges real news over synthetic news where real data is available.
"""

import os
from pathlib import Path
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).parent))
from schema import RAW_COLUMNS
import storage
import generate_synthetic_data as synth
import real_data_collector as real_collector

RAW_SOURCE_DIR      = "data/raw_source"
RAW_PARTITIONED_DIR = "data/raw"


def _dedup_key(df: pd.DataFrame) -> pd.Series:
    """(date, location, first-80-chars-of-post) dedup key -- catches a
    genuine repeat (the same real article/post surfacing twice for the same
    city/day) without colliding unrelated rows that merely share boilerplate
    text.

    Post-text-only dedup (the previous behavior here) is unsafe for this
    project's SYNTHETIC social/news data specifically: generate_synthetic_data.py
    draws from a small fixed set of templates, so the exact same sentence is
    deliberately reused across many different (date, location) rows --
    23,125 synthetic social posts share only 654 unique post strings. Text-only
    dedup collapsed that down to ~739 total rows the first time a real social
    source (Mastodon) actually populated social_reddit.csv/social_mastodon.csv
    and triggered this merge path for the first time -- a >96% data loss bug,
    not a stylistic choice. Scoping the key to (date, location) as well fixes
    it while still catching true duplicates.
    """
    return (df["date"].astype(str) + "|" + df["location"].astype(str) + "|"
            + df["post"].astype(str).str[:80].str.strip())


def _merge_real_news(src: Path):
    """Merges all real news CSVs into news_raw.csv, overwriting synthetic news
    where real articles exist for the same (date, location).
    """
    real_files = (list(src.glob("news_google_rss.csv")) + list(src.glob("news_toi_rss.csv"))
                  + list(src.glob("news_newsapi.csv")) + list(src.glob("news_gdelt.csv")))
    if not real_files:
        return 0

    real_dfs = []
    for f in real_files:
        try:
            df = pd.read_csv(f)
            # Ensure required columns exist
            for col in ["post", "date", "location", "disease_keyword", "source", "is_relevant_label"]:
                if col not in df.columns:
                    df[col] = "" if col != "is_relevant_label" else 1
            real_dfs.append(df)
        except Exception:
            continue

    if not real_dfs:
        return 0

    real_news = pd.concat(real_dfs, ignore_index=True)

    # Load existing synthetic news
    synth_news_path = src / "news_raw.csv"
    if synth_news_path.exists():
        synth_news = pd.read_csv(synth_news_path)
        # Combine real + synthetic, prefer real articles (deduplicate on post title)
        combined = pd.concat([real_news, synth_news], ignore_index=True)
        combined["_key"] = _dedup_key(combined)
        combined = combined.drop_duplicates(subset="_key", keep="first").drop(columns="_key")
    else:
        combined = real_news

    combined.to_csv(synth_news_path, index=False)
    return len(real_news)


def _merge_real_social(src: Path):
    """Merges real social posts (Reddit if opted in, Mastodon by default)
    into social_raw.csv if available."""
    real_files = list(src.glob("social_reddit.csv")) + list(src.glob("social_mastodon.csv"))
    if not real_files:
        return 0

    real_dfs = [pd.read_csv(f) for f in real_files]
    real_df = pd.concat(real_dfs, ignore_index=True)

    social_path = src / "social_raw.csv"
    if social_path.exists():
        synth_social = pd.read_csv(social_path)
        combined = pd.concat([real_df, synth_social], ignore_index=True)
        combined["_key"] = _dedup_key(combined)
        combined = combined.drop_duplicates(subset="_key", keep="first").drop(columns="_key")
    else:
        combined = real_df

    combined.to_csv(social_path, index=False)
    return len(real_df)


def _use_real_trends(src: Path) -> bool:
    """Reports whether real search-interest data (Google Trends, or its
    collect_wikipedia_pageviews fallback) was collected -- WITHOUT
    overwriting search_trends.csv with it.

    This used to replace the synthetic search_index outright. That's a real
    bug, not a stylistic choice: search_index is deliberately engineered in
    generate_synthetic_data.py to correlate with the *synthetic* outbreak
    schedule the training labels are derived from. A real search-interest
    signal has no relationship to a synthetic label timeline, so swapping it
    in doesn't make search_index "more real" -- it makes it uncorrelated
    with the thing the model is being asked to predict. Confirmed by
    testing: the one time this path actually fired (Wikipedia Pageviews
    succeeding as a fallback), Trend-Only forecast AUC collapsed from 0.895
    to 0.601. Google Trends itself would hit the exact same wall the moment
    pytrends works from your machine -- it just never had before now.

    Real trend data is still collected and left on disk
    (search_trends_real.csv) -- same principled treatment as
    idsp_real_outbreaks.csv/who_flunet_real.csv: available for inspection or
    a deliberate future feature-engineering decision, not silently
    substituted into the training-critical synthetic pipeline.
    """
    real_trends = src / "search_trends_real.csv"
    return real_trends.exists() and real_trends.stat().st_size > 1000


# Per-source cache markers: each maps to the file that source writes.
# A source only re-runs if its own output file is missing (or
# refresh_real_data=True). This means GDELT, Mastodon, WHO FluNet, and
# data.gov.in each run independently instead of all-or-nothing -- adding a
# new source no longer silently skips it because google_news_rss.csv already
# exists from a prior run.
_SOURCE_MARKERS = {
    "google_news_rss": "news_google_rss.csv",
    "toi_rss":         "news_toi_rss.csv",
    "newsapi":         "news_newsapi.csv",
    "gdelt":           "news_gdelt.csv",
    "mastodon":        "social_mastodon.csv",
    "who_flunet":      "who_flunet_real.csv",
    "data_gov_in":     "dengue_yearly_real.csv",
    "wiki_pageviews":  "search_trends_real.csv",
}


def collect_raw(refresh_real_data: bool = False):
    src = Path(RAW_SOURCE_DIR)

    # ── Step 1: Generate synthetic baseline (social posts + search trends fallback) ──
    print(f"Generating {synth.N_DAYS}-day synthetic baseline (social stream + fallback trends)…")
    synth.main(out_dir=RAW_SOURCE_DIR)

    # ── Step 2: Collect real data (overlays on top of synthetic baseline) ───────────
    # Each source is cached independently: a source re-runs only if its own
    # output file is missing (or refresh_real_data=True). This means new
    # sources like GDELT or data.gov.in aren't silently skipped just because
    # google_news_rss.csv already exists from an earlier run.
    missing = [name for name, marker in _SOURCE_MARKERS.items()
               if not (src / marker).exists()]
    if refresh_real_data or missing:
        if refresh_real_data:
            print("\nCollecting REAL data from live sources (refresh forced)…")
        else:
            print(f"\nCollecting REAL data — missing outputs for: {', '.join(missing)}…")
        real_collector.run(
            newsapi_key=os.environ.get("NEWSAPI_KEY", "YOUR_NEWSAPI_KEY"),
            data_gov_in_api_key=os.environ.get("DATA_GOV_IN_KEY", "YOUR_DATA_GOV_IN_KEY"),
            out_dir=RAW_SOURCE_DIR,
        )
    else:
        cached = ", ".join(_SOURCE_MARKERS.values())
        print(f"\nAll real-data outputs already cached ({cached}).\n"
              "Set REFRESH_REAL_DATA=1 to force a live re-fetch.")

    # ── Step 3: Merge real data over synthetic where available ──────────────────────
    n_real_news   = _merge_real_news(src)
    n_real_social = _merge_real_social(src)
    trends_real   = _use_real_trends(src)

    print("\nData merge summary:")
    print(f"  News:         {n_real_news:,} real articles merged")
    print(f"  Social posts: {n_real_social:,} real posts merged")
    # search_trends_real.csv can come from either collect_google_trends or its
    # collect_wikipedia_pageviews fallback -- both write the same target file,
    # so this can't tell which one produced it, just that one of them did.
    print(f"  Search trends: SYNTHETIC (search_index used for training -- see "
          f"_use_real_trends' docstring for why); real data "
          f"{'also available in search_trends_real.csv' if trends_real else 'not collected'}")

    # ── Step 4: Load and concatenate all sources ─────────────────────────────────────
    social = pd.read_csv(src / "social_raw.csv")
    news   = pd.read_csv(src / "news_raw.csv")
    combined = pd.concat([social, news], ignore_index=True)

    # Ensure schema compliance
    for col in RAW_COLUMNS + ["is_relevant_label"]:
        if col not in combined.columns:
            combined[col] = 0 if col == "is_relevant_label" else ""

    return combined[RAW_COLUMNS + ["is_relevant_label"]]


def run():
    refresh_real_data = os.environ.get("REFRESH_REAL_DATA") == "1"
    df = collect_raw(refresh_real_data=refresh_real_data)

    # Write month-wise, city-wise partitions
    storage.write_partitioned(df, RAW_PARTITIONED_DIR)
    summary = storage.partition_summary(RAW_PARTITIONED_DIR)

    print(f"\nIngested {len(df):,} raw records from {df['source'].nunique()} sources "
          f"across {df['location'].nunique()} locations")
    print(f"Partition layout: {summary['locations']} cities × {summary['partitions']} monthly files "
          f"= {summary['records']:,} records on disk")
    print(f"Date range: {df['date'].min()} → {df['date'].max()}")

    # Print city × month breakdown
    if not summary["breakdown"].empty:
        print("\nCity × Month breakdown:")
        print(summary["breakdown"].pivot_table(
            index="city", columns="month", values="records", fill_value=0
        ).to_string())

    return df


if __name__ == "__main__":
    run()
