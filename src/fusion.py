"""
fusion.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import trend_features as tf

# 14-day early-warning horizon — standard for disease surveillance systems
HORIZON_DAYS = 14

# Pairwise distances between major Indian cities in km
DISTANCES = {
    ("Mumbai", "Delhi"): 1400.0,
    ("Mumbai", "Bengaluru"): 1000.0,
    ("Mumbai", "Chennai"): 1330.0,
    ("Mumbai", "Kolkata"): 1960.0,
    ("Delhi", "Bengaluru"): 2060.0,
    ("Delhi", "Chennai"): 2200.0,
    ("Delhi", "Kolkata"): 1460.0,
    ("Bengaluru", "Chennai"): 350.0,
    ("Bengaluru", "Kolkata"): 1870.0,
    ("Chennai", "Kolkata"): 1660.0,
}


def get_distance(loc1: str, loc2: str) -> float:
    if loc1 == loc2:
        return 0.0
    pair = tuple(sorted([loc1, loc2]))
    return DISTANCES.get(pair, 1200.0)


def add_spatial_features(df: pd.DataFrame, search_col="search_index") -> pd.DataFrame:
    """Computes a spatial lag feature: distance-weighted average search index of

    neighboring cities from the previous day (lag=1 to prevent leakage).
    """
    df = df.sort_values(["location", "date"]).copy()
    
    # Pivot to get date x location table of search_index
    pivot_search = df.pivot(index="date", columns="location", values=search_col)
    
    # Shift by 1 day to prevent temporal leakage
    shifted_search = pivot_search.shift(1).bfill().fillna(0)
    
    locations = pivot_search.columns
    spatial_data = {}
    for loc in locations:
        other_locs = [l for l in locations if l != loc]
        # Inverted distance weights (closer cities have higher influence)
        weights = np.array([1.0 / get_distance(loc, other) for other in other_locs])
        weights /= weights.sum()  # Normalize weights
        
        # Compute weighted sum
        spatial_series = (shifted_search[other_locs] * weights).sum(axis=1)
        spatial_data[loc] = spatial_series
        
    spatial_df = pd.DataFrame(spatial_data).reset_index().melt(
        id_vars="date", var_name="location", value_name="spatial_search_index"
    )
    df = df.merge(spatial_df, on=["date", "location"], how="left")
    return df


def build_daily_social_aggregates(cleaned_social: pd.DataFrame, date_col="date", location_col="location"):
    relevant = cleaned_social[cleaned_social.is_relevant == 1]
    agg = relevant.groupby([date_col, location_col]).agg(
        relevant_post_count=("post", "count"),
        unique_keyword_count=("disease_keyword", "nunique"),
        unique_source_count=("source", "nunique"),
        mean_relevance_score=("relevance_score", "mean"),
    ).reset_index()

    noise_counts = cleaned_social[cleaned_social.is_relevant == 0].groupby(
        [date_col, location_col]).size().reset_index(name="filtered_noise_count")
    agg = agg.merge(noise_counts, on=[date_col, location_col], how="outer")
    return agg


def build_daily_news_aggregates(cleaned_news: pd.DataFrame, date_col="date", location_col="location"):
    relevant = cleaned_news[cleaned_news.is_relevant == 1]
    agg = relevant.groupby([date_col, location_col]).agg(
        relevant_news_count=("post", "count"),
    ).reset_index()
    return agg


def make_early_warning_labels(outbreak_schedule: pd.DataFrame, dates: pd.DatetimeIndex,
                               locations, horizon=HORIZON_DAYS):
    """For every location-day, creates target labels:

        label_outbreak_within_14d = 1 if ANY outbreak onset falls within next horizon days, 0 otherwise
        label_outbreak_class = 0 (no outbreak), 1 (influenza outbreak), 2 (dengue outbreak)
        label_outbreak_active / label_outbreak_active_class = same shape, but "is an outbreak
            underway right now" (onset <= idx < onset+duration) instead of "starting soon". This
            nowcast label exists because news volume is generated as a *lagging* indicator (it
            rises after onset, see fusion.DISTANCES-adjacent build_location_series in
            generate_synthetic_data.py) while label_outbreak_within_14d is a forecast label that
            goes quiet once onset has passed -- News-Only features can't score well against the
            forecast label by construction, so the nowcast label gives news a target it can
            actually predict, for a fair ablation comparison.
    Also returns multi-disease onset maps for lead-time scoring.
    """
    n = len(dates)
    label_frames = []
    onset_map_flu = {}
    onset_map_dengue = {}
    onset_map_any = {}

    for location in locations:
        loc_obs = outbreak_schedule[outbreak_schedule.location == location]

        onsets_flu = loc_obs[loc_obs.disease_type == "influenza"]["onset"].values
        onsets_den = loc_obs[loc_obs.disease_type == "dengue"]["onset"].values

        onset_dates_flu = [dates[int(o)] for o in onsets_flu]
        onset_dates_den = [dates[int(o)] for o in onsets_den]

        onset_map_flu[location] = onset_dates_flu
        onset_map_dengue[location] = onset_dates_den
        onset_map_any[location] = sorted(onset_dates_flu + onset_dates_den)

        labels = np.zeros(n, dtype=int)
        labels_active = np.zeros(n, dtype=int)
        for idx in range(n):
            # Look ahead from current day idx to idx + horizon - 1
            active_obs = loc_obs[(loc_obs.onset >= idx) & (loc_obs.onset < idx + horizon)]
            if not active_obs.empty:
                closest_ob = active_obs.sort_values("onset").iloc[0]
                labels[idx] = 1 if closest_ob.disease_type == "influenza" else 2

            # Nowcast: is an outbreak actually underway on day idx (not just approaching)?
            currently_active = loc_obs[(loc_obs.onset <= idx) & (idx < loc_obs.onset + loc_obs.duration)]
            if not currently_active.empty:
                labels_active[idx] = 1 if currently_active.iloc[0].disease_type == "influenza" else 2

        label_frames.append(pd.DataFrame({
            "date": dates, "location": location,
            "label_outbreak_within_14d": (labels > 0).astype(int),
            "label_outbreak_class": labels,
            "label_outbreak_active": labels_active,
        }))
        
    onset_maps = {
        "influenza": onset_map_flu,
        "dengue": onset_map_dengue,
        "any": onset_map_any
    }
    return pd.concat(label_frames).reset_index(drop=True), onset_maps


# --- Disease Activity Index (DAI): a single composite modality signal ---

DAI_DEFAULT_WEIGHTS = {"search": 1 / 3, "social": 1 / 3, "news": 1 / 3}
_DAI_WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "outputs" / "dai_best_weights.json"


def _load_dai_weights():
    """Loads outputs/dai_best_weights.json (written by src/tune_dai_weights.py)
    if it exists, overriding the equal-weight default -- same override
    pattern already used for XGBoost's tuned hyperparameters
    (models._load_tuned_xgb_params). Falls back silently to equal weights
    if tune_dai_weights.py has never been run or the file is malformed."""
    if _DAI_WEIGHTS_PATH.exists():
        try:
            with open(_DAI_WEIGHTS_PATH) as f:
                data = json.load(f)
            w = data.get("weights", {})
            return {
                "search": w.get("search", DAI_DEFAULT_WEIGHTS["search"]),
                "social": w.get("social", DAI_DEFAULT_WEIGHTS["social"]),
                "news": w.get("news", DAI_DEFAULT_WEIGHTS["news"]),
            }
        except Exception:
            pass
    return dict(DAI_DEFAULT_WEIGHTS)


def compute_dai(df: pd.DataFrame, weights: dict = None) -> pd.Series:
    """Disease Activity Index: a single composite signal blending the three
    modality-level per-location rolling z-scores already computed earlier in
    build_fusion_table -- search_index_zscore, relevant_post_count_zscore,
    relevant_news_count_zscore. All three inputs are already leakage-safe
    (rolling stats with min_periods, computed independently per location, no
    future data), so this weighted combination introduces no new leakage
    surface.

    weights defaults to equal (1/3 each) unless outputs/dai_best_weights.json
    exists (see _load_dai_weights / src/tune_dai_weights.py's four
    optimizer-learned alternatives to that fixed default).
    """
    w = weights or _load_dai_weights()
    return (
        w["search"] * df["search_index_zscore"].fillna(0)
        + w["social"] * df["relevant_post_count_zscore"].fillna(0)
        + w["news"] * df["relevant_news_count_zscore"].fillna(0)
    )


def build_fusion_table(ground_truth, search_df, cleaned_social, cleaned_news,
                        outbreak_schedule, dates, locations):
    """Assembles the full location-day feature + label table used by the models."""
    social_agg = build_daily_social_aggregates(cleaned_social)
    news_agg = build_daily_news_aggregates(cleaned_news)
    labels, onset_maps = make_early_warning_labels(outbreak_schedule, dates, locations)

    # Inject spatial neighborhood features
    search_df = add_spatial_features(search_df)

    df = search_df.merge(social_agg, on=["date", "location"], how="left")
    df = df.merge(news_agg, on=["date", "location"], how="left")
    df = df.merge(ground_truth, on=["date", "location"], how="left")
    df = df.merge(labels, on=["date", "location"], how="left")

    fill_cols = ["relevant_post_count", "unique_keyword_count", "unique_source_count",
                 "mean_relevance_score", "filtered_noise_count", "relevant_news_count"]
    for c in fill_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0)

    # Give the social/news daily counts the same rolling z-score / EWMA-deviation /
    # rate-of-change treatment that search_index already gets (see add_spatial_features
    # above and trend_features.py). Before this change, relevant_post_count and
    # relevant_news_count were raw daily counts with no history-aware signal -- that's
    # most of why the ablation study showed News-Only AUC ~0.48 (worse than a coin
    # flip) and Social-Only AUC ~0.65, while Trend-Only (which already had these
    # derived features) hit 0.88. A raw count of 5 posts means something different
    # in a city with a quiet baseline vs. a city that's always chatty; a z-score /
    # EWMA deviation normalizes for that per location, same as it does for search.
    df = tf.add_trend_features(df, "relevant_post_count", group_col="location")
    df = tf.add_trend_features(df, "relevant_news_count", group_col="location")

    # Disease Activity Index: composite of the three modality z-scores just
    # computed above, then given the same rolling treatment they got --
    # dai_zscore/dai_ewma_dev/dai_roc7 capture whether *today's* composite
    # signal is anomalous relative to this location's own recent DAI history,
    # same idea as search_index_zscore etc., just one level up.
    df["dai"] = compute_dai(df)
    df = tf.add_trend_features(df, "dai", group_col="location")

    df = df.sort_values(["location", "date"]).reset_index(drop=True)
    return df, onset_maps
