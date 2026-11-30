"""
validation.py

STAGE 4: "compare that data with credible sources like government records,
trusted news channels, etc."

Two checks, both computed WITHOUT ever feeding credible-source data into the
model as a feature (that would be leakage -- the whole point is these are
independent, slower-arriving confirmations of what the faster signals
already suggested):

  1. Correlation check: does the cleaned relevant-post signal actually track
     the government's weekly confirmed case bulletin, and at what lag? This
     tells you whether your leading indicator is measuring something real,
     not just noise that happens to trend.

  2. Corroboration check: for each model alert, was there a trusted-news
     confirmation within a reasonable follow-up window? An alert that's
     never corroborated by any credible source is still worth watching, but
     should be published with lower confidence than one that lines up with
     an official confirmation.
"""

import numpy as np
import pandas as pd


def weekly_aggregate(df: pd.DataFrame, date_col="date", location_col="location", value_col="relevant_post_count"):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df["week"] = df[date_col].dt.to_period("W").apply(lambda p: p.start_time)
    return df.groupby(["week", location_col])[value_col].sum().reset_index()


def correlation_with_bulletins(fusion_df: pd.DataFrame, credible_sources: pd.DataFrame,
                                value_col="relevant_post_count", max_lag_weeks=4):
    """For each location, cross-correlates the weekly cleaned-signal total
    against the government bulletin's weekly_confirmed_cases at lags 0..max_lag_weeks
    (signal is expected to LEAD, so we shift the signal backward in time i.e.
    compare week t's signal to week t+lag's bulletin). Returns the best lag
    and correlation per location, plus an overall summary.
    """
    bulletins = credible_sources[credible_sources.source == "government_bulletin"].copy()
    bulletins["date"] = pd.to_datetime(bulletins["date"])
    bulletins["week"] = bulletins["date"].dt.to_period("W").apply(lambda p: p.start_time)
    bulletins = bulletins.groupby(["week", "location"])["value"].sum().reset_index(name="official_weekly")

    signal_weekly = weekly_aggregate(fusion_df, value_col=value_col)

    results = []
    for location in signal_weekly.location.unique():
        sig = signal_weekly[signal_weekly.location == location].set_index("week")["relevant_post_count"] \
            if value_col == "relevant_post_count" else signal_weekly[signal_weekly.location == location].set_index("week")[value_col]
        off = bulletins[bulletins.location == location].set_index("week")["official_weekly"]
        merged = pd.concat([sig, off], axis=1, join="inner").fillna(0)
        if len(merged) < 5:
            continue

        best_lag, best_corr = 0, -np.inf
        for lag in range(0, max_lag_weeks + 1):
            shifted_official = merged["official_weekly"].shift(-lag)
            valid = shifted_official.notna()
            if valid.sum() < 5:
                continue
            corr = np.corrcoef(merged.loc[valid, merged.columns[0]], shifted_official[valid])[0, 1]
            if np.isnan(corr):
                continue
            if corr > best_corr:
                best_corr, best_lag = corr, lag
        results.append(dict(location=location, best_lag_weeks=best_lag, correlation=round(best_corr, 3)))

    result_df = pd.DataFrame(results)
    summary = dict(
        mean_correlation=float(result_df["correlation"].mean()) if len(result_df) else float("nan"),
        mean_lead_lag_weeks=float(result_df["best_lag_weeks"].mean()) if len(result_df) else float("nan"),
    )
    return result_df, summary


def corroboration_check(alerts_df: pd.DataFrame, credible_sources: pd.DataFrame,
                         date_col="date", location_col="location", follow_up_days=14):
    """For each alert (a row where the model flagged elevated risk), checks
    whether a trusted_news_confirmed record exists for that location within
    `follow_up_days` after the alert date. Returns alerts_df with a new
    `corroborated` boolean column."""
    confirmations = credible_sources[credible_sources.source == "trusted_news_confirmed"].copy()
    confirmations[date_col] = pd.to_datetime(confirmations[date_col])

    alerts_df = alerts_df.copy()
    alerts_df[date_col] = pd.to_datetime(alerts_df[date_col])
    corroborated = []
    for _, row in alerts_df.iterrows():
        loc_confirms = confirmations[confirmations[location_col] == row[location_col]]
        window_hit = loc_confirms[
            (loc_confirms[date_col] >= row[date_col]) &
            (loc_confirms[date_col] <= row[date_col] + pd.Timedelta(days=follow_up_days))
        ]
        corroborated.append(len(window_hit) > 0)
    alerts_df["corroborated"] = corroborated
    return alerts_df


def real_world_corroboration(alerts_df: pd.DataFrame, real_events_df: pd.DataFrame,
                              date_col="date", location_col="location", follow_up_days=21):
    """Cross-checks each published model alert against REAL government/WHO
    outbreak reports for the same city, within a follow-up window.

    Unlike corroboration_check() above -- which runs against the simulated
    `credible_sources.csv` -- this uses genuine reported outbreak events.
    `real_events_df` can combine multiple real sources concatenated together
    (main.py combines data/raw_source/idsp_real_outbreaks.csv -- India IDSP
    government bulletins -- with who_flunet_real.csv -- WHO FluNet weekly
    influenza surveillance -- when both are present; include a `real_source`
    column identifying which source each row came from if you want that
    broken out in the summary). A True here means a real, independently-
    reported outbreak in that city was on record within `follow_up_days` of
    the model's alert -- not a simulated stand-in.

    Caveat worth keeping in the report: this real data is sparse (event- or
    week-based rather than daily, and doesn't cover every city/date the
    model scores) and WHO FluNet specifically is national-level broadcast to
    every tracked city (see collect_who_flunet's docstring), not true
    per-city surveillance. A low corroboration rate here means "not yet
    confirmed in the sample we pulled," not "the model is wrong" -- treat
    this as a directional sanity check on top of the synthetic-label
    metrics, not a replacement for them.
    """
    real = real_events_df.copy()
    real[date_col] = pd.to_datetime(real[date_col])
    has_source_col = "real_source" in real.columns

    alerts_df = alerts_df.copy()
    alerts_df[date_col] = pd.to_datetime(alerts_df[date_col])

    corroborated, matched_disease, matched_source = [], [], []
    for _, row in alerts_df.iterrows():
        loc_events = real[real[location_col] == row[location_col]]
        window_hit = loc_events[
            (loc_events[date_col] >= row[date_col]) &
            (loc_events[date_col] <= row[date_col] + pd.Timedelta(days=follow_up_days))
        ]
        corroborated.append(len(window_hit) > 0)
        matched_disease.append(
            ", ".join(sorted(window_hit["disease"].unique())) if len(window_hit) else ""
        )
        if has_source_col:
            matched_source.append(
                ", ".join(sorted(window_hit["real_source"].unique())) if len(window_hit) else ""
            )

    alerts_df["idsp_real_corroborated"] = corroborated
    alerts_df["idsp_real_matched_disease"] = matched_disease
    if has_source_col:
        alerts_df["idsp_real_matched_source"] = matched_source

    summary = dict(
        n_alerts=len(alerts_df),
        n_corroborated=int(sum(corroborated)),
        corroboration_rate=float(np.mean(corroborated)) if len(corroborated) else float("nan"),
        n_real_events_available=len(real),
        cities_with_real_events=sorted(real[location_col].unique().tolist()) if len(real) else [],
    )
    if has_source_col:
        summary["real_events_by_source"] = real["real_source"].value_counts().to_dict()
    return alerts_df, summary
