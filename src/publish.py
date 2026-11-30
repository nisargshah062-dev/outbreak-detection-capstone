"""
publish.py
"""

import json
from pathlib import Path
import pandas as pd
from datetime import datetime

def status_from_probability(probability: float, corroborated: bool, disease_class: int) -> str:
    """Classifies the alert status, incorporating multi-disease class names."""
    disease_name = "Influenza-like" if disease_class == 1 else "Dengue-like" if disease_class == 2 else "Unknown"
    
    if probability >= 0.6:
        status_base = f"Alert ({disease_name})"
        return f"{status_base} - Confirmed" if corroborated else status_base
    elif probability >= 0.3:
        return f"Watch ({disease_name})"
    return "Monitoring"


def top_keyword_per_location_day(cleaned_social: pd.DataFrame, date_col="date", location_col="location"):
    relevant = cleaned_social[cleaned_social.is_relevant == 1]
    if relevant.empty:
        return pd.DataFrame(columns=[date_col, location_col, "top_disease_keyword"])
    counts = relevant.groupby([date_col, location_col, "disease_keyword"]).size().reset_index(name="n")
    idx = counts.groupby([date_col, location_col])["n"].idxmax()
    top = counts.loc[idx, [date_col, location_col, "disease_keyword"]].rename(
        columns={"disease_keyword": "top_disease_keyword"})
    return top


def push_alert_notifications(alerts_df: pd.DataFrame, log_filepath="outputs/alert_notifications.jsonl"):
    """Engineering Productization: push high-probability alerts to a notification log

    mocking a Slack webhook or email alerting system.
    """
    if len(alerts_df) == 0:
        return
    
    log_file = Path(log_filepath)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Only push new high-probability alerts (Watch or Alert levels)
    new_alerts = alerts_df[alerts_df["probability"] >= 0.5]
    if len(new_alerts) == 0:
        return
        
    print(f"\n>>> Triggering Webhook: Pushing {len(new_alerts)} alerts to Slack/Email channels...")
    
    with open(log_file, "a") as f:
        for _, row in new_alerts.iterrows():
            payload = {
                "notification_id": f"evt_{row['location']}_{row['date'].strftime('%Y%m%d')}",
                "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "channel": "#public-health-alerts",
                "message": f"🚨 EARLY WARNING: High outbreak probability of {row['top_disease_keyword']} "
                           f"detected in {row['location']} on {row['date'].strftime('%Y-%m-%d')}. "
                           f"Probability: {row['probability']:.1%}, Status: {row['status']}.",
                "metadata": {
                    "location": row["location"],
                    "date": row["date"].strftime("%Y-%m-%d"),
                    "top_keyword": row["top_disease_keyword"],
                    "probability": float(row["probability"]),
                    "status": row["status"],
                    "corroborated": bool(row["corroborated"]),
                    "news_count": int(row.get("relevant_news_count", 0)),
                    "social_count": int(row.get("relevant_post_count", 0))
                }
            }
            f.write(json.dumps(payload) + "\n")
            print(f"  [SENT] Outbreak Alert -> {row['location']} ({row['status']}) - Prob: {row['probability']:.2f}")


def build_published_report(scored_df: pd.DataFrame, cleaned_social: pd.DataFrame,
                             credible_sources, proba_col="probability", date_col="date",
                             location_col="location", alert_threshold=0.3):
    """Combines scored probabilities, disease classification, and corroboration checks

    into a final publishable report.
    """
    import validation

    top_kw = top_keyword_per_location_day(cleaned_social, date_col, location_col)
    report = scored_df.merge(top_kw, on=[date_col, location_col], how="left")

    # Fall back to the model's disease-class preference (scored_df["likely_disease_class"]
    # -- which of influenza/dengue it favors, independent of pred_class's much higher
    # optimal-threshold gate, see stage_6_publish's comment) instead of a bare "none"
    # string when there's no social-media keyword for this (location, date). That's
    # the common case, not a rare one -- daily social volume per city is small, so
    # most non-outbreak days have zero relevant posts. Only applied to alert-worthy
    # rows (probability >= alert_threshold) -- below that, "none" is the honest
    # answer, there's no real signal to name a disease for. A bare "none" on
    # alert-worthy rows discarded information the model already had, and could show
    # up right next to a contradictory "Alert (Influenza-like)" status -- each field
    # was individually "correct" for its own narrow definition, but together they
    # looked broken.
    disease_class_names = {1: "influenza", 2: "dengue"}
    is_alert_worthy = report[proba_col] >= alert_threshold
    fallback_keyword = report["likely_disease_class"].map(disease_class_names).where(is_alert_worthy, "none")
    report["top_disease_keyword"] = report["top_disease_keyword"].fillna(fallback_keyword)

    alerts = report[report[proba_col] >= alert_threshold].copy()
    if len(alerts) > 0:
        alerts = validation.corroboration_check(alerts, credible_sources, date_col, location_col)
    else:
        alerts["corroborated"] = []

    # Apply status mappings using likely_disease_class (not pred_class) for the same
    # reason as above -- pred_class's gate means it's 0 for the vast majority of
    # alert-worthy rows, which produced "Alert (Unknown)" far more often than it
    # should have.
    alerts["status"] = alerts.apply(
        lambda r: status_from_probability(r[proba_col], r.get("corroborated", False), int(r.get("likely_disease_class", 0))), axis=1)

    report = report.merge(
        alerts[[date_col, location_col, "corroborated", "status"]],
        on=[date_col, location_col], how="left",
    )
    report["status"] = report["status"].fillna("Monitoring")
    report["corroborated"] = report["corroborated"].fillna(False)

    cols = [location_col, date_col, "top_disease_keyword", proba_col, "status", "corroborated"]
    extra = [c for c in ["relevant_post_count", "relevant_news_count", "search_index_zscore", "filtered_noise_count"]
             if c in report.columns]
    
    # Store both disease-class columns in the final report -- pred_class (threshold-
    # gated, matches Stage 4's confusion-matrix evaluation) and likely_disease_class
    # (ungated, what actually drives status/top_disease_keyword above) are genuinely
    # different quantities, both worth keeping visible rather than only exposing one.
    for col in ["pred_class", "likely_disease_class"]:
        if col in report.columns:
            cols.append(col)

    ordered = report[cols + extra].sort_values([location_col, date_col])
    
    # Push alerts to notification logs
    push_alert_notifications(alerts)
    
    return ordered, alerts.sort_values(proba_col, ascending=False)
