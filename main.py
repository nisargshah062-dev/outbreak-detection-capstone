"""
main.py
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))

import ingest
import storage
import noise_filter as nf
import trend_features as tf
import fusion as fus
import models as mdl
import evaluate as ev
import validation as val
import publish as pub

OUT_DIR = Path("outputs")
PLOT_DIR = OUT_DIR / "plots"

RAW_DIR = "data/raw"
CLEANED_DIR = "data/cleaned"
RAW_SOURCE_DIR = "data/raw_source"

SOCIAL_SOURCES = {"twitter", "reddit", "instagram"}
NEWS_SOURCES = {"news_api", "gdelt"}


def stage_1_collect_and_store():
    print("=" * 70)
    print("STAGE 1: Collect raw data -> store day-wise, grouped by location")
    print("=" * 70)
    raw_df = ingest.run()
    return raw_df


def stage_2_clean_noise(raw_df):
    print("\n" + "=" * 70)
    print("STAGE 2: Clean noise (idiom rules + BERT/TF-IDF classifier)")
    print("=" * 70)
    raw_df["date"] = pd.to_datetime(raw_df["date"])
    social = raw_df[raw_df.source.isin(SOCIAL_SOURCES)].copy()
    news = raw_df[raw_df.source.isin(NEWS_SOURCES)].copy()

    # Split for noise filter fitting (we train the filter on the first 70% of days)
    cutoff = social["date"].quantile(0.7)
    social_train = social[social["date"] < cutoff].copy()
    social_test = social[social["date"] >= cutoff].copy()

    # TF-IDF filter (fast baseline) and BERT filter (transformer)
    print("Fitting social noise filter...")
    social_filter = nf.NoiseFilter(method="tfidf").fit(social_train["post"], social_train["is_relevant_label"])
    report, _ = nf.evaluate_noise_filter(social_filter, social_test)
    print("Social noise filter (TF-IDF) -- held-out performance:")
    print(f"  precision: {report['weighted avg']['precision']:.3f}  "
          f"recall: {report['weighted avg']['recall']:.3f}  "
          f"f1: {report['weighted avg']['f1-score']:.3f}")

    news_train = news[news["date"] < cutoff].copy()
    news_test = news[news["date"] >= cutoff].copy()
    print("Fitting news noise filter...")
    news_filter = nf.NoiseFilter(method="tfidf").fit(news_train["post"], news_train["is_relevant_label"])
    news_report, _ = nf.evaluate_noise_filter(news_filter, news_test)
    print("News noise filter -- held-out performance:")
    print(f"  precision: {news_report['weighted avg']['precision']:.3f}  "
          f"recall: {news_report['weighted avg']['recall']:.3f}  "
          f"f1: {news_report['weighted avg']['f1-score']:.3f}")

    cleaned_social = social_filter.clean_dataframe(social)
    cleaned_news = news_filter.clean_dataframe(news)

    n_filtered_social = (cleaned_social["is_relevant"] == 0).sum()
    n_filtered_news = (cleaned_news["is_relevant"] == 0).sum()
    print(f"\nFiltered out {n_filtered_social}/{len(cleaned_social)} social posts as noise "
          f"({n_filtered_social/len(cleaned_social):.1%})")
    print(f"Filtered out {n_filtered_news}/{len(cleaned_news)} news articles as noise "
          f"({n_filtered_news/len(cleaned_news):.1%})")

    storage.write_partitioned(cleaned_social, f"{CLEANED_DIR}/social")
    storage.write_partitioned(cleaned_news, f"{CLEANED_DIR}/news")
    return cleaned_social, cleaned_news


def stage_3_feature_engineering(cleaned_social, cleaned_news):
    print("\n" + "=" * 70)
    print("STAGE 3: Feature engineering (spatial-temporal & target labels)")
    print("=" * 70)
    src = Path(RAW_SOURCE_DIR)
    ground_truth = pd.read_csv(src / "ground_truth.csv", parse_dates=["date"])
    search = pd.read_csv(src / "search_trends.csv", parse_dates=["date"])
    schedule = pd.read_csv(src / "outbreak_schedule.csv")
    credible_sources = pd.read_csv(src / "credible_sources.csv", parse_dates=["date"])

    locations = sorted(ground_truth["location"].unique())
    dates = pd.DatetimeIndex(sorted(ground_truth["date"].unique()))

    # Add rolling z-score / rate-of-change trend features
    search = tf.add_trend_features(search, "search_index", group_col="location")

    fusion_df, onset_maps = fus.build_fusion_table(
        ground_truth, search, cleaned_social, cleaned_news, schedule, dates, locations,
    )
    print(f"Fusion table shape: {fusion_df.shape}")
    print(f"Positive label rate (any outbreak within 14 days): {fusion_df['label_outbreak_within_14d'].mean():.3f}")
    print(f"Influenza outbreak days: {(fusion_df['label_outbreak_class'] == 1).sum()}")
    print(f"Dengue outbreak days: {(fusion_df['label_outbreak_class'] == 2).sum()}")
    print(f"Positive label rate (outbreak currently active/nowcast): "
          f"{(fusion_df['label_outbreak_active'] > 0).mean():.3f}")
    return fusion_df, onset_maps, credible_sources, locations


def stage_4_train_evaluate_cv(fusion_df, onset_maps):
    print("\n" + "=" * 70)
    print("STAGE 4: Group K-Fold Cross-Validation & Threshold Tuning")
    print("=" * 70)
    
    models_dict = {
        "baseline_trend_only": mdl.BaselineTrendDetector,
        "late_fusion": mdl.LateFusionModel,
        "early_fusion": mdl.EarlyFusionModel,
        "transformer_fusion": mdl.MultimodalTransformerFusion,
        "xgboost_fusion": mdl.XGBoostFusionModel,
        "gru_fusion": mdl.GRUFusionModel,
        "spatiotemporal_gnn": mdl.SpatioTemporalGNN,
        "random_forest_fusion": mdl.RandomForestFusionModel,
        "catboost_fusion": mdl.CatBoostFusionModel,
        "lightgbm_fusion": mdl.LightGBMFusionModel,
        "ensemble_late_xgb": mdl.EnsembleFusionModel,
        "stacked_ensemble": mdl.StackedEnsembleModel,
        "dai_xgboost": mdl.DAIXGBoostModel,
    }
    
    # 1. Run logo CV to get Out-of-Fold predictions
    print("Running 5-fold cross-validation (grouped by location)...")
    oof_preds, timings = ev.run_group_kfold_cv(fusion_df, models_dict, label_col="label_outbreak_class")
    computational_table = ev.computational_analysis_table(timings)
    
    # 2. Extract probability of ANY outbreak (1 - probability of None)
    oof_probas_any = {name: 1.0 - preds[:, 0] for name, preds in oof_preds.items()}
    y_true_binary = (fusion_df["label_outbreak_within_14d"].values > 0).astype(int)
    
    # 3. Optimize thresholds per model
    optimal_thresholds = {}
    print("\nOptimizing decision thresholds based on Precision-Recall curves:")
    for name, probas_any in oof_probas_any.items():
        threshold, f1_val = ev.get_optimal_threshold(y_true_binary, probas_any)
        optimal_thresholds[name] = threshold
        print(f"  {name:22} -> Optimal Threshold: {threshold:.3f} (Max F1: {f1_val:.3f})")
        
    # 4. Compute classification metrics + bootstrap CIs
    results = {}
    for name, probas_any in oof_probas_any.items():
        results[name] = ev.classification_metrics(
            y_true_binary, probas_any, threshold=optimal_thresholds[name], n_resamples=100
        )
        
    metrics_table = pd.DataFrame(results).T
    print("\nClassification metrics (Out-of-Fold, optimized thresholds):")
    print(metrics_table[["precision", "recall", "f1", "auc"]].round(3))
    
    # 5. Save PR Curves & Confusion Matrices
    PLOT_DIR.mkdir(exist_ok=True, parents=True)
    ev.plot_precision_recall_curves(y_true_binary, oof_probas_any, PLOT_DIR / "precision_recall_curves.png")
    
    # Compute predicted classes
    pred_classes = {}
    for name, preds in oof_preds.items():
        # predicted class is argmax, except we apply optimized threshold to class 0
        p_any = 1.0 - preds[:, 0]
        y_pred = np.zeros(len(preds), dtype=int)
        for i in range(len(preds)):
            if p_any[i] >= optimal_thresholds[name]:
                # pick disease class with higher score (class 1 vs class 2)
                y_pred[i] = 1 if preds[i, 1] >= preds[i, 2] else 2
        pred_classes[name] = y_pred
        
        # Save confusion matrix
        ev.save_confusion_matrix_plot(
            fusion_df["label_outbreak_class"].values, y_pred, name, PLOT_DIR / f"confusion_matrix_{name}.png"
        )
        
    print(f"\nSaved PR curves and confusion matrices to {PLOT_DIR.resolve()}")

    # 6. Calibration: are predicted probabilities actually reliable? A 0.9-probability
    # alert should mean something more urgent than a 0.5 one, not just a higher rank --
    # matters for healthcare deployment specifically (see ev.expected_calibration_error's
    # docstring). Brier score + ECE per model, plus a combined reliability diagram.
    calibration_table = ev.calibration_report(y_true_binary, oof_probas_any)
    print("\nCalibration (Brier score, expected calibration error -- lower is better):")
    print(calibration_table.round(4))
    ev.plot_calibration_curves(y_true_binary, oof_probas_any, PLOT_DIR / "calibration_curves.png")

    # Train full models on the full dataset for interpretability (SHAP/LIME need one
    # concrete fitted model to explain, not five different per-fold ones).
    full_early_fusion = mdl.EarlyFusionModel().fit(fusion_df, fusion_df["label_outbreak_class"].values)
    full_dai_xgboost = mdl.DAIXGBoostModel().fit(fusion_df, fusion_df["label_outbreak_class"].values)

    return (oof_preds, oof_probas_any, pred_classes, optimal_thresholds, metrics_table,
            full_early_fusion, calibration_table, full_dai_xgboost, computational_table)


# Curated subset for temporal CV (see run_temporal_cv): a second full CV loop stacked
# on top of an already-large dataset, so we don't run all 13 models through it --
# simple baseline, two strong classical GBMs, the bagged baseline, the best ensemble,
# and the proposed model. Same "13 models is too many for one table" reasoning
# already applied to the paper-readiness suggestions in the README.
TEMPORAL_CV_MODELS = {
    "baseline_trend_only": mdl.BaselineTrendDetector,
    "xgboost_fusion": mdl.XGBoostFusionModel,
    "catboost_fusion": mdl.CatBoostFusionModel,
    "random_forest_fusion": mdl.RandomForestFusionModel,
    "ensemble_late_xgb": mdl.EnsembleFusionModel,
    "dai_xgboost": mdl.DAIXGBoostModel,
}


def stage_4b_temporal_cv(fusion_df):
    print("\n" + "=" * 70)
    print("STAGE 4b: Walk-forward temporal CV (does this predict the future?)")
    print("=" * 70)
    temporal_results = ev.run_temporal_cv(fusion_df, TEMPORAL_CV_MODELS, label_col="label_outbreak_class")
    print(temporal_results[temporal_results["fold"] == "mean"]
          [["model", "precision", "recall", "f1", "auc"]].round(3).to_string(index=False))
    return temporal_results


def stage_5_validate(fusion_df, credible_sources, oof_probas_any, optimal_thresholds, onset_maps):
    print("\n" + "=" * 70)
    print("STAGE 5: Compare signals and compute outbreak detection lead times")
    print("=" * 70)
    
    corr_df, corr_summary = val.correlation_with_bulletins(fusion_df, credible_sources)
    print("Correlation between cleaned relevant-post signal and government bulletins, per location:")
    print(corr_df)
    print(f"\nMean correlation: {corr_summary['mean_correlation']:.3f}  "
          f"Mean best lag: {corr_summary['mean_lead_lag_weeks']:.1f} weeks")
          
    lead_summaries = {}
    for name, probas_any in oof_probas_any.items():
        # Attach probas to temporary dataframe for lead time evaluator
        temp_df = fusion_df[["date", "location"]].copy()
        temp_df["proba_any"] = probas_any
        
        lead_df, summary = ev.lead_time_and_false_alarms(
            temp_df, "proba_any", onset_maps["any"], threshold=optimal_thresholds[name]
        )
        lead_summaries[name] = summary
        print(f"\n{name} Outbreak Detection (threshold={optimal_thresholds[name]:.2f}):")
        print(f"  Outbreaks: {summary['n_outbreaks']}  Detected: {summary['n_detected']}  "
              f"Mean Lead Time: {summary.get('mean_lead_time_days', float('nan')):.1f} days  "
              f"False Alarm Rate: {summary['false_alarm_rate']:.1%}")
              
    return corr_df, corr_summary, lead_summaries


def stage_6_publish(fusion_df, oof_probas_any, pred_classes, oof_preds, cleaned_social, credible_sources, default_model="transformer_fusion"):
    print("\n" + "=" * 70)
    print("STAGE 6: Publish outbreak probability report")
    print("=" * 70)

    scored = fusion_df.copy()
    scored["probability"] = oof_probas_any[default_model]
    scored["pred_class"] = pred_classes[default_model]

    # pred_class is gated by this model's F1-optimal threshold (get_optimal_threshold),
    # which can be pathologically high for some models -- transformer_fusion's is 0.926
    # in a recent run, meaning pred_class stays 0 almost everywhere even for rows well
    # past the publishing alert_threshold (0.3). That's fine for pred_class's original
    # purpose (confusion-matrix evaluation in Stage 4), but using it to label WHICH
    # disease an alert is about produced "Alert (Unknown)" for the vast majority of
    # real alerts, and fed the same "no signal" default into top_disease_keyword's
    # fallback below. likely_disease_class answers a different, ungated question --
    # "if this is an outbreak, which of the two diseases does the model favor" -- by
    # comparing the two disease-class probabilities directly, independent of whether
    # the binary any-outbreak threshold was crossed.
    preds = oof_preds[default_model]
    scored["likely_disease_class"] = np.where(preds[:, 1] >= preds[:, 2], 1, 2)

    report, alerts = pub.build_published_report(
        scored, cleaned_social, credible_sources,
        proba_col="probability", alert_threshold=0.3
    )
    print(f"Published {len(report)} location-day records, {len(alerts)} at Watch/Alert level")
    if len(alerts) > 0:
        print("\nTop alerts:")
        print(alerts[["location", "date", "top_disease_keyword", "probability", "status", "corroborated"]]
              .head(10).to_string(index=False))
    return report, alerts


def make_timeline_plot(fusion_df, oof_probas_any, onset_maps, location="Mumbai"):
    g = fusion_df[fusion_df.location == location].sort_values("date")
    if len(g) == 0:
        return
        
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(g["date"], g["search_index"], label="Search index", color="#378ADD")
    axes[0].plot(g["date"], g["official_cases"], label="Official cases (Total)", color="#D85A30", linestyle="--")
    axes[0].legend(loc="upper left")
    axes[0].set_title(f"Signals & Model Alerts - {location}")

    axes[1].plot(g["date"], g["relevant_post_count"], label="Relevant posts (Cleaned)", color="#639922")
    axes[1].plot(g["date"], g["filtered_noise_count"], label="Filtered noise posts", color="#B4B2A9")
    axes[1].legend(loc="upper left")

    axes[2].plot(g["date"], oof_probas_any["baseline_trend_only"][g.index], label="Baseline proba", alpha=0.4)
    axes[2].plot(g["date"], oof_probas_any["early_fusion"][g.index], label="Early fusion (GB) proba", alpha=0.6)
    if "xgboost_fusion" in oof_probas_any:
        axes[2].plot(g["date"], oof_probas_any["xgboost_fusion"][g.index], label="XGBoost fusion proba", alpha=0.7, color="green")
    axes[2].plot(g["date"], oof_probas_any["transformer_fusion"][g.index], label="Transformer fusion proba", alpha=0.8, color="purple")
    if "gru_fusion" in oof_probas_any:
        axes[2].plot(g["date"], oof_probas_any["gru_fusion"][g.index], label="GRU fusion proba", alpha=0.7, color="orange")
    if "spatiotemporal_gnn" in oof_probas_any:
        axes[2].plot(g["date"], oof_probas_any["spatiotemporal_gnn"][g.index], label="Spatio-temporal GNN proba", alpha=0.9, color="crimson")
    axes[2].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    
    # Plot true outbreak onsets
    for onset in onset_maps["any"].get(location, []):
        if onset >= g["date"].min():
            for ax in axes:
                ax.axvline(onset, color="red", linestyle=":", alpha=0.6)
                
    axes[2].legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "location_timeline_example.png", dpi=130)
    plt.close()


def main():
    OUT_DIR.mkdir(exist_ok=True, parents=True)

    # Stage 1: Collect raw synthetic data
    raw_df = stage_1_collect_and_store()
    
    # Stage 2: Clean noise (transliterates Hindi + fits TF-IDF noise filter)
    cleaned_social, cleaned_news = stage_2_clean_noise(raw_df)
    
    # Stage 3: Feature engineering (spatial lag feature + multi-disease target labels)
    fusion_df, onset_maps, credible_sources, locations = stage_3_feature_engineering(cleaned_social, cleaned_news)
    
    # Stage 4: Cross-Validation & Threshold Tuning & Confusion Matrices
    (oof_preds, oof_probas_any, pred_classes, optimal_thresholds, metrics_table,
     early_fusion, calibration_table, dai_xgboost_full,
     computational_table) = stage_4_train_evaluate_cv(fusion_df, onset_maps)

    # Stage 4b: Walk-forward temporal CV -- does this generalize forward in time,
    # not just across cities?
    temporal_cv_table = stage_4b_temporal_cv(fusion_df)

    # Stage 5: Signal comparison & lead time summaries (corroborating against government weekly bulletins)
    corr_df, corr_summary, lead_summaries = stage_5_validate(fusion_df, credible_sources, oof_probas_any, optimal_thresholds, onset_maps)
    
    # Stage 6: Publish report and trigger Webhook notification log
    report, alerts = stage_6_publish(fusion_df, oof_probas_any, pred_classes, oof_preds, cleaned_social, credible_sources, default_model="transformer_fusion")

    # Stage 6b: Cross-check published alerts against REAL government/WHO
    # outbreak data (IDSP + WHO FluNet), not just the simulated
    # credible_sources.csv used above.
    real_event_sources = {
        "idsp":         Path(RAW_SOURCE_DIR) / "idsp_real_outbreaks.csv",
        "who_flunet":   Path(RAW_SOURCE_DIR) / "who_flunet_real.csv",
        "data_gov_in":  Path(RAW_SOURCE_DIR) / "dengue_yearly_real.csv",
    }
    real_event_dfs, available_sources = [], []
    for source_name, path in real_event_sources.items():
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
            df["real_source"] = source_name
            real_event_dfs.append(df)
            available_sources.append(source_name)

    idsp_summary = None
    if real_event_dfs and len(alerts) > 0:
        print("\n" + "=" * 70)
        print("STAGE 6b: Cross-check alerts against REAL government/WHO outbreak reports")
        print("=" * 70)
        real_events = pd.concat(real_event_dfs, ignore_index=True)
        alerts, idsp_summary = val.real_world_corroboration(alerts, real_events)
        print(f"Real-world corroboration ({'+'.join(available_sources)}): "
              f"{idsp_summary['n_corroborated']}/{idsp_summary['n_alerts']} "
              f"alerts ({idsp_summary['corroboration_rate']:.1%}) matched a real reported outbreak "
              f"within 21 days, against {idsp_summary['n_real_events_available']} real events covering "
              f"{idsp_summary['cities_with_real_events']} "
              f"(by source: {idsp_summary.get('real_events_by_source', {})}).")

        # Break out by disease -- lets the report honestly say "validated against
        # real influenza AND dengue data" rather than mostly-influenza (WHO FluNet)
        # data with a dengue label slapped on. Dengue's real signal is real but
        # much sparser than influenza's (see the counts printed below) -- that's
        # a genuine limitation of the free data available, not something more
        # code can fix (see README's "New real data sources wired in").
        disease_breakdown = {}
        for disease_name in ["influenza", "dengue"]:
            disease_events = real_events[
                real_events["disease"].astype(str).str.contains(disease_name, case=False, na=False)
            ]
            if len(disease_events) > 0:
                _, disease_summary = val.real_world_corroboration(alerts, disease_events)
                disease_breakdown[disease_name] = disease_summary
                print(f"  -- {disease_name.capitalize()}: "
                      f"{disease_summary['n_corroborated']}/{disease_summary['n_alerts']} alerts "
                      f"({disease_summary['corroboration_rate']:.1%}) matched, against "
                      f"{disease_summary['n_real_events_available']} real {disease_name} events.")
        idsp_summary["by_disease"] = disease_breakdown
    else:
        print("\n(Skipping real-world cross-check: no idsp_real_outbreaks.csv or "
              "who_flunet_real.csv found in data/raw_source/, or no alerts were published.)")

    # Ablation Study modality evaluations
    print("\n" + "=" * 70)
    print("STAGE 7: Running Ablation Study...")
    print("=" * 70)
    print("-- Forecast (outbreak within next 14 days) --")
    ablation_df = ev.run_ablation_study(fusion_df, label_col="label_outbreak_class")
    print(ablation_df.to_string(index=False))
    ablation_df.to_csv(OUT_DIR / "ablation_study.csv", index=False)

    # News volume is generated as a *lagging* indicator (rises after onset -- see
    # generate_synthetic_data.build_location_series's lag_news), so it can't score well
    # against the forward-looking 14-day forecast label above by construction. This second
    # run scores the same modalities against a "is an outbreak underway right now" nowcast
    # label instead, which news CAN predict -- confirming News-Only's weak forecast AUC is
    # a lagging-vs-leading mismatch, not a broken feature.
    print("\n-- Nowcast (outbreak currently active) --")
    ablation_nowcast_df = ev.run_ablation_study(fusion_df, label_col="label_outbreak_active")
    print(ablation_nowcast_df.to_string(index=False))
    ablation_nowcast_df.to_csv(OUT_DIR / "ablation_study_nowcast.csv", index=False)

    print("\n" + "=" * 70)
    print("Saving outputs")
    print("=" * 70)
    
    # Reformat classification metrics to include model names
    metrics_table.to_csv(OUT_DIR / "classification_metrics.csv")
    calibration_table.to_csv(OUT_DIR / "calibration_metrics.csv")
    computational_table.to_csv(OUT_DIR / "computational_analysis.csv")
    temporal_cv_table.to_csv(OUT_DIR / "temporal_cv_results.csv", index=False)
    
    # Format and save lead times
    lead_summary_df = pd.DataFrame(lead_summaries).T
    lead_summary_df.to_csv(OUT_DIR / "lead_time_summary.csv")
    
    corr_df.to_csv(OUT_DIR / "credible_source_correlation.csv", index=False)
    fusion_df.to_csv(OUT_DIR / "fusion_table.csv", index=False)
    report.to_csv(OUT_DIR / "published_report.csv", index=False)
    alerts.to_csv(OUT_DIR / "published_alerts.csv", index=False)

    if idsp_summary is not None:
        with open(OUT_DIR / "idsp_real_corroboration_summary.json", "w") as f:
            json.dump(idsp_summary, f, indent=2)
    
    # Save early fusion feature importances (raw numeric data -- no longer rendered
    # as a bar chart; see the SHAP beeswarm below, which shows both importance and
    # direction of effect in one figure instead of magnitude alone).
    with open(OUT_DIR / "feature_importances.json", "w") as f:
        json.dump(early_fusion.feature_importances(), f, indent=2)

    # SHAP beeswarm for the proposed model (dai_xgboost) -- global feature importance
    # + direction of effect together, replacing the old importance bar chart.
    dai_X_scaled = dai_xgboost_full.scaler.transform(
        fusion_df[mdl.DAI_FEATURE_COLUMNS].fillna(0).values
    )
    ev.shap_beeswarm_plot(
        dai_xgboost_full.model, dai_X_scaled, mdl.DAI_FEATURE_COLUMNS,
        PLOT_DIR / "shap_beeswarm.png",
    )

    # LIME: local explanations for a handful of representative individual predictions,
    # complementing SHAP's global view. One low-, one mid-, and one high-probability
    # alert, so the examples span the range rather than clustering at one extreme.
    dai_proba_any = 1.0 - dai_xgboost_full.model.predict_proba(dai_X_scaled)[:, 0]
    sample_order = np.argsort(dai_proba_any)
    n = len(sample_order)
    sample_indices = sorted(set(int(i) for i in [
        sample_order[int(n * 0.1)], sample_order[int(n * 0.5)], sample_order[int(n * 0.9)],
    ]))
    lime_results = ev.lime_local_explanations(
        dai_xgboost_full.model, dai_X_scaled, mdl.DAI_FEATURE_COLUMNS, sample_indices,
    )
    with open(OUT_DIR / "lime_explanations.json", "w") as f:
        json.dump(lime_results, f, indent=2)

    # Save timeline prediction plot
    make_timeline_plot(fusion_df, oof_probas_any, onset_maps, location="Mumbai")
    
    print(f"\nAll outputs successfully saved to {OUT_DIR.resolve()}")
    print("Done.")


if __name__ == "__main__":
    main()
