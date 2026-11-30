"""
evaluate.py
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns


def _model_complexity(model):
    """Best-effort model-size proxy: tree count for boosted/bagged tree
    models, total learnable parameter count for the three PyTorch models.
    Returns None for composite models without one single natural complexity
    number (LateFusionModel, EnsembleFusionModel, StackedEnsembleModel) --
    reported as "n/a" in the computational analysis table rather than
    guessed at."""
    net = getattr(model, "net", None)
    if net is not None:
        try:
            return int(sum(p.numel() for p in net.parameters()))
        except Exception:
            return None

    inner = getattr(model, "model", None)
    if inner is None:
        return None

    for attr in ("tree_count_", "best_iteration", "n_estimators_", "n_estimators"):
        val = getattr(inner, attr, None)
        if isinstance(val, (int, float)) and val:
            return int(val)

    estimators = getattr(inner, "estimators_", None)
    if estimators is not None:
        try:
            return int(np.asarray(estimators, dtype=object).size)
        except Exception:
            pass
    return None


def run_group_kfold_cv(df: pd.DataFrame, models_dict: dict, label_col="label_outbreak_class"):
    """Runs Group K-Fold cross-validation over locations to prevent spatial leakage.

    For each fold:
      Train set: 4 locations
      Test set: 1 location
    Returns (out-of-fold prediction probabilities, per-model timing/complexity dict) --
    the timing dict feeds the computational-analysis table (total/avg fit and
    predict time across folds, plus a model-size proxy from the last fold's
    fitted model, since architecture/hyperparameters don't change fold to fold).
    """
    locations = df["location"].values
    unique_groups = df["location"].unique()

    oof_preds = {name: np.zeros((len(df), 3)) for name in models_dict.keys()}
    timings = {name: {"fit_time_s": 0.0, "predict_time_s": 0.0, "n_folds": 0, "complexity": None}
               for name in models_dict.keys()}

    for test_group in unique_groups:
        train_idx = np.where(locations != test_group)[0]
        test_idx = np.where(locations == test_group)[0]

        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        y_train = train_df[label_col].values

        for name, model_class in models_dict.items():
            model = model_class()
            t0 = time.perf_counter()
            model.fit(train_df, y_train)
            t1 = time.perf_counter()
            oof_preds[name][test_idx] = model.predict_proba(test_df)
            t2 = time.perf_counter()

            timings[name]["fit_time_s"] += t1 - t0
            timings[name]["predict_time_s"] += t2 - t1
            timings[name]["n_folds"] += 1
            timings[name]["complexity"] = _model_complexity(model)

    return oof_preds, timings


def computational_analysis_table(timings: dict) -> pd.DataFrame:
    """Turns run_group_kfold_cv's timing dict into a computational-cost
    comparison table: total/avg fit+predict time across the 5 folds, and a
    model-size proxy (tree count or parameter count)."""
    rows = []
    for name, t in timings.items():
        n = max(t["n_folds"], 1)
        rows.append({
            "model": name,
            "total_fit_time_s": round(t["fit_time_s"], 3),
            "avg_fit_time_s": round(t["fit_time_s"] / n, 4),
            "total_predict_time_s": round(t["predict_time_s"], 3),
            "avg_predict_time_s": round(t["predict_time_s"] / n, 4),
            "complexity": t["complexity"] if t["complexity"] is not None else "n/a",
        })
    return pd.DataFrame(rows).set_index("model")


def run_temporal_cv(df: pd.DataFrame, models_dict: dict, label_col="label_outbreak_class",
                     n_splits=3, min_train_frac=0.4):
    """Walk-forward (expanding-window) CV over TIME rather than location:
    train on all 5 cities' data up to a cutoff date, test on the following
    window, then expand the training window and repeat for n_splits folds.

    This tests a genuinely different generalization claim than
    run_group_kfold_cv's leave-one-location-out split: that one holds the
    time period fixed and varies location (spatial generalization); this one
    holds location fixed (uses all 5 cities every fold) and varies time
    (temporal generalization) -- "does this predict the future," which is
    the more direct claim an early-warning system needs to support.

    Can't produce out-of-fold coverage for every row the way run_group_kfold_cv
    does -- nothing precedes the first training window to train on -- so this
    returns a tidy per-fold, per-model results table (plus a "mean" summary
    row per model) instead of forcing the same full-array OOF shape.

    Uses a fixed 0.5 decision threshold, not a per-model-tuned one -- this is
    a focused temporal-generalization check, not a second full
    threshold-optimization pass like the main pipeline already does.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    dates = np.sort(df["date"].unique())
    n = len(dates)
    start_idx = int(n * min_train_frac)
    if start_idx >= n - n_splits:
        raise ValueError("min_train_frac leaves too little room for n_splits test windows")

    boundaries = np.linspace(start_idx, n, n_splits + 1, dtype=int)

    rows = []
    for fold in range(n_splits):
        train_end_date = dates[boundaries[fold] - 1]
        test_start_date = dates[boundaries[fold]]
        test_end_date = dates[boundaries[fold + 1] - 1]

        train_df = df[df["date"] <= train_end_date]
        test_df = df[(df["date"] >= test_start_date) & (df["date"] <= test_end_date)]
        y_train = train_df[label_col].values
        y_test_binary = (test_df[label_col].values > 0).astype(int)

        for name, model_class in models_dict.items():
            model = model_class()
            model.fit(train_df, y_train)
            proba_any = 1.0 - model.predict_proba(test_df)[:, 0]

            auc = roc_auc_score(y_test_binary, proba_any) if len(np.unique(y_test_binary)) > 1 else float("nan")
            y_pred = (proba_any >= 0.5).astype(int)

            rows.append({
                "fold": fold + 1,
                "train_end_date": str(train_end_date)[:10],
                "test_start_date": str(test_start_date)[:10],
                "test_end_date": str(test_end_date)[:10],
                "model": name,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "precision": precision_score(y_test_binary, y_pred, zero_division=0),
                "recall": recall_score(y_test_binary, y_pred, zero_division=0),
                "f1": f1_score(y_test_binary, y_pred, zero_division=0),
                "auc": auc,
            })

    results = pd.DataFrame(rows)
    summary = results.groupby("model")[["precision", "recall", "f1", "auc", "n_train", "n_test"]].mean().reset_index()
    summary["fold"] = "mean"
    for col in ["train_end_date", "test_start_date", "test_end_date"]:
        summary[col] = ""
    return pd.concat([results, summary], ignore_index=True)


def classification_metrics(y_true, proba_any, threshold=0.5, n_resamples=100):
    """Computes precision, recall, F1, AUC, and their 95% bootstrap confidence intervals."""
    y_pred = (proba_any >= threshold).astype(int)
    
    # Calculate point estimates
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, proba_any) if len(set(y_true)) > 1 else float("nan")
    
    # Bootstrap confidence intervals
    rng = np.random.default_rng(42)
    n_samples = len(y_true)
    boot_aucs, boot_f1s = [], []
    
    for _ in range(n_resamples):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        y_boot = y_true[idx]
        proba_boot = proba_any[idx]
        
        if len(set(y_boot)) > 1:
            boot_aucs.append(roc_auc_score(y_boot, proba_boot))
            y_pred_boot = (proba_boot >= threshold).astype(int)
            boot_f1s.append(f1_score(y_boot, y_pred_boot, zero_division=0))
            
    auc_ci = (np.percentile(boot_aucs, 2.5), np.percentile(boot_aucs, 97.5)) if boot_aucs else (float("nan"), float("nan"))
    f1_ci = (np.percentile(boot_f1s, 2.5), np.percentile(boot_f1s, 97.5)) if boot_f1s else (float("nan"), float("nan"))
    
    return dict(
        precision=prec,
        recall=rec,
        f1=f1,
        auc=auc,
        auc_ci_lower=auc_ci[0],
        auc_ci_upper=auc_ci[1],
        f1_ci_lower=f1_ci[0],
        f1_ci_upper=f1_ci[1]
    )


def expected_calibration_error(y_true, proba, n_bins=10):
    """Standard binned ECE: partition [0,1] into n_bins equal-width bins by
    predicted probability, and take the sample-weighted average absolute gap
    between each bin's mean predicted probability (confidence) and its
    actual positive rate (accuracy). Lower is better -- 0 means predicted
    probabilities are perfectly calibrated (a 0.7-probability alert really
    does correspond to a ~70% chance of an outbreak), which matters for
    healthcare deployment: an alert list is only actionable if "probability
    0.9" means something more urgent than "probability 0.5", not just a
    higher rank."""
    y_true = np.asarray(y_true, dtype=float)
    proba = np.asarray(proba, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(proba, bin_edges[1:-1]), 0, n_bins - 1)

    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if not mask.any():
            continue
        bin_confidence = proba[mask].mean()
        bin_accuracy = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(bin_accuracy - bin_confidence)
    return float(ece)


def calibration_report(y_true, proba_dict, n_bins=10):
    """Brier score + expected calibration error per model, for a dict of
    {model_name: predicted probability of any outbreak}."""
    from sklearn.metrics import brier_score_loss

    rows = []
    for name, proba in proba_dict.items():
        rows.append({
            "model": name,
            "brier_score": brier_score_loss(y_true, proba),
            "expected_calibration_error": expected_calibration_error(y_true, proba, n_bins=n_bins),
        })
    return pd.DataFrame(rows).set_index("model")


def plot_calibration_curves(y_true, proba_dict, save_path, n_bins=10):
    """Reliability diagram: one curve per model (mean predicted probability
    vs. actual fraction of positives per bin, via sklearn's
    calibration_curve) plus the y=x perfectly-calibrated diagonal."""
    from sklearn.calibration import calibration_curve

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    for name, proba in proba_dict.items():
        frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", markersize=3, label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curves (reliability diagram)")
    ax.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()


def shap_beeswarm_plot(booster, X_scaled, feature_names, save_path,
                        target_class=0, invert=True, max_display=15):
    """SHAP beeswarm plot -- conveys both feature importance (row order/
    spread) and direction of effect (color = feature value, position =
    impact on the prediction) in one figure, unlike a plain importance bar
    chart which only shows magnitude. Uses shap.TreeExplainer directly on
    the fitted booster (e.g. a DAIXGBoostModel instance's `.model`), on the
    same scaled feature space the model was trained on.

    target_class=0 is this project's "no outbreak" class in the 3-class
    softprob setup; invert=True flips the sign so a positive SHAP value
    means "pushes toward an outbreak alert" (matching proba_any = 1 -
    proba[:, 0], used everywhere else in this pipeline) rather than the
    less intuitive "pushes toward predicting no outbreak."
    """
    import shap

    explainer = shap.TreeExplainer(booster)
    sv = explainer.shap_values(X_scaled)
    # Older shap versions return a list of per-class arrays for multiclass
    # models; newer versions return a single (n, features, n_classes) array.
    class_values = sv[target_class] if isinstance(sv, list) else sv[:, :, target_class]
    if invert:
        class_values = -class_values

    explanation = shap.Explanation(values=class_values, data=X_scaled, feature_names=feature_names)
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()


def lime_local_explanations(booster, X_scaled, feature_names, sample_indices,
                             class_names=("No outbreak", "Influenza", "Dengue")):
    """LIME explanations for a handful of individual predictions --
    complements the SHAP beeswarm's global view with local, per-instance
    "why did the model say this" explanations, which is what LIME is built
    for (a local linear surrogate around one prediction) rather than
    aggregate feature behavior."""
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        X_scaled, feature_names=feature_names, class_names=list(class_names),
        mode="classification", discretize_continuous=True, random_state=42,
    )
    results = {}
    for idx in sample_indices:
        exp = explainer.explain_instance(X_scaled[idx], booster.predict_proba,
                                          num_features=8, top_labels=1)
        label = exp.available_labels()[0]
        results[str(int(idx))] = {
            "predicted_class": class_names[label],
            "explanation": [{"feature": f, "weight": w} for f, w in exp.as_list(label=label)],
        }
    return results


def get_optimal_threshold(y_true_binary, proba_any):
    """Finds the threshold that maximizes the F1 score from the Precision-Recall curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true_binary, proba_any)
    f1_scores = np.zeros_like(thresholds)
    for idx, t in enumerate(thresholds):
        p, r = precisions[idx], recalls[idx]
        if p + r > 0:
            f1_scores[idx] = 2 * p * r / (p + r)
    best_idx = np.argmax(f1_scores) if len(f1_scores) > 0 else 0
    best_threshold = thresholds[best_idx] if len(thresholds) > 0 else 0.5
    best_f1 = f1_scores[best_idx] if len(f1_scores) > 0 else 0.0
    return best_threshold, best_f1


def plot_precision_recall_curves(y_true_binary, proba_dict, save_path):
    """Plots PR curves for all models side-by-side."""
    plt.figure(figsize=(8, 6))
    for name, proba_any in proba_dict.items():
        precisions, recalls, _ = precision_recall_curve(y_true_binary, proba_any)
        auc_score = roc_auc_score(y_true_binary, proba_any) if len(set(y_true_binary)) > 1 else 0.0
        plt.plot(recalls, precisions, label=f"{name} (AUC={auc_score:.3f})")
        
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()


def save_confusion_matrix_plot(y_true, y_pred, model_name, save_path):
    """Generates and saves a 3x3 confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["None", "Influenza", "Dengue"],
                yticklabels=["None", "Influenza", "Dengue"])
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()


def lead_time_and_false_alarms(df, proba_col, onset_map, threshold=0.5,
                                sustain_days=2, buffer_before_onset=7):
    """Computes lead time per outbreak and overall false alarm rate.

    Supports multi-disease by evaluating alerts against their specific onset dates.
    """
    results = []
    false_alarms = 0
    total_alert_events = 0

    for location, g in df.groupby("location"):
        g = g.sort_values("date").reset_index(drop=True)
        # alert fires if probability of ANY outbreak >= threshold
        alert_flag = (g[proba_col] >= threshold).astype(int)
        sustained = alert_flag.rolling(sustain_days).sum() >= sustain_days
        alert_starts = g["date"][sustained & ~sustained.shift(1, fill_value=False)].tolist()
        total_alert_events += len(alert_starts)

        # Onsets for this location
        onsets = onset_map.get(location, [])
        matched_starts = set()
        for onset in onsets:
            window_start = onset - pd.Timedelta(days=buffer_before_onset)
            candidates = [d for d in alert_starts if window_start <= d <= onset]
            if candidates:
                first_alert = min(candidates)
                lead_days = (onset - first_alert).days
                results.append(dict(location=location, onset=onset, alert_date=first_alert,
                                     lead_time_days=lead_days, detected=True))
                matched_starts.add(first_alert)
            else:
                results.append(dict(location=location, onset=onset, alert_date=None,
                                     lead_time_days=None, detected=False))

        # Count false alarms
        for d in alert_starts:
            in_any_window = any(
                (onset - pd.Timedelta(days=buffer_before_onset)) <= d <= onset
                for onset in onsets
            )
            if not in_any_window:
                false_alarms += 1

    lead_df = pd.DataFrame(results)
    false_alarm_rate = false_alarms / total_alert_events if total_alert_events else 0.0
    summary = dict(
        n_outbreaks=len(lead_df),
        n_detected=int(lead_df["detected"].sum()) if len(lead_df) else 0,
        detection_rate=float(lead_df["detected"].mean()) if len(lead_df) else 0.0,
        mean_lead_time_days=float(lead_df.loc[lead_df.detected, "lead_time_days"].mean())
        if (len(lead_df) and lead_df["detected"].any()) else float("nan"),
        false_alarm_rate=false_alarm_rate,
        total_alert_events=total_alert_events,
        false_alarms=false_alarms,
    )
    return lead_df, summary


def run_ablation_study(df, label_col="label_outbreak_class"):
    """Evaluates an EarlyFusionModel with different feature modalities to show value of fusion."""
    from models import EarlyFusionModel, FEATURE_COLUMNS
    
    # Feature group column slices
    search_cols = ["search_index", "search_index_zscore", "search_index_ewma_dev", "search_index_roc7", "spatial_search_index"]
    social_cols = ["relevant_post_count", "unique_keyword_count", "unique_source_count", "mean_relevance_score",
                   "filtered_noise_count", "relevant_post_count_zscore", "relevant_post_count_ewma_dev",
                   "relevant_post_count_roc7"]
    news_cols = ["relevant_news_count", "relevant_news_count_zscore", "relevant_news_count_ewma_dev",
                 "relevant_news_count_roc7"]
    dai_cols = ["dai", "dai_zscore", "dai_ewma_dev", "dai_roc7"]

    modalities = {
        "Trend-Only": search_cols,
        "Social-Only": social_cols,
        "News-Only": news_cols,
        "DAI-Only": dai_cols,
        "Multimodal (All)": FEATURE_COLUMNS
    }
    
    results = []
    locations = df["location"].values
    unique_groups = df["location"].unique()

    for mod_name, feat_cols in modalities.items():
        oof_probas = np.zeros((len(df), 3))
        
        # 5-fold CV
        for test_group in unique_groups:
            train_idx = np.where(locations != test_group)[0]
            test_idx = np.where(locations == test_group)[0]
            
            train_df = df.iloc[train_idx].copy()
            test_df = df.iloc[test_idx].copy()
            
            model = EarlyFusionModel()
            # Temporarily replace features inside the early fusion model scaler/model fits
            X_train = train_df[feat_cols].fillna(0).values
            X_train_scaled = model.scaler.fit_transform(X_train)
            model.model.fit(X_train_scaled, train_df[label_col].values)
            
            X_test = test_df[feat_cols].fillna(0).values
            X_test_scaled = model.scaler.transform(X_test)
            oof_probas[test_idx] = model.model.predict_proba(X_test_scaled)
            
        # Evaluate out-of-fold performance
        proba_any = 1 - oof_probas[:, 0]
        y_true_binary = (df[label_col] > 0).astype(int)
        
        best_t, _ = get_optimal_threshold(y_true_binary, proba_any)
        y_pred = (proba_any >= best_t).astype(int)
        
        prec = precision_score(y_true_binary, y_pred, zero_division=0)
        rec = recall_score(y_true_binary, y_pred, zero_division=0)
        f1 = f1_score(y_true_binary, y_pred, zero_division=0)
        auc = roc_auc_score(y_true_binary, proba_any)
        
        results.append({
            "Modality": mod_name,
            "Precision": round(prec, 3),
            "Recall": round(rec, 3),
            "F1-Score": round(f1, 3),
            "AUC": round(auc, 3),
            "Optimal_Threshold": round(best_t, 3)
        })
        
    return pd.DataFrame(results)
