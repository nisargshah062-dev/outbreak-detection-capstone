"""
tune_xgboost.py

One-time hyperparameter search for XGBoostFusionModel (src/models.py), kept as
a separate script rather than folded into main.py's per-fold training loop --
searching hyperparameters *inside* the leave-one-location-out CV used for
final evaluation would let the search see the same folds it's being scored
against across repeated runs, which is a subtler form of leakage than it looks
(you'd be tuning to this dataset's specific 5-city split, not learning
generalizable settings). Instead: run this once after outputs/fusion_table.csv
exists, look at the result, and re-run main.py to pick up the tuned values --
same "separate script produces an artifact, pipeline consumes it" pattern
already used for real_data_collector.py -> data/raw_source/*.csv.

Usage:
    python main.py                     # first, to produce outputs/fusion_table.csv
    python src/tune_xgboost.py         # then, to search and save best params
    python main.py                     # re-run -- XGBoostFusionModel now uses them

Writes outputs/xgboost_best_params.json:
    {
      "best_params": {...},
      "best_mean_auc": 0.91,
      "n_candidates_tried": 25,
      "all_results": [ {...params, mean_auc}, ... ]   # sorted best-first
    }
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

try:
    import xgboost as xgb
except ImportError:
    print("xgboost is not installed. Run: pip install xgboost")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from models import FEATURE_COLUMNS  # noqa: E402

OUT_DIR = ROOT / "outputs"
FUSION_TABLE_PATH = OUT_DIR / "fusion_table.csv"
RESULT_PATH = OUT_DIR / "xgboost_best_params.json"

# Search space -- kept modest (deliberately not huge) since this dataset is
# only ~1,825 location-days; a search big enough to need real parallelism
# would mostly be fitting noise on a set this size.
PARAM_GRID = dict(
    max_depth=[3, 4, 5, 6],
    learning_rate=[0.03, 0.05, 0.08, 0.1],
    min_child_weight=[1, 2, 4],
    subsample=[0.7, 0.8, 1.0],
    colsample_bytree=[0.7, 0.8, 1.0],
    reg_lambda=[0.5, 1.0, 1.5, 2.5],
)
N_ESTIMATORS = 400  # fixed; early stopping isn't used here since we want a
                     # clean apples-to-apples comparison across candidates
N_CANDIDATES = 25
RANDOM_SEED = 42


def leave_one_location_out_auc(df, y_binary, params, feature_cols=FEATURE_COLUMNS):
    """Mean AUC of the binary any-outbreak label, averaged across 5 folds
    (one held-out city each), for one candidate hyperparameter set."""
    locations = df["location"].values
    aucs = []
    for test_loc in df["location"].unique():
        train_idx = np.where(locations != test_loc)[0]
        test_idx = np.where(locations == test_loc)[0]

        X_train = df.iloc[train_idx][feature_cols].fillna(0).values
        X_test = df.iloc[test_idx][feature_cols].fillna(0).values
        y_train = y_binary[train_idx]
        y_test = y_binary[test_idx]

        if len(np.unique(y_test)) < 2:
            continue  # AUC undefined for a fold with only one class present

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        sample_weight = compute_sample_weight("balanced", y_train)
        model = xgb.XGBClassifier(
            n_estimators=N_ESTIMATORS, objective="binary:logistic",
            eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=1, **params,
        )
        model.fit(X_train, y_train, sample_weight=sample_weight)
        proba = model.predict_proba(X_test)[:, 1]
        aucs.append(roc_auc_score(y_test, proba))

    return float(np.mean(aucs)) if aucs else float("nan")


def main():
    if not FUSION_TABLE_PATH.exists():
        print(f"{FUSION_TABLE_PATH} not found -- run `python main.py` first "
              "so there's a fusion table to tune against.")
        sys.exit(1)

    df = pd.read_csv(FUSION_TABLE_PATH, parse_dates=["date"])
    y_binary = (df["label_outbreak_within_14d"].values > 0).astype(int)

    rng = np.random.default_rng(RANDOM_SEED)
    keys = list(PARAM_GRID.keys())
    tried = set()
    candidates = []
    while len(candidates) < N_CANDIDATES:
        cand = tuple(rng.choice(PARAM_GRID[k]) for k in keys)
        if cand in tried:
            continue
        tried.add(cand)
        candidates.append(dict(zip(keys, cand)))

    print(f"Searching {len(candidates)} random hyperparameter combinations "
          f"over leave-one-location-out CV ({df['location'].nunique()} cities)...")

    results = []
    for i, params in enumerate(candidates, 1):
        # numpy scalar types from rng.choice don't serialize to JSON cleanly
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        mean_auc = leave_one_location_out_auc(df, y_binary, params)
        results.append({**params, "mean_auc": mean_auc})
        print(f"  [{i:2d}/{len(candidates)}] {params} -> mean AUC {mean_auc:.4f}")

    results.sort(key=lambda r: (r["mean_auc"] if not np.isnan(r["mean_auc"]) else -1), reverse=True)
    best = results[0]
    best_params = {k: v for k, v in best.items() if k != "mean_auc"}
    best_params["n_estimators"] = N_ESTIMATORS

    print(f"\nBest candidate: {best_params} -> mean AUC {best['mean_auc']:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_PATH, "w") as f:
        json.dump({
            "best_params": best_params,
            "best_mean_auc": best["mean_auc"],
            "n_candidates_tried": len(results),
            "all_results": results,
        }, f, indent=2)

    print(f"\nSaved to {RESULT_PATH}. Re-run `python main.py` -- "
          "XGBoostFusionModel now loads these automatically.")


if __name__ == "__main__":
    main()
