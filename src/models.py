"""
models.py
"""

import os
import json
from pathlib import Path

# macOS crash workaround: torch, xgboost, and scikit-learn's BLAS backend each
# bundle/link their own OpenMP runtime. Running them back-to-back in one
# process (exactly what evaluate.run_group_kfold_cv does -- it fits every
# model in models_dict, per fold) can segfault when their thread pools
# collide, especially on Apple Silicon. These MUST be set before torch/xgboost
# are imported -- setting them later has no effect, since the native thread
# pools are initialized at import time. Forcing everything to single-threaded
# trades some training speed for not crashing; on this project's dataset
# (5 locations x ~365 days) that cost is negligible.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
# Unseeded, weight init (nn.Linear/nn.GRU) and DataLoader(shuffle=True) both draw from
# torch's global RNG, so two runs of the same script produced different results for
# every neural model (transformer_fusion, gru_fusion, spatiotemporal_gnn) even with
# identical input data -- seeding once here makes a fresh `python main.py` process
# reproducible end to end (given fixed code and a fixed models_dict order).
torch.manual_seed(42)

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import catboost as cb
    _HAS_CATBOOST = True
except ImportError:
    _HAS_CATBOOST = False

try:
    import lightgbm as lgb
    _HAS_LIGHTGBM = True
except ImportError:
    _HAS_LIGHTGBM = False

import fusion as fus

FEATURE_COLUMNS = [
    "search_index", "search_index_zscore", "search_index_ewma_dev", "search_index_roc7",
    "spatial_search_index",
    "relevant_post_count", "unique_keyword_count", "unique_source_count",
    "mean_relevance_score", "filtered_noise_count",
    # Rolling z-score / EWMA-deviation / rate-of-change of the social signal,
    # computed per location by fusion.build_fusion_table -- same treatment as
    # search_index gets, so a burst of posts is judged against that city's own
    # baseline chatter level instead of as a raw count.
    "relevant_post_count_zscore", "relevant_post_count_ewma_dev", "relevant_post_count_roc7",
    "relevant_news_count",
    # Same rolling treatment for the news count signal.
    "relevant_news_count_zscore", "relevant_news_count_ewma_dev", "relevant_news_count_roc7",
]


def compute_class_weight_tensor(y, num_classes=3):
    """Inverse-frequency class weights for nn.CrossEntropyLoss(weight=...), matching
    the same intent as sklearn's class_weight="balanced" (already used by the
    LogisticRegression models in LateFusionModel) so the neural nets don't just
    learn to always predict the majority "no outbreak" class -- outbreak days are
    a small minority of every fold. weight_c = n_samples / (num_classes * count_c),
    with a floor of 1 on count_c so a class absent from this particular fold
    (e.g. no Dengue days for a given held-out city) doesn't divide by zero."""
    y = np.asarray(y)
    n = len(y)
    counts = np.array([max((y == c).sum(), 1) for c in range(num_classes)], dtype=np.float64)
    weights = n / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


class BaselineTrendDetector:
    """Single-signal anomaly detector: predicts class probabilities based on search z-score."""

    def __init__(self, threshold=2.0):
        self.threshold = threshold

    def fit(self, *args, **kwargs):
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        z = df["search_index_zscore"].fillna(0).values
        # Squashed probability of any outbreak
        proba_any = 1 / (1 + np.exp(-(z - self.threshold)))
        proba_any = np.clip(proba_any, 0.0, 1.0)
        
        # 3 classes: 0 (None), 1 (Influenza), 2 (Dengue)
        p0 = 1 - proba_any
        p1 = proba_any * 0.5  # Split evenly as trend has no keyword distinction
        p2 = proba_any * 0.5
        return np.column_stack([p0, p1, p2])


class LateFusionModel:
    """Per-modality models -> meta-classifier on their output score vectors."""

    def __init__(self):
        self.search_model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.social_model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.news_model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.meta_model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.scaler_search = StandardScaler()
        self.scaler_social = StandardScaler()
        self.scaler_news = StandardScaler()

    @staticmethod
    def _cols(df, cols):
        return df[cols].fillna(0).values

    def _modality_features(self, df):
        search_X = self._cols(df, ["search_index", "search_index_zscore",
                                    "search_index_ewma_dev", "search_index_roc7", "spatial_search_index"])
        social_X = self._cols(df, ["relevant_post_count", "unique_keyword_count",
                                    "unique_source_count", "mean_relevance_score",
                                    "filtered_noise_count",
                                    "relevant_post_count_zscore", "relevant_post_count_ewma_dev",
                                    "relevant_post_count_roc7"])
        news_X = self._cols(df, ["relevant_news_count",
                                  "relevant_news_count_zscore", "relevant_news_count_ewma_dev",
                                  "relevant_news_count_roc7"])
        return search_X, social_X, news_X

    def fit(self, df, y):
        search_X, social_X, news_X = self._modality_features(df)
        search_X = self.scaler_search.fit_transform(search_X)
        social_X = self.scaler_social.fit_transform(social_X)
        news_X = self.scaler_news.fit_transform(news_X)

        self.search_model.fit(search_X, y)
        self.social_model.fit(social_X, y)
        self.news_model.fit(news_X, y)

        meta_X = np.column_stack([
            self.search_model.predict_proba(search_X),
            self.social_model.predict_proba(social_X),
            self.news_model.predict_proba(news_X),
        ])
        self.meta_model.fit(meta_X, y)
        return self

    def predict_proba(self, df):
        search_X, social_X, news_X = self._modality_features(df)
        search_X = self.scaler_search.transform(search_X)
        social_X = self.scaler_social.transform(social_X)
        news_X = self.scaler_news.transform(news_X)
        
        meta_X = np.column_stack([
            self.search_model.predict_proba(search_X),
            self.social_model.predict_proba(social_X),
            self.news_model.predict_proba(news_X),
        ])
        return self.meta_model.predict_proba(meta_X)


class EarlyFusionModel:
    """Gradient-boosted classifier trained directly on concatenated features."""

    def __init__(self):
        self.model = GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.08, random_state=42,
        )
        self.scaler = StandardScaler()

    def fit(self, df, y):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.fit_transform(X)
        # GradientBoostingClassifier has no class_weight= param (unlike
        # LogisticRegression), so balance classes via sample_weight instead --
        # otherwise this model, like the others, defaults to favoring the
        # majority "no outbreak" class on this imbalanced label.
        sample_weight = compute_sample_weight("balanced", y)
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, df):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.transform(X)
        return self.model.predict_proba(X)

    def feature_importances(self):
        return dict(zip(FEATURE_COLUMNS, self.model.feature_importances_))


class RandomForestFusionModel:
    """Bagged-tree ensemble on the same FEATURE_COLUMNS as EarlyFusionModel/
    XGBoostFusionModel. Unlike boosting (GradientBoostingClassifier, XGBoost),
    each tree here is fit independently on a bootstrap sample with a randomized
    feature subset, then averaged -- variance reduction instead of sequential
    error-correction. Added because gru_fusion and spatiotemporal_gnn's low
    lead-time detection rates (see lead_time_summary.csv: 4/13 and 2/13 despite
    respectable AUCs) point to overfitting on this project's small per-fold
    dataset (~1,460 rows) -- a lower-capacity, higher-bias bagged model is a
    natural thing to try before adding more model complexity, not less.
    max_depth/min_samples_leaf are kept shallow/conservative for the same
    small-data reason.
    """

    def __init__(self, n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, class_weight="balanced",
            random_state=random_state,
            n_jobs=1,  # see the OpenMP note at the top of this file
        )
        self.scaler = StandardScaler()

    def fit(self, df, y):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.fit_transform(X)
        self.model.fit(X, y)
        return self

    def predict_proba(self, df):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.transform(X)
        return self.model.predict_proba(X)

    def feature_importances(self):
        return dict(zip(FEATURE_COLUMNS, self.model.feature_importances_))


# --- PyTorch Multimodal Transformer Fusion Network ---

class TransformerFusionNet(nn.Module):
    def __init__(self, d_model=16, nhead=2, num_layers=1, num_classes=3, seq_len=7):
        super().__init__()
        self.seq_len = seq_len
        # 17 input features split by modality: 5 search, 8 social (raw + rolling
        # z-score/ewma/roc), 4 news (raw + rolling z-score/ewma/roc). Must match
        # FEATURE_COLUMNS' order in this file exactly -- see forward() slicing.
        self.search_proj = nn.Linear(5, d_model)
        self.social_proj = nn.Linear(8, d_model)
        self.news_proj = nn.Linear(4, d_model)

        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=32, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # Dropout before the classifier head -- same small-dataset overfitting
        # concern as the GRU: ~1,460 rows/fold is little data for a transformer.
        self.head_dropout = nn.Dropout(0.3)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )

    def forward(self, x):
        # x shape: (B, window, 17) -- 5 search + 8 social + 4 news
        search_feat = x[:, :, :5]
        social_feat = x[:, :, 5:13]
        news_feat = x[:, :, 13:]

        # Modality embedding fusion
        emb = self.search_proj(search_feat) + self.social_proj(social_feat) + self.news_proj(news_feat)
        emb = emb + self.pos_emb

        out = self.transformer(emb)  # (B, 14, d_model)
        out = out.mean(dim=1)        # Average pooling over time steps (B, d_model)
        out = self.head_dropout(out)
        logits = self.fc(out)        # (B, num_classes)
        return logits


class MultimodalTransformerFusion:
    """Wrapper that constructs sequences over a 7-day trailing window."""

    def __init__(self, d_model=16, epochs=12, batch_size=32, window_size=7):
        self.d_model = d_model
        self.epochs = epochs
        self.batch_size = batch_size
        self.window_size = window_size
        self.scaler = StandardScaler()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = TransformerFusionNet(d_model=d_model, seq_len=window_size).to(self.device)

    def _make_sequences(self, df: pd.DataFrame) -> np.ndarray:
        # Standardize features first
        X_scaled = self.scaler.transform(df[FEATURE_COLUMNS].fillna(0).values)
        df_scaled = df.copy()
        df_scaled[FEATURE_COLUMNS] = X_scaled
        
        sequences = []
        for location, g in df_scaled.groupby("location"):
            g = g.sort_values("date")
            g_feats = g[FEATURE_COLUMNS].values
            
            # Construct trailing window for each row
            n_rows = len(g_feats)
            for i in range(n_rows):
                start = max(0, i - self.window_size + 1)
                window = g_feats[start:i+1]
                # If window is shorter than window_size, pre-pad with zeros
                if len(window) < self.window_size:
                    pad_len = self.window_size - len(window)
                    pad = np.zeros((pad_len, len(FEATURE_COLUMNS)))
                    window = np.vstack([pad, window])
                sequences.append(window)
                
        return np.array(sequences)

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        # Fit scaler on raw features
        self.scaler.fit(df[FEATURE_COLUMNS].fillna(0).values)
        
        X_seq = self._make_sequences(df)
        
        X_tensor = torch.tensor(X_seq, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = optim.Adam(self.net.parameters(), lr=0.01, weight_decay=2e-4)
        # Class-weighted loss: outbreak days are a small minority, so an
        # unweighted loss lets the net minimize loss by mostly predicting
        # "no outbreak" -- same imbalance problem the sklearn models handle
        # via class_weight="balanced"/sample_weight.
        class_weights = compute_class_weight_tensor(y).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        self.net.train()
        for epoch in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        X_seq = self._make_sequences(df)
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits = self.net(X_tensor)
            proba = torch.softmax(logits, dim=1).cpu().numpy()
        return proba


# --- Tuned gradient boosting (XGBoost) ---

_DEFAULT_XGB_PARAMS = dict(
    n_estimators=400, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
    reg_lambda=1.5,
)

_TUNED_XGB_PARAMS_PATH = Path(__file__).resolve().parent.parent / "outputs" / "xgboost_best_params.json"


def _load_tuned_xgb_params():
    """Loads outputs/xgboost_best_params.json (written by src/tune_xgboost.py)
    if it exists, overriding the hand-picked defaults above. Same override
    pattern already used for NEWSAPI_KEY: a sensible built-in default,
    transparently replaced by an artifact from a separate one-time step
    (here, a hyperparameter search) when one is available. If tune_xgboost.py
    has never been run, this silently falls back to _DEFAULT_XGB_PARAMS --
    nothing breaks, you just don't get the tuned values yet."""
    if _TUNED_XGB_PARAMS_PATH.exists():
        try:
            with open(_TUNED_XGB_PARAMS_PATH) as f:
                tuned = json.load(f)
            merged = dict(_DEFAULT_XGB_PARAMS)
            merged.update(tuned.get("best_params", {}))
            return merged
        except Exception:
            pass
    return dict(_DEFAULT_XGB_PARAMS)


class XGBoostFusionModel:
    """Early-fusion classifier using XGBoost instead of sklearn's
    GradientBoostingClassifier -- native missing-value handling, histogram
    splitting, and an internal validation split for early stopping so
    n_estimators isn't a hand-picked constant. Same FEATURE_COLUMNS input as
    EarlyFusionModel, so it's a direct apples-to-apples comparison in the
    model bake-off.

    Hyperparameters default to outputs/xgboost_best_params.json if
    src/tune_xgboost.py has been run, else to the hand-picked constants in
    _DEFAULT_XGB_PARAMS. Pass any of them explicitly to override either.
    """

    def __init__(self, n_estimators=None, max_depth=None, learning_rate=None,
                 subsample=None, colsample_bytree=None, min_child_weight=None,
                 reg_lambda=None, early_stopping_rounds=30, random_state=42):
        if not _HAS_XGB:
            raise ImportError(
                "xgboost is not installed. Run: pip install xgboost "
                "(it's in requirements.txt)."
            )
        tuned = _load_tuned_xgb_params()
        params = dict(
            n_estimators=n_estimators if n_estimators is not None else tuned["n_estimators"],
            max_depth=max_depth if max_depth is not None else tuned["max_depth"],
            learning_rate=learning_rate if learning_rate is not None else tuned["learning_rate"],
            subsample=subsample if subsample is not None else tuned["subsample"],
            colsample_bytree=colsample_bytree if colsample_bytree is not None else tuned["colsample_bytree"],
            min_child_weight=min_child_weight if min_child_weight is not None else tuned["min_child_weight"],
            reg_lambda=reg_lambda if reg_lambda is not None else tuned["reg_lambda"],
        )
        self.model = xgb.XGBClassifier(
            **params,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=random_state, early_stopping_rounds=early_stopping_rounds,
            n_jobs=1,   # see the OpenMP note at the top of this file -- avoid xgboost's
                        # own thread pool colliding with torch/BLAS in the same process
        )
        self.scaler = StandardScaler()

    def fit(self, df, y):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.fit_transform(X)

        # XGBClassifier has no class_weight= param -- balance via per-row
        # sample_weight instead (same fix as EarlyFusionModel/GradientBoostingClassifier).
        sample_weight = compute_sample_weight("balanced", y)

        # Hold out a random 15% of rows purely as an early-stopping signal
        # (not a test set -- it's still inside this fold's training data).
        n = len(X)
        rng = np.random.default_rng(42)
        idx = rng.permutation(n)
        cut = int(n * 0.85)
        train_idx, val_idx = idx[:cut], idx[cut:]

        if len(val_idx) < 5 or len(np.unique(y[val_idx])) < 2 or len(np.unique(y[train_idx])) < 2:
            # Too little data/class diversity for early stopping -- fit on everything.
            fallback = xgb.XGBClassifier(**{
                k: v for k, v in self.model.get_params().items() if k != "early_stopping_rounds"
            })
            fallback.fit(X, y, sample_weight=sample_weight)
            self.model = fallback
        else:
            self.model.fit(
                X[train_idx], y[train_idx],
                sample_weight=sample_weight[train_idx],
                eval_set=[(X[val_idx], y[val_idx])],
                sample_weight_eval_set=[sample_weight[val_idx]],
                verbose=False,
            )
        return self

    def predict_proba(self, df):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.transform(X)
        return self.model.predict_proba(X)

    def feature_importances(self):
        return dict(zip(FEATURE_COLUMNS, self.model.feature_importances_))


class CatBoostFusionModel:
    """CatBoost counterpart to XGBoostFusionModel/EarlyFusionModel -- ordered
    boosting (fits each tree on a permutation-restricted prefix of the data
    rather than the whole training set at once) is specifically designed to
    resist the overfitting that plain gradient boosting is prone to on small
    datasets, which is exactly this project's situation (~1,460 rows/fold).
    Same FEATURE_COLUMNS input as the other early-fusion models, so it's a
    direct comparison point in the model bake-off.
    """

    def __init__(self, iterations=400, depth=4, learning_rate=0.05, l2_leaf_reg=3.0,
                 random_state=42):
        if not _HAS_CATBOOST:
            raise ImportError("catboost is not installed. Run: pip install catboost "
                               "(it's in requirements.txt).")
        self.model = cb.CatBoostClassifier(
            iterations=iterations, depth=depth, learning_rate=learning_rate,
            l2_leaf_reg=l2_leaf_reg, loss_function="MultiClass",
            random_state=random_state, thread_count=1,  # see the OpenMP note at the top of this file
            verbose=False,
        )
        self.scaler = StandardScaler()

    def fit(self, df, y):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.fit_transform(X)
        sample_weight = compute_sample_weight("balanced", y)
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, df):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.transform(X)
        return self.model.predict_proba(X)

    def feature_importances(self):
        return dict(zip(FEATURE_COLUMNS, self.model.feature_importances_))


class LightGBMFusionModel:
    """LightGBM counterpart to XGBoostFusionModel -- leaf-wise (not
    level-wise) tree growth, generally the fastest of the boosted-tree
    libraries here. Same FEATURE_COLUMNS input, same class-imbalance
    handling via sample_weight as the other early-fusion models.
    """

    def __init__(self, n_estimators=400, max_depth=4, learning_rate=0.05,
                 num_leaves=15, reg_lambda=1.5, random_state=42):
        if not _HAS_LIGHTGBM:
            raise ImportError("lightgbm is not installed. Run: pip install lightgbm "
                               "(it's in requirements.txt).")
        self.model = lgb.LGBMClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
            num_leaves=num_leaves, reg_lambda=reg_lambda, random_state=random_state,
            n_jobs=1,  # see the OpenMP note at the top of this file
            verbose=-1,
        )
        self.scaler = StandardScaler()

    def fit(self, df, y):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.fit_transform(X)
        sample_weight = compute_sample_weight("balanced", y)
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, df):
        X = df[FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.transform(X)
        return self.model.predict_proba(X)

    def feature_importances(self):
        return dict(zip(FEATURE_COLUMNS, self.model.feature_importances_))


# --- DAI-XGBoost: the proposed model ---

DAI_FEATURE_COLUMNS = FEATURE_COLUMNS + ["dai", "dai_zscore", "dai_ewma_dev", "dai_roc7"]


class DAIXGBoostModel:
    """The proposed model: XGBoost trained on FEATURE_COLUMNS plus the
    engineered Disease Activity Index (fusion.compute_dai and its rolling
    stats -- dai/dai_zscore/dai_ewma_dev/dai_roc7, see fusion.build_fusion_table).
    Structurally identical to XGBoostFusionModel (same early-stopping split,
    same class-imbalance handling) so that model is the direct, controlled
    baseline for isolating DAI's effect: same algorithm family, same other
    17 features, the only difference is these 4 added DAI columns.

    Deliberately does NOT reuse XGBoostFusionModel's tuned
    xgboost_best_params.json -- those hyperparameters were tuned for a
    17-feature input, not this model's 21-feature one, so reusing them would
    misleadingly imply DAI-XGBoost had been separately tuned when it hasn't.
    Uses the same hand-picked _DEFAULT_XGB_PARAMS instead, for a fair,
    untuned-vs-untuned comparison against XGBoostFusionModel's own defaults.

    DAI's weights (how search/social/news z-scores are blended) come from
    outputs/dai_best_weights.json if src/tune_dai_weights.py has been run
    (see fusion._load_dai_weights) -- this model just consumes whatever
    `dai` column is already in the fusion table, same as every other model
    here consumes FEATURE_COLUMNS.
    """

    def __init__(self, early_stopping_rounds=30, random_state=42):
        if not _HAS_XGB:
            raise ImportError(
                "xgboost is not installed. Run: pip install xgboost "
                "(it's in requirements.txt)."
            )
        self.model = xgb.XGBClassifier(
            **_DEFAULT_XGB_PARAMS,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=random_state, early_stopping_rounds=early_stopping_rounds,
            n_jobs=1,  # see the OpenMP note at the top of this file
        )
        self.scaler = StandardScaler()

    def fit(self, df, y):
        X = df[DAI_FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.fit_transform(X)
        sample_weight = compute_sample_weight("balanced", y)

        # Same early-stopping-split pattern as XGBoostFusionModel.fit.
        n = len(X)
        rng = np.random.default_rng(42)
        idx = rng.permutation(n)
        cut = int(n * 0.85)
        train_idx, val_idx = idx[:cut], idx[cut:]

        if len(val_idx) < 5 or len(np.unique(y[val_idx])) < 2 or len(np.unique(y[train_idx])) < 2:
            fallback = xgb.XGBClassifier(**{
                k: v for k, v in self.model.get_params().items() if k != "early_stopping_rounds"
            })
            fallback.fit(X, y, sample_weight=sample_weight)
            self.model = fallback
        else:
            self.model.fit(
                X[train_idx], y[train_idx],
                sample_weight=sample_weight[train_idx],
                eval_set=[(X[val_idx], y[val_idx])],
                sample_weight_eval_set=[sample_weight[val_idx]],
                verbose=False,
            )
        return self

    def predict_proba(self, df):
        X = df[DAI_FEATURE_COLUMNS].fillna(0).values
        X = self.scaler.transform(X)
        return self.model.predict_proba(X)

    def feature_importances(self):
        return dict(zip(DAI_FEATURE_COLUMNS, self.model.feature_importances_))


# --- GRU sequence fusion (recurrent alternative to the transformer) ---

class GRUFusionNet(nn.Module):
    def __init__(self, n_features, hidden=24, num_layers=1, num_classes=3, dropout=0.3):
        super().__init__()
        # hidden=24 (down from 32) + an explicit dropout before the classifier
        # head -- PyTorch's GRU `dropout=` param only applies *between*
        # stacked layers, so with num_layers=1 it was silently doing nothing;
        # this dataset (~1,460 rows/fold) is small enough that the previous
        # 32-hidden, no-dropout GRU had more capacity than data to constrain it.
        self.gru = nn.GRU(
            n_features, hidden, num_layers=num_layers, batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        # x: (B, window, n_features)
        _, hn = self.gru(x)     # hn: (num_layers, B, hidden)
        out = self.dropout(hn[-1])  # final layer's last hidden state -> (B, hidden)
        return self.fc(out)


class GRUFusionModel:
    """Recurrent (GRU) counterpart to MultimodalTransformerFusion: identical
    7-day trailing-window construction over the same FEATURE_COLUMNS, but
    encoded with a gated recurrent unit instead of self-attention. Lets the
    ablation study answer "does attention actually help here, or would a
    plain recurrent encoder do just as well" rather than assuming it.
    """

    def __init__(self, hidden=24, epochs=15, batch_size=32, window_size=7, lr=0.01):
        self.window_size = window_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.scaler = StandardScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = GRUFusionNet(len(FEATURE_COLUMNS), hidden=hidden).to(self.device)

    def _make_sequences(self, df: pd.DataFrame) -> np.ndarray:
        # Same trailing-window construction as MultimodalTransformerFusion._make_sequences.
        # Relies on df already being sorted by (location, date) -- true for every
        # df this pipeline hands to a model (see fusion.build_fusion_table and
        # evaluate.run_group_kfold_cv, which only ever drops whole location
        # groups, preserving the (location, date) ordering).
        X_scaled = self.scaler.transform(df[FEATURE_COLUMNS].fillna(0).values)
        df_scaled = df.copy()
        df_scaled[FEATURE_COLUMNS] = X_scaled

        sequences = []
        for location, g in df_scaled.groupby("location"):
            g = g.sort_values("date")
            g_feats = g[FEATURE_COLUMNS].values
            n_rows = len(g_feats)
            for i in range(n_rows):
                start = max(0, i - self.window_size + 1)
                window = g_feats[start:i + 1]
                if len(window) < self.window_size:
                    pad_len = self.window_size - len(window)
                    pad = np.zeros((pad_len, len(FEATURE_COLUMNS)))
                    window = np.vstack([pad, window])
                sequences.append(window)
        return np.array(sequences)

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        self.scaler.fit(df[FEATURE_COLUMNS].fillna(0).values)
        X_seq = self._make_sequences(df)

        X_tensor = torch.tensor(X_seq, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=2e-4)
        class_weights = compute_class_weight_tensor(y).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        self.net.train()
        for epoch in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        X_seq = self._make_sequences(df)
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.net(X_tensor)
            proba = torch.softmax(logits, dim=1).cpu().numpy()
        return proba


# --- Spatio-temporal graph model: mixes cross-city signal, then recurs over time ---

def build_adjacency(locations):
    """Row-normalized inverse-distance adjacency matrix over the given
    locations, reusing fusion.py's real inter-city distance table so
    geographically closer cities influence each other more -- e.g. Bengaluru
    and Chennai (350km apart) should exchange more spatial signal than
    Bengaluru and Delhi (2060km apart)."""
    n = len(locations)
    adj = np.zeros((n, n), dtype=np.float32)
    for i, li in enumerate(locations):
        weights = np.array([
            0.0 if i == j else 1.0 / fus.get_distance(li, lj)
            for j, lj in enumerate(locations)
        ])
        if weights.sum() > 0:
            weights = weights / weights.sum()
        adj[i] = weights
    return adj


class GraphConvLayer(nn.Module):
    """One hop of graph convolution: each city's new embedding is a mix of
    its own features and a distance-weighted aggregate of every other
    city's features that same day."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.neigh_lin = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        # x: (B, N, in_dim), adj: (N, N)
        neigh = torch.matmul(adj, x)  # (B, N, in_dim) distance-weighted neighbor mix
        return torch.relu(self.self_lin(x) + self.neigh_lin(neigh))


class SpatioTemporalGNNNet(nn.Module):
    def __init__(self, n_features, d_model=16, gru_hidden=16, num_classes=3, dropout=0.3):
        super().__init__()
        self.gcn = GraphConvLayer(n_features, d_model)
        self.gru = nn.GRU(d_model, gru_hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(gru_hidden, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x, adj, target_idx):
        # x: (B, T, N, F) -- T trailing days, N cities, F features per city-day
        B, T, N, Fdim = x.shape
        x_flat = x.reshape(B * T, N, Fdim)
        h = self.gcn(x_flat, adj)                    # (B*T, N, d_model)
        h = h.reshape(B, T, N, -1)

        # Pull out the target city's (now spatially-mixed) sequence per sample
        idx = target_idx.view(B, 1, 1, 1).expand(B, T, 1, h.size(-1))
        target_seq = h.gather(2, idx).squeeze(2)      # (B, T, d_model)

        _, hn = self.gru(target_seq)                  # (1, B, gru_hidden)
        out = self.dropout(hn.squeeze(0))
        return self.fc(out)


class SpatioTemporalGNN:
    """Models cross-city disease spread instead of treating each city as an
    independent time series: at every day in the trailing window, a graph
    convolution mixes each city's signal with its geographic neighbors'
    (distance-weighted, via build_adjacency), *then* a GRU summarizes the
    target city's spatially-aware sequence over time.

    Leakage note on the leave-one-location-out CV in evaluate.run_group_kfold_cv:
    at fit() time this model caches a per-location feature pivot built only
    from the 4 training locations (never the held-out one). At predict_proba()
    time for the held-out location, its own concurrent-day features (from the
    test fold) are merged in -- exactly what a real multi-city dashboard would
    have (all cities' live signals at once), while the other cities' pivot
    still comes only from training data. No information about the held-out
    location's own historical label pattern leaks in; only its neighbors'
    concurrent signals do, which is the whole point of a spatial model.
    """

    LOCATIONS = ["Mumbai", "Delhi", "Bengaluru", "Kolkata", "Chennai"]

    def __init__(self, d_model=16, gru_hidden=16, epochs=15, batch_size=32,
                 window_size=7, lr=0.01):
        self.window_size = window_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.scaler = StandardScaler()
        self.adj = build_adjacency(self.LOCATIONS)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.adj_t = torch.tensor(self.adj, dtype=torch.float32, device=self.device)
        self.net = SpatioTemporalGNNNet(
            len(FEATURE_COLUMNS), d_model=d_model, gru_hidden=gru_hidden
        ).to(self.device)
        self._train_pivots = {}   # location -> DataFrame(date -> scaled features), from fit()

    def _pivot(self, df):
        X_scaled = self.scaler.transform(df[FEATURE_COLUMNS].fillna(0).values)
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        d[FEATURE_COLUMNS] = X_scaled
        return {
            loc: g.sort_values("date").set_index("date")[FEATURE_COLUMNS]
            for loc, g in d.groupby("location")
        }

    def _make_samples(self, df, pivots):
        F = len(FEATURE_COLUMNS)
        N = len(self.LOCATIONS)
        zero_vec = np.zeros(F, dtype=np.float32)

        def get_feat(loc, date):
            piv = pivots.get(loc)
            if piv is None or date not in piv.index:
                return zero_vec
            return piv.loc[date].values.astype(np.float32)

        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])

        samples, target_idx_list, keep_mask = [], [], []
        for _, row in d.iterrows():
            loc = row["location"]
            if loc not in self.LOCATIONS:
                keep_mask.append(False)
                continue
            keep_mask.append(True)
            window_dates = pd.date_range(end=row["date"], periods=self.window_size)
            window_tensor = np.zeros((self.window_size, N, F), dtype=np.float32)
            for t, wd in enumerate(window_dates):
                for n, loc_n in enumerate(self.LOCATIONS):
                    window_tensor[t, n, :] = get_feat(loc_n, wd)
            samples.append(window_tensor)
            target_idx_list.append(self.LOCATIONS.index(loc))

        return (np.array(samples), np.array(target_idx_list, dtype=np.int64),
                np.array(keep_mask, dtype=bool))

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        self.scaler.fit(df[FEATURE_COLUMNS].fillna(0).values)
        self._train_pivots = self._pivot(df)

        X_seq, target_idx, keep_mask = self._make_samples(df, self._train_pivots)
        y_kept = np.asarray(y)[keep_mask]

        X_tensor = torch.tensor(X_seq, dtype=torch.float32)
        idx_tensor = torch.tensor(target_idx, dtype=torch.long)
        y_tensor = torch.tensor(y_kept, dtype=torch.long)

        dataset = TensorDataset(X_tensor, idx_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=2e-4)
        # Weight against y_kept (the labels actually being trained on after
        # keep_mask filtering), not the raw y passed in.
        class_weights = compute_class_weight_tensor(y_kept).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        self.net.train()
        for epoch in range(self.epochs):
            for xb, ib, yb in loader:
                xb, ib, yb = xb.to(self.device), ib.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.net(xb, self.adj_t, ib)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.net.eval()

        # Merge this fold's own location(s) into the cached training pivots so
        # the target city's *own* concurrent signal is available, alongside
        # its (training-only) neighbors' signal.
        pivots = dict(self._train_pivots)
        pivots.update(self._pivot(df))

        X_seq, target_idx, keep_mask = self._make_samples(df, pivots)
        n_total = len(df)
        proba_out = np.full((n_total, 3), [1.0, 0.0, 0.0], dtype=np.float32)  # default: "no outbreak"

        if len(X_seq) == 0:
            return proba_out

        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
        idx_tensor = torch.tensor(target_idx, dtype=torch.long).to(self.device)

        with torch.no_grad():
            logits = self.net(X_tensor, self.adj_t, idx_tensor)
            proba = torch.softmax(logits, dim=1).cpu().numpy()

        proba_out[keep_mask] = proba
        return proba_out


# --- Ensemble: average the two strongest individual models ---

class EnsembleFusionModel:
    """Simple unweighted average of LateFusionModel and XGBoostFusionModel's
    predicted probabilities. These two are picked because they're this
    project's best performers on different metrics (late_fusion: best AUC;
    xgboost_fusion: best F1 / recall) and they make errors somewhat
    differently -- late_fusion is a meta-classifier over three separate
    per-modality logistic regressions, xgboost_fusion is a single tree
    ensemble over all features concatenated together -- so averaging them
    tends to cancel out some of each one's individual mistakes rather than
    just reinforcing the same bias. Falls back to late_fusion alone if
    xgboost isn't installed, so the pipeline doesn't hard-fail.
    """

    def __init__(self):
        self.late_fusion = LateFusionModel()
        self.xgboost_fusion = XGBoostFusionModel() if _HAS_XGB else None

    def fit(self, df, y):
        self.late_fusion.fit(df, y)
        if self.xgboost_fusion is not None:
            self.xgboost_fusion.fit(df, y)
        return self

    def predict_proba(self, df):
        proba = self.late_fusion.predict_proba(df)
        if self.xgboost_fusion is not None:
            proba = (proba + self.xgboost_fusion.predict_proba(df)) / 2.0
        return proba


# --- Stacked ensemble: a meta-learner over several base models' OOF predictions ---

class StackedEnsembleModel:
    """Stacked generalization over this project's strongest, most diverse base
    models -- a logistic-regression meta-learner trained on their predicted
    probabilities, instead of EnsembleFusionModel's fixed 50/50 average of just
    two. Base learners: LateFusionModel (linear meta-stack over per-modality
    logistic regressions), XGBoostFusionModel and EarlyFusionModel (two
    different gradient-boosted-tree formulations), GRUFusionModel (recurrent
    sequence model), and RandomForestFusionModel (bagged trees) -- five
    genuinely different inductive biases, so their mistakes are unlikely to be
    correlated. MultimodalTransformerFusion and SpatioTemporalGNN are
    deliberately left out: both currently have this project's worst lead-time
    detection rates (5/13 and 2/13 in lead_time_summary.csv), and with only
    ~1,460 rows per fold there isn't enough data for the meta-learner to
    reliably learn to down-weight two under-trained members instead of just
    absorbing their noise.

    Leakage note: a model's predict_proba on rows it was *fit* on is
    overconfident (the classic stacking pitfall), so the meta-learner's
    training features come from an inner leave-one-location-out CV over the
    training fold's own locations -- each base model only ever scores a
    location it wasn't trained on, mirroring the leakage-prevention approach
    evaluate.run_group_kfold_cv already uses for the outer CV. Base models are
    then refit on the *entire* training fold for use at predict_proba() time.
    """

    DEFAULT_BASE_CLASSES = [
        LateFusionModel, XGBoostFusionModel, EarlyFusionModel,
        GRUFusionModel, RandomForestFusionModel,
    ]

    def __init__(self, base_model_classes=None):
        classes = base_model_classes or self.DEFAULT_BASE_CLASSES
        # XGBoostFusionModel raises ImportError on construction if xgboost
        # isn't installed -- drop it rather than hard-failing the whole stack.
        self.base_model_classes = [c for c in classes if c is not XGBoostFusionModel or _HAS_XGB]
        self.base_models = [cls() for cls in self.base_model_classes]
        self.meta_model = LogisticRegression(max_iter=1000, class_weight="balanced")

    def _oof_meta_features(self, df, y):
        locations = df["location"].values
        unique_locs = df["location"].unique()
        n_models = len(self.base_model_classes)
        oof = np.zeros((len(df), n_models * 3))

        for held_out in unique_locs:
            train_idx = np.where(locations != held_out)[0]
            test_idx = np.where(locations == held_out)[0]
            train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
            y_train = y[train_idx]

            for m_i, cls in enumerate(self.base_model_classes):
                model = cls()
                model.fit(train_df, y_train)
                oof[test_idx, m_i * 3:(m_i + 1) * 3] = model.predict_proba(test_df)

        return oof

    def fit(self, df, y):
        y = np.asarray(y)
        meta_X = self._oof_meta_features(df, y)
        self.meta_model.fit(meta_X, y)

        # Refit each base model on the full training fold for predict-time use.
        self.base_models = []
        for cls in self.base_model_classes:
            model = cls()
            model.fit(df, y)
            self.base_models.append(model)
        return self

    def predict_proba(self, df):
        meta_X = np.column_stack([model.predict_proba(df) for model in self.base_models])
        return self.meta_model.predict_proba(meta_X)
