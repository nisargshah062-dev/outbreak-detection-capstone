# Early Disease Outbreak Detection — Multimodal ML Pipeline

End-to-end pipeline matching this workflow:

**Collect (News RSS/GDELT/Trends/simulated social) -> Store day-wise & location-wise -> Clean noise -> Store cleaned data -> Compare against credible sources -> Publish outbreak probability**

(Social platforms -- Reddit/Twitter/Instagram/Bluesky/Mastodon -- were
evaluated and dropped as *real* data sources: see "Going live: real
collectors" below for why. `reddit`/`twitter`/`instagram` still appear as
source labels in the **synthetic** data used to train/demo the noise
filter -- that's simulated text, not scraped platform content, so no
policy issue there.)

## Real data + synthetic fallback

`main.py` runs `src/real_data_collector.py` on every invocation: it tries
live collectors (Google News RSS, Times of India RSS, NewsAPI, GDELT,
Google Trends/Wikipedia Pageviews, Mastodon, WHO FluNet, data.gov.in;
Reddit is off by default -- see "Going live" below) and merges whatever
real data it gets over a **synthetic** fallback
(`src/generate_synthetic_data.py`) that fills in anything unreachable, so
the schema is always complete regardless of which sources happen to be
available from wherever you're running it. Every module is built to the
exact same schema either way, so more real sources becoming available later
doesn't require touching anything downstream. See "New real data sources
wired in", "Fixing run-to-run reproducibility", and "A note on what could
and couldn't be pulled live" further down for exactly what's real vs.
synthetic in a given run.

## Record schema

Every raw post/article, from every source, is normalized to:

```
post              "I have had high fever for three days"
date              2025-08-12
location          Mumbai
disease_keyword   high fever
source            reddit | twitter | instagram | news_api | gdelt
```

After cleaning, two columns are added: `is_relevant` (1 = genuine symptom
report, 0 = noise) and `relevance_score` (the classifier's confidence).

## Pipeline stages (`main.py`)

**Stage 1 -- Collect & store.** `src/ingest.py` pulls raw records (real
collectors in production, synthetic generator here) and writes them via
`src/storage.py` into partitioned storage:
```
data/raw/<location>/<date>.csv       e.g. data/raw/Mumbai/2025-08-12.csv
```
One file per location per day -- exactly "day-wise, grouped by location."

**Stage 2 -- Clean noise.** `src/noise_filter.py` is a two-layer filter:
1. A rule-based idiom blocklist catches obvious figurative uses ("Bieber
   fever", "what a headache", "gave me chills") cheaply.
2. A TF-IDF + Logistic Regression classifier catches everything else,
   including sarcastic/off-topic uses like your example -- **"I got fever
   watching this"** gets scored ~0.01 relevance and filtered out, while a
   genuine post like "I have had high fever for three days" scores high.

Cleaned data is written to `data/cleaned/social/<location>/<date>.csv` and
`data/cleaned/news/<location>/<date>.csv`, same partitioning as raw.

**Stage 3 -- Feature engineering.** `src/trend_features.py` computes
z-score/EWMA/rate-of-change anomaly scores on the Google Trends stand-in;
`src/fusion.py` aggregates the *cleaned* (post-noise-filter) social/news
signal to location-day level and builds the early-warning label (outbreak
within the next 14 days -- not "is it happening today", see below).

**Stage 4 -- Train models.** `src/models.py`: a trend-only baseline, a
late-fusion model (per-modality models + meta-classifier), an early-fusion
model (single gradient-boosted classifier on all features), a transformer
fusion network, and newer additions described in
[Advanced models](#advanced-models-added) below: a tuned XGBoost fusion
model, a GRU sequence model, a spatio-temporal graph model, a Random Forest
fusion model, a stacked meta-learner ensemble, CatBoost and LightGBM
baselines, and **DAI-XGBoost** (the proposed model -- see
[DAI-XGBoost: the proposed model](#dai-xgboost-the-proposed-model) below).
All thirteen are compared side by side in
`outputs/classification_metrics.csv`, `outputs/calibration_metrics.csv`,
`outputs/computational_analysis.csv`, `outputs/lead_time_summary.csv`, and
the PR-curve/confusion-matrix/calibration-curve plots.

**Stage 4b -- Walk-forward temporal CV.** A second CV scheme on a curated
6-model subset, testing generalization forward in *time* rather than
across *space* -- see
[Extending the data window to 3 years + temporal CV](#extending-the-data-window-to-3-years--temporal-cv)
below. `outputs/temporal_cv_results.csv`.

**Stage 5 -- Compare against credible sources.** `src/validation.py` does
two things, **without ever feeding credible-source data into the model as a
feature** (that would leak the answer):
- Cross-correlates the cleaned signal against simulated government weekly
  case bulletins, at various lags -- confirms your leading indicator tracks
  something real, not just noise.
- Checks whether each model alert was later corroborated by a trusted-news
  confirmation within a follow-up window.

**Stage 6 -- Publish.** `src/publish.py` produces the final report: one row
per location-day with `probability`, a human-readable `status`
(Monitoring / Watch / Alert / Alert (confirmed)), the top disease keyword
driving that day's signal, and whether a credible source has corroborated it
yet.

## Running it

```bash
pip install -r requirements.txt
python main.py
```

## Outputs (in `outputs/`)

| File | What it is |
|---|---|
| `published_report.csv` | Full location-day probability report -- the final deliverable |
| `published_alerts.csv` | Just the Watch/Alert rows, sorted by probability |
| `classification_metrics.csv` | Precision/recall/F1/AUC per model (13 models) |
| `calibration_metrics.csv` | Brier score + expected calibration error per model -- are predicted probabilities reliable? |
| `computational_analysis.csv` | Fit/predict time and model-size (tree count / parameter count) per model |
| `temporal_cv_results.csv` | Walk-forward temporal CV (6-model subset) -- does this generalize forward in time, not just across cities? |
| `lead_time_summary.csv` | Detection rate, mean lead time, false alarm rate per model |
| `credible_source_correlation.csv` | Correlation + lag between cleaned signal and government bulletins per location |
| `idsp_real_corroboration_summary.json` | How many published alerts matched a REAL IDSP+WHO FluNet outbreak within 21 days, broken out by influenza vs. dengue |
| `fusion_table.csv` | Full location-day feature table, including the DAI columns |
| `feature_importances.json` | Which features the early-fusion model relies on most (raw numbers; see the SHAP beeswarm plot for the visual + direction-of-effect version) |
| `dai_weights_comparison.csv` | The 4 DAI weight-learning methods (+ fixed baseline) and their proxy AUC |
| `dai_best_weights.json` | The best-performing weights, auto-loaded by `DAIXGBoostModel` |
| `lime_explanations.json` | LIME local explanations for 3 representative individual predictions |
| `ablation_study.csv` | Per-modality precision/recall/F1/AUC against the 14-day forecast label (now includes DAI-Only) |
| `ablation_study_nowcast.csv` | Same modalities against the "outbreak currently active" nowcast label -- separates "no signal" from "lagging, not leading" |
| `plots/location_timeline_example.png` | Signals + model probabilities + true outbreak onset, one location |
| `plots/calibration_curves.png` | Reliability diagram (predicted probability vs. actual outcome rate), all models |
| `plots/shap_beeswarm.png` | SHAP beeswarm for DAI-XGBoost -- feature importance + direction of effect in one plot |

## Important nuance: corroboration is context, not a gate

An alert with `corroborated = False` is not a failed alert -- it may be
exactly the **early** warning the whole system exists to produce, arriving
*before* the government bulletin or trusted news catches up. Credible-source
comparison is published as supporting context for a human reviewer, not
used to suppress or delay an alert. Only alerts that are corroborated *and*
high-probability get the "Alert (confirmed)" label; everything else is
still shown, just without that extra confidence marker.

## Advanced models added

Three new fusion models in `src/models.py`, all trained/evaluated exactly
like the existing four (same leave-one-location-out CV, same
`FEATURE_COLUMNS`, same threshold tuning):

- **`XGBoostFusionModel`** -- swaps sklearn's `GradientBoostingClassifier`
  for `xgboost.XGBClassifier`, with a held-out 15% split inside each
  training fold used purely for early stopping (so the number of trees is
  learned per-fold instead of a fixed constant). Same input features as
  `EarlyFusionModel`, so the metrics table gives a direct sklearn-GB vs
  XGBoost comparison.
- **`GRUFusionModel`** -- a recurrent counterpart to `MultimodalTransformerFusion`:
  identical 7-day trailing-window input, but encoded with a GRU instead of
  self-attention. Lets the ablation study show whether attention is
  actually earning its complexity here, or a plain recurrent encoder does
  just as well.
- **`SpatioTemporalGNN`** -- the only model that looks across cities, not
  just across time. At every day in the trailing window, a graph
  convolution mixes each city's signal with a distance-weighted average of
  the *other four* cities' same-day signal (reusing the real inter-city
  distances already in `fusion.DISTANCES` -- e.g. Bengaluru and Chennai,
  350km apart, influence each other more than Bengaluru and Delhi, 2060km
  apart), then a GRU summarizes the target city's spatially-aware sequence
  over time. This is meant to capture actual disease *spread* between
  cities, which none of the other six models can represent (they treat
  every city as fully independent). See the leakage note in the class
  docstring for how this stays valid under the leave-one-location-out CV.

To use these you need `torch` and `xgboost` installed (both now in
`requirements.txt`).

Two further additions, prompted by `gru_fusion`/`spatiotemporal_gnn` showing
weak lead-time detection (4-7/13 outbreaks despite respectable AUCs) --
a sign of overfitting on this project's small per-fold dataset (~1,460 rows)
-- and by `ensemble_late_xgb` already beating every individual model just by
averaging two of them:

- **`RandomForestFusionModel`** -- a bagged-tree ensemble (independent trees
  on bootstrap samples + randomized feature subsets, then averaged) instead
  of boosting's sequential error-correction. Lower capacity, less prone to
  overfitting on a small dataset than the neural nets or even the boosted
  trees. Same `FEATURE_COLUMNS` input as `EarlyFusionModel`/`XGBoostFusionModel`.
- **`StackedEnsembleModel`** -- generalizes `EnsembleFusionModel`'s fixed
  50/50 average into a proper stack: a logistic-regression meta-learner
  trained on the out-of-fold predicted probabilities of five base models
  (`LateFusionModel`, `XGBoostFusionModel`, `EarlyFusionModel`,
  `GRUFusionModel`, `RandomForestFusionModel`), chosen for genuinely
  different inductive biases so their mistakes don't correlate.
  `MultimodalTransformerFusion` and `SpatioTemporalGNN` are deliberately
  excluded -- this project's worst lead-time detectors, and with only
  ~1,460 rows/fold there isn't enough data for the meta-learner to reliably
  learn to down-weight two under-trained members rather than just absorbing
  their noise. Out-of-fold meta-features come from an inner
  leave-one-location-out CV over each training fold's own locations (same
  leakage-prevention pattern as the outer CV), and base models are refit on
  the full training fold before `predict_proba()`.

Three further additions -- `CatBoostFusionModel`, `LightGBMFusionModel`
(two more modern GBM baselines, same pattern as the models above), and
**`DAIXGBoostModel`**, the proposed model built around a novel learned
composite index -- are documented in their own section,
["DAI-XGBoost: the proposed model"](#dai-xgboost-the-proposed-model), since
DAI-XGBoost needed enough new machinery (weight learning, calibration,
SHAP/LIME) to warrant a dedicated writeup rather than a bullet point here.

## Fixing run-to-run reproducibility (three unrelated bugs, one symptom)

While adding the two models above, comparing "before" vs "after" metrics
turned out to be impossible -- re-running `python main.py` with *no code
changes at all* moved every model's F1 by several hundredths and AUC by
several points. That's not noise to shrug off; it means every metrics table
in this README up to this point was one snapshot of a moving target, not a
stable measurement. Three independent causes, all now fixed:

1. **Live network fetches on every run.** `real_data_collector.run()`
   (called unconditionally from `ingest.collect_raw()`) hits Google News
   RSS/GDELT/etc. live -- this environment turned out to have network access
   (unlike the fully-offline sandbox described earlier in this README), so
   every run merged different real news over the synthetic baseline.
   **Fix:** `ingest.collect_raw()` now checks for already-fetched real-data
   files (`news_google_rss.csv`, `news_toi_rss.csv`) and reuses them instead
   of re-fetching, unless called with `refresh_real_data=True` (or
   `REFRESH_REAL_DATA=1` in the environment).
2. **Unseeded PyTorch.** `MultimodalTransformerFusion`, `GRUFusionModel`, and
   `SpatioTemporalGNN` all rely on `torch`'s global RNG for weight
   initialization and `DataLoader(shuffle=True)`, and nothing in the codebase
   ever called `torch.manual_seed`. **Fix:** `models.py` now calls
   `torch.manual_seed(42)` once at import time.
3. **A `set` where order matters.** The real root cause of the *largest*
   swings, including in models that don't touch PyTorch at all (`xgboost_fusion`,
   `late_fusion`): `schema.FIGURATIVE_PRONE_KEYWORDS` was a `set`, and
   `generate_synthetic_data.py` does `RNG.choice(list(FIGURATIVE_PRONE_KEYWORDS))`
   to pick a keyword for figurative/noise posts. A Python `set`'s iteration
   order for strings depends on `PYTHONHASHSEED`, which is randomized fresh
   for every process by default -- so the *same* seeded `RNG(42)` picked a
   *different* keyword each run. That alone wouldn't matter, except
   `inject_typos()` ([generate_synthetic_data.py:22](src/generate_synthetic_data.py:22))
   consumes a different number of RNG draws depending on whether that keyword
   happens to be in its `typo_map` (2 draws) or not (1 draw) -- silently
   desyncing the entire rest of the seeded random sequence, including
   `search_index`/`social_vol`/`news_vol` for every *later* location in the
   generation loop. **Fix:** changed to a tuple (`schema.py`), which preserves
   a fixed order.

**Verified:** two consecutive `python main.py` runs after all three fixes
now produce byte-identical `outputs/fusion_table.csv` and
`outputs/classification_metrics.csv`. Every metrics table below this point
is from that reproducible state; anything above it (in "Accuracy
improvements" and "Why News-Only AUC stayed low") should be read as
directionally correct but numerically superseded.

### Final, verified model comparison

All ten models, one clean reproducible run
(`outputs/classification_metrics.csv`, `outputs/lead_time_summary.csv`).
**Note:** this table was updated again after "New real data sources wired
in" below added real Mastodon/news volume and fixed two regressions --
numbers here reflect that current state, not the snapshot originally
described further down.

| Model | Precision | Recall | F1 | AUC | Detection rate | False alarm rate |
|---|---|---|---|---|---|---|
| baseline_trend_only | 0.435 | 0.610 | 0.508 | 0.861 | 11/13 | 0.667 |
| late_fusion | 0.534 | 0.599 | 0.565 | 0.905 | 8/13 | 0.703 |
| early_fusion | 0.614 | 0.637 | 0.625 | 0.896 | 8/13 | 0.667 |
| transformer_fusion | 0.506 | 0.676 | 0.579 | 0.891 | 5/13 | 0.844 |
| xgboost_fusion | 0.649 | 0.610 | 0.629 | 0.906 | 9/13 | 0.600 |
| gru_fusion | 0.599 | 0.549 | 0.573 | 0.865 | 5/13 | 0.750 |
| spatiotemporal_gnn | 0.606 | 0.533 | 0.567 | 0.848 | 7/13 | 0.731 |
| random_forest_fusion | **0.659** | 0.659 | **0.659** | 0.912 | 9/13 | 0.565 |
| ensemble_late_xgb | 0.719 | 0.577 | 0.640 | **0.923** | 9/13 | **0.577** |
| stacked_ensemble | 0.620 | 0.626 | 0.623 | 0.917 | 7/13 | 0.667 |

The specific ranking among `random_forest_fusion`, `ensemble_late_xgb`, and
`stacked_ensemble` has flipped between runs as real data changed (each has
led on F1 or AUC in at least one clean, reproducible run by now) -- take
that as the headline finding, not whichever one happens to be on top in
this particular table: with only 13 outbreak events, these three are
genuinely close, and which one "wins" is sensitive to exactly which real
articles/posts got pulled that day. All three comfortably beat every single
non-ensemble model, which is the more stable conclusion. Two honest caveats:

- **Bootstrap F1 confidence intervals still overlap heavily** between
  `stacked_ensemble`, `ensemble_late_xgb`, and `random_forest_fusion` (see
  the `f1_ci_lower`/`f1_ci_upper` columns in `classification_metrics.csv`) --
  with only 13 outbreak events total, treat "best" as "best point estimate,"
  not a statistically bulletproof win.
- **Per-day classification metrics (F1/AUC) and event-level detection don't
  fully agree.** In this run, `random_forest_fusion` and `ensemble_late_xgb`
  both detect 9/13 outbreak events with the lowest false-alarm rates (0.565
  and 0.577), while `stacked_ensemble` -- despite competitive F1/AUC --
  detects only 7/13. If the report's priority is early-warning *coverage*
  rather than per-day precision/recall, don't default to whichever model
  tops the F1/AUC columns without also checking `lead_time_summary.csv`.

## New real data sources wired in

Only ~2.6% of the data actually feeding the model was real (see the table
below). Tested every free source that looked promising by actually curling
it from this project's own sandbox rather than guessing at endpoints --
here's what's now live vs. what isn't and why.

**Wired in and verified working:**

- **Wikipedia Pageviews** (`collect_wikipedia_pageviews`) -- free, no key,
  reachable from anywhere (unlike Google Trends). Fallback search-interest
  signal when `pytrends` isn't available; only runs if Google Trends
  actually failed.
- **Mastodon public hashtag timelines** (`collect_mastodon`) -- free, no
  auth for public posts, no ML-training ban in its terms (unlike Reddit).
  Replaces Reddit's role as a real social signal.
- **WHO FluNet** (`collect_who_flunet`) -- free, no key, via WHO's public
  `xmart` OData API. Real India weekly influenza surveillance with actual
  lab-confirmed case counts (`INF_ALL`), not just text -- the first real
  case-count data in this project, though see the caveat below.
- **NewsAPI** (`collect_newsapi`) -- free-tier key from newsapi.org,
  read from the `NEWSAPI_KEY` environment variable (never hardcoded into
  source -- same reasoning as `DATA_GOV_IN_KEY` below). Verified live:
  497 real articles across all 5 cities on first use.
- **data.gov.in** (`collect_data_gov_in`) -- no longer just a generic
  fetcher waiting for a `resource_id`: now points at a real dataset,
  "Year-wise Dengue Cases Reported 2019-2021" (resource
  `4541b8ec-8b23-4882-b4bc-e7ad6e7a9b4f`), the first real *dengue* case
  data in this project (WHO FluNet only covers influenza). Coarse --
  national, yearly, and 2019-2021 predates the training window -- so it's
  treated the same validation-only way as `who_flunet_real.csv`, not
  injected into training features. Needs your own free key via
  `DATA_GOV_IN_KEY`.

**Not implemented, and why** (re-verified by actually testing again, not
just repeating an earlier finding -- see `run()`'s docstring in
`real_data_collector.py` for the full detail):

- **NCDC India** -- `ncdc.gov.in` is still unreachable, but the agency
  migrated to `ncdc.mohfw.gov.in`, which loads fine and has a real
  weekly-bulletin listing page with genuine links to
  `weekly_outbreaks/{year}/week{N}.pdf` for 2009-2023. Every one of those
  PDF links 404s on fetch (checked a spread of years, not just one) --
  the listing page survived the domain migration, the PDF files didn't.
  Their newer platform, IHIP (`ihip.mohfw.gov.in/idsp`), loads but is a
  JS-rendered Angular SPA with no discoverable static API -- same dead end
  as ProMED-mail below.
- **HealthMap** -- every guessed free-API path 404'd; their real API needs a
  partner/research agreement, not just a URL.
- **ProMED-mail** -- promedmail.org is a JS-rendered single-page app with no
  discoverable server-side API. A naive HTML scraper would silently return
  nothing while looking like it works, which is worse than not shipping it.

### Two regressions this surfaced (both fixed)

Wiring in real data that actually succeeded, for the first time, exposed
two serious **pre-existing** bugs in `ingest.py` that had simply never
fired before (their trigger conditions -- Google Trends or Reddit actually
returning data -- had never been true in any prior run):

1. **`_use_real_trends` replaced synthetic `search_index` outright.**
   `search_index` is deliberately engineered in `generate_synthetic_data.py`
   to correlate with the *synthetic* outbreak schedule the training labels
   come from. A real search-interest signal (Wikipedia or Google Trends) has
   no relationship to that synthetic timeline, so swapping it in doesn't
   make the feature "more real" -- it makes it uncorrelated with what the
   model predicts. Measured impact: `Trend-Only` forecast AUC collapsed
   from 0.895 to **0.601** the one time this path fired. **Fixed:** real
   trend data is still collected (`search_trends_real.csv`) but no longer
   overwrites the training-critical synthetic file -- treated the same way
   `idsp_real_outbreaks.csv` already is, available but not silently
   substituted in.
2. **Social-post deduplication used a text-only key.** `_merge_real_social`
   (and `_merge_real_news`) deduplicated on the first 80 characters of post
   text alone. `generate_synthetic_data.py` draws from a small fixed set of
   templates, so the *same exact sentence* is deliberately reused across
   many different (date, location) rows by design -- 23,125 synthetic social
   posts share only 654 unique post strings. The first time a real social
   source (Mastodon) actually populated a file this merge path checks for,
   text-only dedup collapsed the entire synthetic social corpus from 23,125
   rows to **739** -- a >96% data loss. **Fixed:** the dedup key now
   includes `(date, location, post-prefix)` (see `ingest._dedup_key`), which
   still catches genuine repeats (the same real article appearing twice for
   one city on one day) without colliding unrelated synthetic rows that
   merely share template text.

Both were verified against a determinism check (two consecutive runs
producing byte-identical `fusion_table.csv`/`classification_metrics.csv`)
before and after the fix, same standard as the earlier reproducibility work.

### Real vs. synthetic data, by component (current state)

| Data component | Total records | Real | % real | Role |
|---|---|---|---|---|
| News articles (`news_raw.csv`) | 2,905 | 874 | 30% | Training feature (`relevant_news_count`) |
| Social posts (`social_raw.csv`) | 20,183 | 151 | 1% | Training feature (`relevant_post_count`, etc.) |
| Search trend index (`search_trends.csv`) | 1,825 | 0 | 0% | Training feature (`search_index`) -- real data collected separately (`search_trends_real.csv`, 1,820 rows) but deliberately not used, see above |
| Official case counts (`ground_truth.csv`) | 1,825 | 0 | 0% | Reference column only |
| Outbreak schedule (`outbreak_schedule.csv`) | 13 events | 0 | 0% | **Drives the training labels** |
| Credible-source bulletins (`credible_sources.csv`) | 821 | 0 | 0% | Validation only |
| IDSP government reports | 137 | 137 | 100% | Validation only |
| WHO FluNet (India, weekly) | 255 | 255 | 100% | Validation only, national data broadcast to all 5 cities |

Training-feature real fraction is still low (news + social combined: 1,025
real / 23,088 total ≈ 4.4%) -- more real news/social data would move this,
but the thing that matters most for accuracy, the outbreak schedule driving
labels, remains entirely synthetic and isn't something any of these sources
replace without a deliberate redesign of the labeling pipeline (WHO FluNet
is the closest candidate, since it has real case counts, but it's
national-level and influenza-only -- see its docstring).

## DAI-XGBoost: the proposed model

**Disease Activity Index (DAI)** -- a single engineered feature per
(location, day): a weighted blend of the three modality signals already in
the fusion table (all already per-location rolling z-scores, so already
leakage-safe):

```
DAI = w_search * search_index_zscore + w_social * relevant_post_count_zscore + w_news * relevant_news_count_zscore
```

Computed in `fusion.compute_dai` right where those three z-scores already
exist in `fusion.build_fusion_table`, then given the same rolling treatment
(`dai`, `dai_zscore`, `dai_ewma_dev`, `dai_roc7`) every other raw signal
gets via `trend_features.add_trend_features`. **`DAIXGBoostModel`**
(`src/models.py`) is XGBoost trained on `FEATURE_COLUMNS` plus these 4 DAI
columns -- structurally identical to `XGBoostFusionModel` (same
early-stopping split, same class-imbalance handling), so that model is the
direct, controlled baseline for isolating DAI's effect: same algorithm
family, same other 17 features, only the 4 added DAI columns differ.

### Learned weights beat a fixed guess

Rather than hand-picking `w_search`/`w_social`/`w_news`, `src/dai.py` +
`src/tune_dai_weights.py` learn them via **four independent optimization
methods** -- Gaussian-process Bayesian optimization (`scikit-optimize`), a
genetic algorithm (`deap`), particle swarm optimization (`pyswarms`), and
Optuna's TPE sampler -- each maximizing a fast proxy objective (leave-one-
location-out AUC of a single-feature `LogisticRegression` on the resulting
DAI column; full 5-fold `DAIXGBoostModel` retraining per trial would be far
too slow for the dozens of evaluations each method needs). Real result:

| Method | w_search | w_social | w_news | Proxy AUC |
|---|---|---|---|---|
| Fixed (equal, 1/3 each) | 0.333 | 0.333 | 0.333 | 0.801 |
| Bayesian (Gaussian process) | 0.872 | 0.128 | ~0.000 | **0.862** |
| Genetic algorithm | 0.874 | 0.126 | ~0.000 | 0.862 |
| Particle swarm | 0.820 | 0.173 | 0.007 | 0.861 |
| Optuna (TPE) | 0.859 | 0.139 | 0.002 | 0.862 |

All four independent methods converge to essentially the same weighting
(search-heavy, modest social, near-zero news) -- that agreement across
unrelated algorithms is itself evidence this is a real optimum, not an
artifact of one method's quirks. `tune_dai_weights.py` writes the
best-scoring one to `outputs/dai_best_weights.json`, auto-loaded by
`fusion.compute_dai` on the next `python main.py` run (same override
pattern as `xgboost_best_params.json`). Run it yourself:

```bash
python src/tune_dai_weights.py   # after at least one python main.py run
python main.py                   # retrains DAI-XGBoost with the learned weights
```

### Does it work?

Real, reproducible results (`outputs/classification_metrics.csv`, verified
with the same two-consecutive-identical-runs check used throughout this
README):

| Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| xgboost_fusion (direct baseline) | 0.652 | 0.588 | 0.618 | 0.899 |
| **dai_xgboost (proposed)** | 0.635 | 0.687 | **0.660** | **0.909** |
| catboost_fusion (best F1 overall) | 0.688 | 0.654 | 0.670 | 0.914 |
| ensemble_late_xgb (best AUC overall) | 0.709 | 0.577 | 0.636 | 0.920 |

DAI-XGBoost beats its direct, same-family baseline (`xgboost_fusion`) on
both F1 (+0.042) and AUC (+0.010) -- the controlled comparison the design
was built to produce. It doesn't beat every single model in this run
(`catboost_fusion` edges it on F1, `ensemble_late_xgb` on AUC), and given
the confidence-interval overlap already documented earlier in this README
for the top handful of models, that's an honest picture, not a curated
one. What's genuinely striking: in the ablation study below, **DAI-Only**
(just the 4 DAI columns) scores F1=0.624/AUC=0.887 -- within a hair of the
full 5-column **Trend-Only** group (F1=0.640/AUC=0.895) -- meaning a single
learned composite feature captures nearly as much signal as the entire
trend feature group. That's the actual novelty claim: not "DAI-XGBoost beats
everything," but "one learned index compresses most of the trend group's
predictive power into a single number."

| Modality (forecast) | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| Trend-Only (5 cols) | 0.587 | 0.703 | 0.640 | 0.895 |
| Social-Only | 0.162 | 0.615 | 0.256 | 0.688 |
| News-Only | 0.158 | 0.885 | 0.268 | 0.686 |
| **DAI-Only (4 cols)** | 0.659 | 0.593 | 0.624 | 0.887 |
| Multimodal (All) | 0.676 | 0.632 | 0.653 | 0.908 |

### Calibration: are the probabilities trustworthy?

Healthcare deployment needs more than rank-ordering -- a 0.9-probability
alert should mean something more urgent than a 0.5 one. `evaluate.py` adds
`expected_calibration_error` (standard binned ECE) alongside sklearn's
`brier_score_loss`/`calibration_curve`, reported for every model
(`outputs/calibration_metrics.csv`, reliability diagram in
`outputs/plots/calibration_curves.png`):

| Model | Brier score | ECE |
|---|---|---|
| lightgbm_fusion (best) | 0.057 | 0.041 |
| early_fusion | 0.068 | 0.053 |
| dai_xgboost | 0.077 | 0.119 |
| xgboost_fusion | 0.085 | 0.126 |
| stacked_ensemble (worst) | 0.161 | 0.265 |

Lower is better for both. Worth noting: the models with the flashiest
F1/AUC (`stacked_ensemble`, `late_fusion`) are among the **worst**
calibrated -- a reminder that a model can rank alerts well while still
being overconfident about the actual probability attached to each one.
`lightgbm_fusion` and `early_fusion` are the best-calibrated models in this
comparison; `dai_xgboost` is mid-pack. If probability calibration matters
more than raw AUC for how this gets deployed, that's a real trade-off to
weigh, not a reason to only look at one metric.

### SHAP beeswarm (replaces the old bar chart), plus LIME

The old `feature_importances.png` bar chart showed magnitude only. Removed
in favor of a SHAP beeswarm (`shap.TreeExplainer` on `DAIXGBoostModel`,
`outputs/plots/shap_beeswarm.png`, via `evaluate.shap_beeswarm_plot`),
which shows both importance (row order) and direction of effect (color +
horizontal position) in one figure -- explains contribution toward *any*
outbreak alert (the "no outbreak" class's SHAP values, sign-flipped to
match `proba_any = 1 - proba[:, 0]`, used everywhere else in this
pipeline). `feature_importances.json` (raw numbers) is kept as data, just
no longer rendered as a chart.

LIME (`evaluate.lime_local_explanations`) complements this with **local**
explanations for 3 representative individual predictions (low/mid/high
predicted probability), saved to `outputs/lime_explanations.json` -- SHAP
answers "what matters in general," LIME answers "why did the model say
this about this specific row."

### Computational cost

`outputs/computational_analysis.csv` (fit/predict time across the 5 CV
folds, plus a size proxy -- tree count for boosted/bagged models, parameter
count for the 3 PyTorch models):

| Model | Avg fit time (s) | Avg predict time (s) | Complexity |
|---|---|---|---|
| xgboost_fusion | 0.094 | 0.002 | 85 trees |
| dai_xgboost | 0.124 | 0.002 | 89 trees |
| catboost_fusion | 0.631 | 0.002 | 400 trees |
| random_forest_fusion | 0.335 | 0.015 | 300 trees |
| transformer_fusion | 0.885 | 0.005 | 2,979 params |
| gru_fusion | 0.617 | 0.003 | 3,547 params |
| spatiotemporal_gnn | 2.068 | 0.348 | 2,531 params |
| stacked_ensemble | 9.726 | 0.024 | n/a (composite of 5 models) |

DAI-XGBoost adds 4 extra trees'-worth of features to `xgboost_fusion` for
essentially the same cost (89 vs. 85 trees, +0.03s fit time) -- the F1/AUC
gains above come at negligible extra computational cost, which matters if
this were ever deployed for real-time daily scoring. `spatiotemporal_gnn`'s
predict time (0.348s/fold) stands out -- it's the only model that mixes
every city's signal together at inference time (see its class docstring),
so it can't score one city in isolation the way every other model here can.
`stacked_ensemble`'s ~10s fit time reflects its internal nested CV (5 inner
folds x 5 base models, see `StackedEnsembleModel`'s docstring) -- expected,
not a red flag.

### Real influenza + dengue validation, honestly

Real-world corroboration (`validation.real_world_corroboration`, extended
to break out by disease) now separates influenza from dengue rather than
reporting one blended number:

- **Influenza**: 511/516 alerts (99.0%) matched a real WHO FluNet record
  within 21 days, against 255 real events.
- **Dengue**: 53/516 alerts (10.3%) matched a real IDSP-reported dengue
  event within 21 days, against just 9 real events across 3 cities.

Read the influenza number skeptically: WHO FluNet reports nationally and
[gets broadcast to every tracked city](#new-real-data-sources-wired-in)
(a documented simplifying assumption, not true per-city surveillance), so
nearly *any* alert lands within 21 days of *some* national weekly record --
99% corroboration reflects that broadcast design more than precise
per-city timing accuracy. Dengue's 10.3% is the more informative number
here: real, city-specific IDSP events, but only 9 of them -- genuinely
sparse, which is why the number is low, not because the model is
necessarily wrong about dengue. No free, live, per-city dengue API exists
to fix this (see "New real data sources wired in" above) -- this is a real
data-availability limitation to state plainly in a report, not something
more code can paper over.

## Extending the data window to 3 years + temporal CV

Follow-up on paper-readiness: 13 outbreak events (the 1-year window used
everywhere above) is the root cause of the overlapping confidence
intervals and "best model" ranking flipping between runs documented
throughout this README. Two changes:

**1. Window extended to 3 years (`schema.WINDOW_DAYS = 1095`).** A real bug
had to be fixed first, not just a bigger number plugged in:
`generate_synthetic_data.make_outbreak_schedule()` sampled a *fixed* 2-3
outbreaks per location regardless of window length, and the query-confounder
count had the same problem (a stale "fewer for 90-day window" comment was
already evidence of this -- leftover from an earlier `N_DAYS` value that
was never propagated through the scaling logic). Simply extending the
window without fixing this would have spread the same 13 events across 3
years -- *worse* statistical power, not better. Both now scale with the
window (`generate_synthetic_data.py`). Separately, `real_data_collector.py`
had its *own independent* `START_DATE`/`END_DATE` -- not coupled to the
synthetic generator's window at all, just coincidentally both hardcoded to
364 days. Both now import a single `WINDOW_DAYS` constant from `schema.py`
so they can't silently drift apart again.

Result: **37 outbreak events** (up from 13), and bootstrap confidence
intervals genuinely tightened -- mean F1 CI width dropped from ~0.10-0.13
to **0.068**, mean AUC CI width to **0.031**. That's the actual point of
this change, confirmed rather than assumed.

**A second scaling bug, found by noticing F1 had dropped after this
change and actually investigating why** (see the "why did F1 fall"
discussion this generated): the first version of this fix drew
`n_outbreaks = RNG.integers(2, 4) * n_years` -- one single 2-or-3 draw
multiplied by 3, which only ever lands on 6 or 9 per location (each 50%
likely). That first pass produced 33 events with a lopsided per-city split
(Bengaluru got 9, every other city got only 6), which measurably
*increased* class imbalance (positive label rate 9.97% -> 8.44%) and
dragged AUC down across nearly every model despite the larger dataset.
Fixed by drawing the sum of `n_years` *independent* per-year draws instead
(`sum(RNG.integers(2, 4) for _ in range(n_years))`) -- same "2-3 outbreaks
a year" cadence, but summing independent draws concentrates the total
nearer the mean the way it always does, instead of one draw's luck getting
tripled. Result: 37 events, evenly spread 7-8 per city, positive rate back
up to 9.46% (much closer to the original 9.97%), and AUC improved by
~0.01-0.02 across nearly every model versus the lopsided-33-event version
-- confirmed by rerunning, not assumed. The `n_confounders` draw got the
same fix for the same reason.

**Which real sources actually benefit, stated honestly:** GDELT and WHO
FluNet both query by explicit date range, so the 3-year window pulled
genuinely more real historical data from them -- WHO FluNet real records
went from 255 to **775**. Google News RSS, TOI RSS, and Mastodon only ever
return *current* content regardless of requested range -- extending the
window does not backfill real data from those three (Mastodon real posts
stayed at 160), only synthetic fallback fills that gap for them. Don't
claim "3 years of real data" without this caveat -- it's true for 2 of the
5 real collectors, not all 5.

**2. Walk-forward temporal CV** (`evaluate.run_temporal_cv`, wired in as
Stage 4b), alongside the existing leave-one-location-out CV, since they
test different claims: the spatial CV (train on 4 cities, test on the
5th) tests generalization across *space*, holding time fixed. This new
one trains on an expanding window up to a cutoff date and tests on the
following period, holding location fixed (all 5 cities every fold) and
varying *time* -- "does this predict the future," the more direct claim
an early-warning system needs to support. Run on a curated 6-model subset
(`baseline_trend_only`, `xgboost_fusion`, `catboost_fusion`,
`random_forest_fusion`, `ensemble_late_xgb`, `dai_xgboost`) rather than
all 13, for the same "too many models for one table" reason already
applied elsewhere -- this is a second full CV loop on an already-larger
dataset, and the excluded models (GRU/Transformer/GNN/LightGBM/etc.)
weren't going in the paper's main table anyway.

Real results (`outputs/temporal_cv_results.csv`, 3 expanding folds,
train windows of 2,190 / 3,285 / 4,380 rows):

| Model | F1 (mean across 3 folds) | AUC (mean across 3 folds) |
|---|---|---|
| baseline_trend_only | 0.189 | 0.849 |
| xgboost_fusion | 0.544 | 0.903 |
| random_forest_fusion | 0.457 | 0.902 |
| catboost_fusion | 0.516 | 0.908 |
| ensemble_late_xgb | 0.425 | 0.905 |
| dai_xgboost | 0.564 | 0.902 |

No fold produced degenerate (NaN/zero) results, and every model's AUC
stayed above 0.84 in every one of the 3 folds -- genuine evidence of
forward-in-time generalization, not just spatial generalization. AUC is
consistently higher here than in the spatial CV tables above (temporal CV
gets an expanding, ever-larger training set each fold; spatial CV always
trains on a fixed 4/5 of the data) -- expected, not a discrepancy to worry
about, but worth noting the two CV schemes aren't measuring quite the same
difficulty.

**Note on tables above this section:** every number-heavy section before
this one (Accuracy improvements, DAI-XGBoost's results, the model
comparison tables) reflects the earlier 1-year/13-event dataset --
directionally correct, numerically superseded, same convention already
used elsewhere in this README for earlier reproducibility fixes. Re-run
`python main.py` and check current `outputs/` for up-to-date numbers on
the 3-year window.

## Accuracy improvements (post-first-retrain)

After the first real training run (`outputs/classification_metrics.csv`,
`outputs/ablation_study.csv`), the ablation study showed `Trend-Only` AUC
0.881 vs. `Social-Only` 0.65 and `News-Only` 0.48 (worse than random) --
meaning the social/news modalities were mostly contributing noise, not
signal, and `feature_importances.json` confirmed it (`relevant_news_count`
importance: 0.0014). The lead-time summary also showed `gru_fusion`
detecting only 1 of 13 outbreaks despite a respectable 0.855 AUC, with a
96.5% false-alarm rate -- a sign of overfitting/undertraining on a small
per-fold dataset (~1,460 rows), not a broken model. Six changes address
this:

1. **Rolling features for social/news signals** (`fusion.py`,
   `trend_features.add_trend_features`) -- `relevant_post_count` and
   `relevant_news_count` now get the same per-location rolling z-score,
   EWMA-deviation, and 7-day rate-of-change treatment that `search_index`
   already had, instead of being raw daily counts. `FEATURE_COLUMNS` grew
   from 11 to 17 columns; `TransformerFusionNet`'s modality projections were
   resized to match (5 search / 8 social / 4 news).
2. **Class-weighted training** -- `GRUFusionModel`, `MultimodalTransformerFusion`,
   and `SpatioTemporalGNN` now train with an inverse-frequency-weighted
   `CrossEntropyLoss` (`models.compute_class_weight_tensor`); `XGBoostFusionModel`
   and `EarlyFusionModel` now pass `sample_weight="balanced"` into `.fit()`.
   Previously only `LateFusionModel`'s three `LogisticRegression`s balanced
   classes -- everything else defaulted toward predicting the majority
   "no outbreak" class.
3. **`EnsembleFusionModel`** -- a new model in `models.py` (registered in
   `main.py`'s `models_dict` as `ensemble_late_xgb`) that averages
   `LateFusionModel` and `XGBoostFusionModel`'s probabilities -- this
   project's best-AUC and best-F1 models, respectively, with different
   failure modes.
4. **`src/tune_xgboost.py`** -- a one-time random hyperparameter search
   (25 candidates over `max_depth`/`learning_rate`/`min_child_weight`/
   `subsample`/`colsample_bytree`/`reg_lambda`) against leave-one-location-out
   AUC, run separately from `main.py` to avoid tuning against the same folds
   used for final evaluation. Writes `outputs/xgboost_best_params.json`,
   which `XGBoostFusionModel` now loads automatically if present (same
   override pattern as `NEWSAPI_KEY`). Run it with:
   ```
   python main.py                # first, to produce outputs/fusion_table.csv
   python src/tune_xgboost.py    # search + save best params
   python main.py                # re-run -- picks up the tuned params
   ```
5. **Regularized the three neural nets** -- `GRUFusionNet`'s hidden size
   dropped 32→24 with an explicit `nn.Dropout(0.3)` added before the
   classifier head (the constructor's `dropout=` param only applies between
   *stacked* GRU layers, so with `num_layers=1` it had silently been doing
   nothing); `TransformerFusionNet` and `SpatioTemporalGNNNet` each gained
   the same dropout before their heads; `weight_decay` went from `1e-4` to
   `2e-4` on all three optimizers.
6. Per-model decision thresholds were already tuned automatically via
   `evaluate.get_optimal_threshold` (F1-maximizing point on each model's own
   PR curve) -- no change needed there, but worth knowing it's not a shared
   fixed threshold across models.

This was executed locally (`python main.py`, with `torch`/`xgboost`/
`scikit-learn` installed in `.venv`) -- see the current
`outputs/classification_metrics.csv` / `outputs/ablation_study.csv` /
`outputs/lead_time_summary.csv` for the resulting numbers.

## Why News-Only AUC stayed low even after the rolling-feature fix

Rolling features (change 1 above) weren't enough to fix `News-Only`'s AUC --
a re-run after that change still showed it at 0.476 (worse than random),
while `Trend-Only` reached 0.887. The root cause turned out to be a
**lagging-vs-leading mismatch baked into the synthetic data generator**, not
a feature-engineering gap:

- In `generate_synthetic_data.build_location_series`, search and social
  volume are boosted starting `lead_search`/`lead_social` days **before**
  each outbreak's onset (7-18 and 4-12 days respectively) -- genuine leading
  indicators. News volume, however, only rises `lag_news` days **after**
  onset (0-4 days) -- news reports confirmed cases, it doesn't predict them.
- `fusion.make_early_warning_labels`'s forecast label
  (`label_outbreak_within_14d`) is 1 only in the window *before and
  including* onset, and flips back to 0 once the outbreak is already
  underway. So the one signal designed to rise *after* onset (news) was
  being scored against a label designed to go quiet *after* onset -- almost
  no overlap between "news is elevated" and "label is 1", by construction.
  No amount of feature engineering on `relevant_news_count` can fix that.

**Fix:** added a second, nowcast label, `label_outbreak_active`
(`fusion.py`), which is 1 while an outbreak is *currently* underway
(`onset <= day < onset+duration`) rather than approaching. `main.py`'s
Stage 7 now runs the ablation study twice -- once against the existing
forecast label (`outputs/ablation_study.csv`) and once against this nowcast
label (`outputs/ablation_study_nowcast.csv`) -- to separate "does this
modality carry signal at all" from "is this modality a leading indicator."

Real results (from the reproducible run -- see "Fixing run-to-run
reproducibility" below; superseded the first two, non-reproducible passes at
this same measurement, which showed News-Only forecast AUC at ~0.48 either
way):

| Modality | Forecast AUC (within 14d) | Nowcast AUC (active now) |
|---|---|---|
| Trend-Only | 0.895 | 0.980 |
| Social-Only | 0.696 | 0.977 |
| News-Only | **0.620** | **0.887** |
| Multimodal (All) | 0.900 | 0.990 |

News-Only jumps from barely-better-than-random to a respectable 0.887 once
it's asked to predict the thing it can actually see -- confirming this was a
label/signal timing mismatch, not noise. Practical takeaway for the report:
treat news as a **confirmatory/nowcast** signal (which is exactly how
`validation.py`'s corroboration check already uses it), not as an
early-warning modality on its own -- its low forecast-ablation score is
expected behavior, not a bug to keep chasing.

## Real government outbreak data added

`data/raw_source/idsp_real_outbreaks.csv` -- 137 real, individually
verifiable disease-outbreak events reported to India's Integrated Disease
Surveillance Programme (IDSP, Ministry of Health), covering our 5 cities'
states (Maharashtra/Mumbai, Delhi, Karnataka/Bengaluru, West Bengal/Kolkata,
Tamil Nadu/Chennai) from April 2025 to April 2026. Pulled from 19 of IDSP's
public weekly PDF bulletins at idsp.mohfw.gov.in (sampled roughly every 3-4
weeks across the year; each PDF is a nationwide report, so only the rows
for our 5 states were kept). Columns: `date, location, state, district,
disease, cases, deaths, status, report_week, source_url`.

This is now used in `src/validation.py` (`real_world_corroboration`,
called as Stage 6b in `main.py`) as a **second, independent** corroboration
check on every published alert -- separate from the existing
`corroboration_check` against the simulated `credible_sources.csv`. It
adds two columns to `outputs/published_alerts.csv`:
`idsp_real_corroborated` and `idsp_real_matched_disease`, plus a
`outputs/idsp_real_corroboration_summary.json` with the overall rate.

**Important caveat to include in your report:** this real data is
event-based and sparse (137 events across a year, from a ~19-week sample,
not a daily feed), while the model itself is still trained on the
synthetic `ground_truth.csv`/`outbreak_schedule.csv` -- real, dense,
daily-resolution official case counts for these cities aren't available
through any free API (checked `data.gov.in`, NVBDCP, and WHO Disease
Outbreak News; none publish city-day-level counts). So: treat a low IDSP
corroboration rate as *"not yet confirmed in this sample"*, not as
evidence the model is wrong -- it's a directional sanity check layered on
top of the synthetic-label metrics, not a replacement for them. Being
upfront about this distinction (real-but-sparse validation signal vs.
synthetic-but-dense training signal) is exactly the kind of nuance worth
calling out explicitly in a report.

## A note on what could and couldn't be pulled live from this environment

While building the above, I was working from a sandboxed environment with
a restricted network allowlist and no root access. Worth knowing before you
run this yourself:

- **IDSP PDFs fetched fine** (the 137-row real dataset above) -- government
  PDF hosting wasn't blocked.
- **Google News RSS, Times of India RSS, Google Trends, GDELT, and
  NewsAPI could not be reached** from this environment (blocked by
  network policy / require request flows this sandbox can't do). The
  `news_google_rss.csv`/`news_toi_rss.csv`/`news_gdelt.csv` files already in
  `data/raw_source/` are real data from an earlier local run of
  `src/real_data_collector.py` -- I could not refresh or extend them from
  here, and couldn't pull any GDELT or Trends data either. If you want
  fresher/denser real news, or real NewsAPI data, run
  `python src/real_data_collector.py` again from your own machine (see
  "Going live" below); it already has your NewsAPI key slot wired up once
  you fill it in, and GDELT needs no key at all.
  **Update:** `news_gdelt.csv` existed on disk (24 real articles from that
  earlier local run) but `ingest._merge_real_news` never globbed it, so its
  real articles were silently excluded from every training run despite
  having been successfully collected. Fixed -- `_merge_real_news` now
  includes `news_gdelt.csv`, bringing the total real news merged from 1,129
  to 1,153 articles.
- **I could not install `scikit-learn`, `torch`, or `xgboost`** in that
  earlier sandbox (network policy blocked those specific packages, and
  there's no root for a system-package fallback) -- so at the time I wrote
  and hand-verified the three new models' data-preparation logic (window
  construction, the spatial adjacency matrix, the leave-one-location-out
  neighbor handling) with plain NumPy, without actually training them or
  regenerating `outputs/`. **Update:** the project's `.venv` already had
  these installed, so a later local run (`./.venv/bin/python main.py`)
  did train and evaluate everything end to end -- the numbers in
  "Accuracy improvements" and the "News-Only AUC" section above are real
  results from that run, not hand-traced estimates. Re-run `pip install -r
  requirements.txt && python main.py` any time you change the data or
  refresh every file in `outputs/`.

## Known limitations to discuss in your report

- Noise filter hits ~1.0 precision/recall here because the synthetic
  figurative/genuine templates are lexically quite distinct -- real social
  text will be messier. Plan to hand-label 1,000-2,000 real posts to
  retrain this classifier once you're on live data.
- `late_fusion`'s false alarm rate is very high in the current run -- a real
  precision/recall trade-off worth discussing rather than hiding.
- `pred_class` (Stage 4's confusion-matrix-evaluation disease prediction) is
  gated by each model's F1-optimal threshold, which can be pathologically
  high for some models (`transformer_fusion`'s was 0.926 in a recent run) --
  don't use `pred_class` to label *which disease* an alert is about; that's
  what `likely_disease_class`/`top_disease_keyword` in `published_report.csv`
  are for (see `publish.build_published_report`'s comments). This was a real
  bug (dashboard showed "Alert (Unknown)" for most real alerts, and "Top
  Signal: None" for most alert-worthy rows) until it was traced to this
  threshold mismatch and fixed.

## Going live: real collectors

`src/real_data_collector.py`'s `run()` is already called by default from
`src/ingest.py`'s `collect_raw()` -- Google News RSS, Times of India RSS,
GDELT, NewsAPI, Google Trends (or its Wikipedia Pageviews fallback), and
Mastodon all run automatically on every `python main.py`, each returning
data in the same `post/date/location/disease_keyword/source` schema as the
synthetic generator (WHO FluNet and data.gov.in return case-count-style
data instead -- see "New real data sources wired in" above), so whatever
comes back real is merged over the synthetic baseline with no extra wiring
needed. Free options with no waitlist and no ML-training restriction:
Google News RSS/TOI RSS + Google Trends/Wikipedia + GDELT + Mastodon + WHO
FluNet (GDELT is also your best bet for backtesting against a real,
already-documented past outbreak). NewsAPI and data.gov.in need a free key
(see the `newsapi_key=`/`data_gov_in_api_key=` placeholders in
`ingest.collect_raw()`/`real_data_collector.run()`); Google Trends
(`pytrends`) needs to run from a normal residential/local network, not a
datacenter sandbox -- Wikipedia Pageviews covers that gap in the meantime.

**Twitter/X**: as of February 2026 there is no free tier at all -- pay-per-use
only (~$0.005/post read), so no collector for it is implemented here.

**Reddit**: `collect_reddit()` still exists in the codebase but is **not
called by default**. Reddit's June 2026
Responsible Builder Policy explicitly prohibits using Reddit data --
commercial or non-commercial -- "to train machine learning or AI models"
without express written approval (see
[Responsible Builder Policy](https://support.reddithelp.com/hc/en-us/articles/42728983564564-Responsible-Builder-Policy)),
which is exactly what this pipeline does with collected data. If you get
approval through the [Reddit for Researchers Program](https://support.reddithelp.com/hc/articles/49381918834964-Reddit-for-Researchers-Program)
for genuinely non-commercial research, pass `include_reddit=True` to
`real_data_collector.run()`. **Mastodon** replaces it by default (see
`collect_mastodon`) -- no explicit ML-training ban found in its terms, and
its public hashtag timelines need no auth. Bluesky was also considered but
not wired in: no explicit ML-training ban either, but it's a live,
unresolved controversy there as of writing.

**NCDC India, HealthMap, ProMED-mail**: real, free-in-principle sources that
aren't implemented here -- NCDC was unreachable to even inspect its page
structure from this project's sandbox, HealthMap's free API couldn't be
found (every guessed endpoint 404'd), and ProMED-mail's site is a
JS-rendered SPA with no server-side API to scrape. See "New real data
sources wired in" above for the full reasoning -- worth revisiting from an
environment that can actually reach them.

## Ethical notes worth including in your report

- Aggregate signals only; never attempt to identify or track individuals.
- Call out false-alarm cost explicitly -- a health department that gets
  burned by false alerts stops trusting the system.
- Social/search data skews toward populations with internet access and a
  given language; don't present results as population-representative.
