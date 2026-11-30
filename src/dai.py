"""
dai.py

Disease Activity Index weight learning: given the three per-location rolling
z-scores fusion.compute_dai blends (search_index_zscore, relevant_post_count_zscore,
relevant_news_count_zscore), find the [w_search, w_social, w_news] weights
that maximize predictive power for label_outbreak_within_14d, instead of
just guessing equal weights.

Each of the four optimizers below shares the SAME fast objective function
(proxy_auc): a single LogisticRegression trained on the one resulting DAI
column, evaluated with the project's usual leave-one-location-out CV
(same grouping evaluate.run_group_kfold_cv uses, just on one feature
instead of seventeen). This is deliberately a cheap PROXY, not the full
DAIXGBoostModel training loop -- Bayesian optimization / a genetic
algorithm / particle swarm / Optuna all need dozens to hundreds of
objective evaluations, and refitting a 5-fold XGBoost model that many times
would be far too slow. The proxy is fast (a few ms per evaluation) so each
method can run 40+ trials in seconds; the weights each one finds are then
plugged into the real DAI-XGBoost training/evaluation pipeline
(models.DAIXGBoostModel, via fusion.build_fusion_table) for the actual,
final comparison in classification_metrics.csv -- this file only searches
for good weights, it never claims the proxy AUC itself as a final result.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import fusion as fus


def _normalize(raw_weights) -> dict:
    """Optimizers search in box-constrained [0,1]^3 space; normalize to a
    convex combination (sums to 1, matching fusion.DAI_DEFAULT_WEIGHTS'
    convention) so results are comparable across methods regardless of each
    library's own internal parameterization. Clipped away from exactly zero
    so a degenerate all-zero candidate can't divide by zero."""
    w = np.clip(np.asarray(raw_weights, dtype=float), 1e-6, None)
    w = w / w.sum()
    return {"search": float(w[0]), "social": float(w[1]), "news": float(w[2])}


def proxy_auc(df: pd.DataFrame, y: np.ndarray, weights: dict) -> float:
    """Leave-one-location-out AUC of a single-feature LogisticRegression on
    fusion.compute_dai(df, weights) against (y > 0). This is the shared,
    cheap objective every optimizer below maximizes."""
    dai_col = fus.compute_dai(df, weights).values.reshape(-1, 1)
    locations = df["location"].values
    y_bin = (np.asarray(y) > 0).astype(int)

    oof = np.zeros(len(df))
    for loc in df["location"].unique():
        train_idx = np.where(locations != loc)[0]
        test_idx = np.where(locations == loc)[0]
        if len(np.unique(y_bin[train_idx])) < 2:
            continue
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(dai_col[train_idx], y_bin[train_idx])
        oof[test_idx] = clf.predict_proba(dai_col[test_idx])[:, 1]

    if len(np.unique(y_bin)) < 2:
        return 0.5
    return roc_auc_score(y_bin, oof)


def learn_weights_bayesian(df, y, n_calls=40, random_state=42):
    """Gaussian-process-based Bayesian optimization (scikit-optimize)."""
    from skopt import gp_minimize
    from skopt.space import Real

    def objective(x):
        return -proxy_auc(df, y, _normalize(x))

    space = [Real(0.0, 1.0, name="w_search"), Real(0.0, 1.0, name="w_social"),
             Real(0.0, 1.0, name="w_news")]
    result = gp_minimize(objective, space, n_calls=n_calls, random_state=random_state,
                          verbose=False)
    weights = _normalize(result.x)
    return weights, -result.fun


def learn_weights_genetic(df, y, pop_size=20, n_gen=15, random_state=42):
    """Genetic algorithm (DEAP): real-valued individuals [w1, w2, w3],
    fitness = proxy_auc after normalization, tournament selection + blend
    crossover + Gaussian mutation -- a standard real-valued GA setup."""
    import random as pyrandom
    from deap import base, creator, tools

    pyrandom.seed(random_state)

    # creator.create registers new classes globally on the deap.creator module --
    # guard against re-registering if this function is called more than once
    # in the same process (e.g. re-running tune_dai_weights.py's main()).
    if not hasattr(creator, "FitnessMaxDAI"):
        creator.create("FitnessMaxDAI", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "IndividualDAI"):
        creator.create("IndividualDAI", list, fitness=creator.FitnessMaxDAI)

    toolbox = base.Toolbox()
    toolbox.register("attr_float", pyrandom.random)
    toolbox.register("individual", tools.initRepeat, creator.IndividualDAI,
                      toolbox.attr_float, 3)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def evaluate(ind):
        return (proxy_auc(df, y, _normalize(ind)),)

    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxBlend, alpha=0.3)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.15, indpb=0.3)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=pop_size)
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)

    for _ in range(n_gen):
        offspring = [toolbox.clone(ind) for ind in toolbox.select(pop, len(pop))]
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if pyrandom.random() < 0.6:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        for m in offspring:
            if pyrandom.random() < 0.3:
                toolbox.mutate(m)
                del m.fitness.values
        for ind in offspring:
            if not ind.fitness.valid:
                ind.fitness.values = toolbox.evaluate(ind)
        pop[:] = offspring

    best = tools.selBest(pop, 1)[0]
    weights = _normalize(best)
    return weights, proxy_auc(df, y, weights)


def learn_weights_pso(df, y, n_particles=15, iters=20, random_state=42):
    """Particle swarm optimization (pyswarms)."""
    import pyswarms as ps

    np.random.seed(random_state)

    def objective(X):
        # X: (n_particles, 3) -- pyswarms passes the whole swarm each
        # iteration and minimizes by convention, so negate proxy_auc.
        return np.array([-proxy_auc(df, y, _normalize(row)) for row in X])

    bounds = (np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
    optimizer = ps.single.GlobalBestPSO(
        n_particles=n_particles, dimensions=3,
        options={"c1": 0.5, "c2": 0.3, "w": 0.9}, bounds=bounds,
    )
    best_cost, best_pos = optimizer.optimize(objective, iters=iters, verbose=False)
    weights = _normalize(best_pos)
    return weights, -best_cost


def learn_weights_optuna(df, y, n_trials=40, random_state=42):
    """Optuna (TPE sampler) -- a different Bayesian-style search from the
    Gaussian-process one above, run as its own comparison point since the
    project's requirements name it separately from "Bayesian optimization"."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        w = [trial.suggest_float("w_search", 0.0, 1.0),
             trial.suggest_float("w_social", 0.0, 1.0),
             trial.suggest_float("w_news", 0.0, 1.0)]
        return proxy_auc(df, y, _normalize(w))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    weights = _normalize([study.best_params["w_search"], study.best_params["w_social"],
                           study.best_params["w_news"]])
    return weights, study.best_value
