"""
tune_dai_weights.py

One-time script: learns DAI's [search, social, news] blend weights via four
optimization methods (Gaussian-process Bayesian optimization, a genetic
algorithm, particle swarm optimization, and Optuna/TPE) plus the fixed
equal-weight baseline, compares their proxy AUC (see dai.proxy_auc), and
writes the best one to outputs/dai_best_weights.json -- picked up
automatically by fusion._load_dai_weights on the next `python main.py` run
(same override pattern as src/tune_xgboost.py's xgboost_best_params.json).

Run this once, after outputs/fusion_table.csv exists (i.e. after at least
one `python main.py` run):
    python src/tune_dai_weights.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import dai as dai_mod
import fusion as fus

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def main():
    fusion_path = OUT_DIR / "fusion_table.csv"
    if not fusion_path.exists():
        raise SystemExit(
            "outputs/fusion_table.csv not found -- run `python main.py` at "
            "least once first so there's a fusion table to learn weights from."
        )

    df = pd.read_csv(fusion_path, parse_dates=["date"])
    y = df["label_outbreak_class"].values

    print("Learning DAI weights via 4 optimizers + the fixed equal-weight baseline...")
    results = []

    fixed = dict(fus.DAI_DEFAULT_WEIGHTS)
    fixed_auc = dai_mod.proxy_auc(df, y, fixed)
    results.append({"method": "fixed_equal", "weights": fixed, "proxy_auc": fixed_auc})
    print(f"  fixed_equal        : proxy AUC={fixed_auc:.4f}  weights={fixed}")

    for name, fn in [
        ("bayesian_gp", dai_mod.learn_weights_bayesian),
        ("genetic_algorithm", dai_mod.learn_weights_genetic),
        ("particle_swarm", dai_mod.learn_weights_pso),
        ("optuna_tpe", dai_mod.learn_weights_optuna),
    ]:
        weights, auc = fn(df, y)
        results.append({"method": name, "weights": weights, "proxy_auc": auc})
        print(f"  {name:18} : proxy AUC={auc:.4f}  weights={weights}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUT_DIR / "dai_weights_comparison.csv", index=False)

    best = max(results, key=lambda r: r["proxy_auc"])
    with open(OUT_DIR / "dai_best_weights.json", "w") as f:
        json.dump(
            {"method": best["method"], "weights": best["weights"], "proxy_auc": best["proxy_auc"]},
            f, indent=2,
        )

    print(f"\nBest: {best['method']} (proxy AUC={best['proxy_auc']:.4f}) -> "
          f"{OUT_DIR / 'dai_best_weights.json'}")
    print("Re-run `python main.py` to retrain DAI-XGBoost with these learned weights.")


if __name__ == "__main__":
    main()
