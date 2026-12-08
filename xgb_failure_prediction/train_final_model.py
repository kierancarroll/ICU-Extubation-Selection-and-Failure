"""
Final XGBoost failure model: the same procedure as every outer fold of nested_cv_xgb.py, but on all patients.
  1. Optuna tuning with 5-fold CV on all patients (40 trials, objective = mean inner AUPRC)
  2. n_rounds = mean of the inner best iterations of the best trial
  3. train on all patients with those settings

Outputs:
  model.json    the trained model in XGBoost's own format (xgb.Booster().load_model("model.json"))
  params.json   chosen hyperparameters, n_rounds, inner CV AUPRC, the input columns in order and the
                categories of the text columns

Run: python xgb_failure_prediction/train_final_model.py --features list
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_TRIALS = 40
N_INNER = 5
ap = argparse.ArgumentParser()
ap.add_argument("--features", choices=["list", "all"], default="list")
args = ap.parse_args()

#Same training procedure as in nested_cv_xgb.py
HERE = Path(__file__).resolve().parent  # xgb_failure_prediction/
DATA = HERE.parent / "data"
OUT_DIR = HERE / f"final_model_{args.features}"
sys.path.insert(0, str(HERE.parent / "data_preparation"))
from feature_list import select_columns 
ID_COLS = ["person_id", "visit_occurrence_id", "episode_id", "intubation_dt", "extubation_dt",
           "feature_cutoff_dt", "split", "fold", "failure"]
FIXED = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist"}
optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT_DIR.mkdir(exist_ok=True)

# data loading (exactly as in nested_cv_xgb.py)
df = pd.read_parquet(DATA / "failure_features.parquet").drop(columns=["died_without_reintubation"], errors="ignore")
df = df.sort_values("person_id").reset_index(drop=True)
y = df["failure"].astype(int)
X = df.drop(columns=[c for c in ID_COLS if c in df.columns])
X = X.apply(lambda s: s if pd.api.types.is_numeric_dtype(s) else s.astype("category"))
if args.features == "list":
    X = X[select_columns(X.columns)[0]]
print(f"feature set '{args.features}': {X.shape[1]} columns, {len(X)} patients")

def dm(X, y=None):
    return xgb.DMatrix(X, label=y, enable_categorical=True)

# tuning: identical to tune() in nested_cv_xgb.py
def tune(X_tr, y_tr, seed):
    inner = list(StratifiedKFold(N_INNER, shuffle=True, random_state=seed).split(X_tr, y_tr))

    def objective(trial):
        params = {
            **FIXED, "seed": seed,
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth":        trial.suggest_int("max_depth", 2, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        }
        scores, rounds = [], []
        for step, (tr, va) in enumerate(inner):
            dtr, dva = dm(X_tr.iloc[tr], y_tr.iloc[tr]), dm(X_tr.iloc[va], y_tr.iloc[va])
            bst = xgb.train(params, dtr, num_boost_round=2000, evals=[(dva, "val")],
                            early_stopping_rounds=50, verbose_eval=False)
            p = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
            scores.append(average_precision_score(y_tr.iloc[va], p))
            rounds.append(bst.best_iteration + 1)
            trial.report(np.mean(scores), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("n_rounds", int(np.mean(rounds)))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))
    study.optimize(objective, n_trials=N_TRIALS)
    return study.best_trial

#  tune + train on all patients, save
best = tune(X, y, SEED)
model = xgb.train({**FIXED, "seed": SEED, **best.params}, dm(X, y), num_boost_round=best.user_attrs["n_rounds"]) #train final model on all data with best hyperparams
model.save_model(OUT_DIR / "model.json")
info = {"features": args.features, "n_patients": len(X), "n_failures": int(y.sum()),
        "inner_cv_auprc": best.value, "n_rounds": best.user_attrs["n_rounds"], **best.params,
        "columns": list(X.columns),
        # categories of each text column, in training order: XGBoost works with their codes (0, 1, 2, ...),
        # so new data must use exactly these categories in this order (see predict.py)
        "categories": {c: X[c].cat.categories.tolist() for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)}}
(OUT_DIR / "params.json").write_text(json.dumps(info, indent=2))
print(f"inner CV AUPRC {best.value:.3f} | n_rounds {info['n_rounds']} | " + ", ".join(f"{k} {v:.3g}" for k, v in best.params.items()))
print(f"saved {OUT_DIR}/model.json and params.json")