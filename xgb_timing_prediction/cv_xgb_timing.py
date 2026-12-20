"""
TBD add comment intro
"""

import optuna
import sys
import time
import numpy as np
import json
import xgboost as xgb

from sklearn.metrics import average_precision_score, roc_auc_score
from pathlib import Path
import pandas as pd

# ------------------------------------------------
# 1) load data and exclude features columns
# ------------------------------------------------
SEED = 42
REPO = Path(__file__).resolve().parents[1]   # repository root, wherever the repo is
DATA = REPO / "data"
FEATURE_SET = "list"   # "all" = every column, "list" = shared feature_list.py (same variables as the failure model)
RESULTS = REPO / "xgb_timing_prediction" / f"results_{FEATURE_SET}"
RESULTS.mkdir(exist_ok=True)

DEVICE = "cuda"
N_FOLDS = 5
FIXED_PARAMS = {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist", "device": DEVICE, "seed": SEED}
N_TRIALS = 50

# load data; expects the data set already to be downloaded; run prepare_clinician_data.py and make_clinician_split.py first
features = pd.read_parquet(DATA / "clinician_features.parquet")

# identifiers, timestamp and labels need to be left out ofc; only used in the FEATURE_SET = "all" case
NON_FEATURE_COLUMNS = ["person_id", "episode_id", "pred_dt",
                       "label_2h", "label_4h", "label_6h", "label_8h", "split", "fold"]

# for the FEATURE_SET = "list" case we need the correct path to the feature_list
sys.path.insert(0, str(REPO / "data_preparation" / "clinician_prediction")) #folder with feature_list.py, so Python can find it
from feature_list import select_columns    #import after the path is set

# text columns (admitted_from, admission_reason, sputum_last, cough_reflex_last, secretion_amount_last)
# -> pandas category, which XGBoost handles natively
for column_name in features.columns:
    if column_name in NON_FEATURE_COLUMNS:
        continue
    if not pd.api.types.is_numeric_dtype(features[column_name]):
        features[column_name] = features[column_name].astype("category")

print(f"loaded {len(features)} rows, {features.shape[1]} columns")

# ------------------------------------------------
# 2) apply (patient level) data split
# ------------------------------------------------
split = pd.read_csv(DATA / "clinician_split.csv")
features = features.merge(split, on="person_id", how="left", validate="many_to_one")
assert features["split"].notna().all(), "patients missing in clinician_split.csv: rerun make_clinician_split.py"

# filter for our actual features; see above for the mapping
feature_columns = []
for column_name in features.columns:
    if column_name not in NON_FEATURE_COLUMNS:
        feature_columns.append(column_name)

if FEATURE_SET == "list":
    feature_columns, missing = select_columns(feature_columns)
    if missing:
        print(f"WARNING: no column found for {missing}")
    # since_last only exists in the clinician model, leave it out for the comparison with the failure model
    list_columns = []
    for column_name in feature_columns:
        if not column_name.endswith("_since_last"):
            list_columns.append(column_name)
    feature_columns = list_columns

# double check for leakage
for leaky_column in ["hours_to_end", "planned_extubation", "visit_occurrence_id", "end_type"]:
    assert leaky_column not in feature_columns, f"{leaky_column} must not be a feature"

#actual splitting. this is just applying the predefined clinician_split.csv (in make_clinician_split.py)
# we use 80% of data (~600k rows) for training and 20% of data as the held out test set (~150k rows)
train_rows = features[features["split"] == "train"].reset_index(drop=True)      # --> labels
test_rows = features[features["split"] == "test"].reset_index(drop=True)        # --> labels
train_folds = train_rows["fold"].to_numpy()
# build the final train matrix (80% instead of 64% of data) for the final model training
train_matrix = xgb.DMatrix(train_rows[feature_columns], enable_categorical=True)
# same for testing
#test_matrix = xgb.DMatrix(test_rows[feature_columns], enable_categorical=True)

# for the patient-level bootstrap: which rows belong to which test patient
rows_per_patient = test_rows.groupby("person_id").indices      # {person_id: array of row positions}
test_patients = np.array(list(rows_per_patient.keys()))

# provide data set numbers after data splitting
print(f"feature set '{FEATURE_SET}': {len(feature_columns)} features")
print(f"train: {train_rows['person_id'].nunique()} patients, {len(train_rows)} rows, "
      f"prevalence 4 h {train_rows['label_4h'].mean():.4f}")
print(f"test:  {test_rows['person_id'].nunique()} patients, {len(test_rows)} rows, "
      f"prevalence 4 h {test_rows['label_4h'].mean():.4f}")
print(f"folds: {sorted(train_rows['fold'].unique())}")

# ------------------------------------------------
# 3) build optuna matrices once so we save compute time later on
# output :fold_matrices = [
#     (fit_matrix_0, validation_matrix_0, is_fit_0, is_validation_0),   # fold 0 = validation
#     (fit_matrix_1, validation_matrix_1, is_fit_1, is_validation_1),   # fold 1 = validation
#     (fit_matrix_2, validation_matrix_2, is_fit_2, is_validation_2),
#     (fit_matrix_3, validation_matrix_3, is_fit_3, is_validation_3),
#     (fit_matrix_4, validation_matrix_4, is_fit_4, is_validation_4),
# ]
# fit_matrix = ~480k rows, validation_matrix = ~120k rows; is_fit & is_validation are bool masks
# # ------------------------------------------------
fold_matrices = []
for fold in range(N_FOLDS):
    is_fit = train_folds != fold
    is_validation = train_folds == fold
    fit_matrix = xgb.DMatrix(train_rows.loc[is_fit, feature_columns], enable_categorical=True)
    validation_matrix = xgb.DMatrix(train_rows.loc[is_validation, feature_columns], enable_categorical=True)
    fold_matrices.append((fit_matrix, validation_matrix, is_fit, is_validation))
print("fold matrices ready")

# ------------------------------------------------
# 4) optuna setup
# ------------------------------------------------
# we are going to run an optuna search with TPE (tree structured parzen estimator) instead of random or grid search for
# 50 hyperparm configurations by assessing every configuration with the 5 fold cross validation
def cross_validate(params, label_column, fold_matrices, train_rows, trial=None):
    fold_scores = []
    fold_trees = []
    oof_predictions = np.zeros(len(train_rows))  # 1 empty slot per row in train data
    for fold_index, (fit_matrix, validation_matrix, is_fit, is_validation) in enumerate(fold_matrices):
        fit_matrix.set_label(train_rows.loc[is_fit, label_column].to_numpy())
        validation_labels = train_rows.loc[is_validation, label_column].to_numpy()
        validation_matrix.set_label(validation_labels)

        # build max number of 2000 trees; if no change for 50 trees --> break
        booster = xgb.train(params, fit_matrix, num_boost_round=2000,
                            evals=[(validation_matrix, "validation")],
                            early_stopping_rounds=50, verbose_eval=False)
        # predict once with the best trees only (drop the 50 trees without improvement)
        predictions = booster.predict(validation_matrix,
                                      iteration_range=(0, booster.best_iteration + 1))
        # collect out-of-fold predictions; not used in trial-phase; basis for threshold estimation
        oof_predictions[is_validation] = predictions
        fold_scores.append(average_precision_score(validation_labels, predictions))
        fold_trees.append(booster.best_iteration + 1)

        # only in tuning; skips whole trials that seem not promising (compare current mean auprc after current fold with median of all so far trials after same number of folds)
        # first 5 trials are always computed (optuna default) to ensure a meaningful median
        if trial is not None:
            trial.report(float(np.mean(fold_scores)), fold_index)
            if trial.should_prune():
                raise optuna.TrialPruned()
            
    return float(np.mean(fold_scores)), float(np.std(fold_scores)), int(np.mean(fold_trees)), oof_predictions


def objective(trial):
    params = {
        **FIXED_PARAMS,
        "learning_rate":    trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
        "max_depth":        trial.suggest_int("max_depth", 3, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
    }
    # label_column = "label_4h". this means that we perform the optuna run only for this 1 label.
    # since the labels are nested (if 2h is positive, 4,6,8h will also be positive) and we have got the
    # exact same training task and same data this should work just fine
    mean_auprc, sd_auprc, mean_trees, _ = cross_validate(params, "label_4h", fold_matrices, train_rows, trial)
    trial.set_user_attr("auprc_sd", sd_auprc)
    trial.set_user_attr("n_trees", mean_trees)
    return mean_auprc

# ------------------------------------------------
# 5) optuna hyperparameter search
# ------------------------------------------------
study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=SEED),
                            pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

best_trial = study.best_trial
print(f"best CV AUPRC: {best_trial.value:.3f} (SD {best_trial.user_attrs['auprc_sd']:.3f}), "
      f"trees: {best_trial.user_attrs['n_trees']}")
print(best_trial.params)        # {'learning_rate': 0, 'max_depth': 0, 'min_child_weight': 0, 'subsample': 0 , 'colsample_bytree': 0, 'reg_lambda': 0, 'reg_alpha': 0}

results = {
    "feature_set": FEATURE_SET,
    "n_features": len(feature_columns),
    "train_patients": int(train_rows["person_id"].nunique()), "train_rows": len(train_rows),
    "n_trials": len(study.trials),
    "params": best_trial.params,
    "tuning_cv_auprc_4h": best_trial.value,
    "tuning_auprc_sd_4h": best_trial.user_attrs["auprc_sd"],
    "n_trees_4h": best_trial.user_attrs["n_trees"]
}

# write the actual features columns to the dic/json so we can load them in the evaluation script
results["feature_columns"] = feature_columns

with open(RESULTS / "best_params_clinician.json", "w") as file:
    json.dump(results, file, indent=2)

# ------------------------------------------------
# 6) Train final model for every time horizon
# ------------------------------------------------
for label_column in ["label_2h", "label_4h", "label_6h", "label_8h"]:
    # First, we train again on 5 fold CV
    mean_auprc, std_auprc, n_trees, oof_predictions = cross_validate({**FIXED_PARAMS, **best_trial.params}, label_column, fold_matrices, train_rows)

    # calculate which threshold creates our desired 80% recall (on the out-of-fold predictions)
    positive_predictions = oof_predictions[train_rows[label_column] == 1]
    threshold = np.percentile(positive_predictions, 20)

    # Second, we train on the full training set
    # first we need to create this full training (80% and not 64%)
    train_matrix.set_label(train_rows[label_column].to_numpy())     # add labels
    final_model = xgb.train({**FIXED_PARAMS, **best_trial.params}, train_matrix, num_boost_round=n_trees)

    # Third, we test on the held out test set (20% of total data)
    # ! TBD: testing & bootstrapping
    # json input glatt ziehen
    # dann: über Nacht: training
    # morgen: evaluation_script & doc

    results[label_column] = {"threshold": float(threshold),
                             "n_trees": n_trees,
                             "cv_auprc": mean_auprc
                             }
    with open(RESULTS / "best_params_clinician.json", "w") as file:
        json.dump(results, file, indent=2)
        
    final_model.save_model(RESULTS / f"xgb_clinician_{label_column}.json")