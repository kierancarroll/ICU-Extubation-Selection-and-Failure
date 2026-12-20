"""
TBD add comment intro
"""
import sys
import numpy as np
import pandas as pd
import json
import xgboost as xgb
from pathlib import Path
import argparse
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

# ------------------------------------------------
# 1) settings
# ------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--feature_set", default="all", choices=["all", "list", "physiology"], help="which training run to evaluate")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
FEATURE_SET = args.feature_set # "all", "list" or "physiology": which training run to evaluate --> CHANGE ACCORDINGLY; update: now via args
SEED = args.seed
N_BOOTSTRAP = 1000
REPO = Path(__file__).resolve().parents[1]   # repository root, wherever the repo is
DATA = REPO / "data"

RESULTS = REPO / "xgb_timing_prediction" / f"results_{FEATURE_SET}"
TRAIN_RESULTS_FILE = RESULTS / "best_params_clinician.json"
MODEL_FILE_PATTERN = "xgb_clinician_{label_column}.json"              
LABEL_COLUMNS = ["label_2h", "label_4h", "label_6h", "label_8h"]
NON_FEATURE_COLUMNS = ["person_id", "episode_id", "pred_dt",
                       "label_2h", "label_4h", "label_6h", "label_8h", "split", "fold"]

# ------------------------------------------------
# 2) load data exactly as in trainign
# ------------------------------------------------
features = pd.read_parquet(DATA / "clinician_features.parquet")
for column_name in features.columns:
    if column_name in NON_FEATURE_COLUMNS:
        continue
    if not pd.api.types.is_numeric_dtype(features[column_name]):
        features[column_name] = features[column_name].astype("category")
# same file and approach for splitting that was used in training
split = pd.read_csv(DATA / "clinician_split.csv")
features = features.merge(split, on="person_id", how="left", validate="many_to_one")
assert features["split"].notna().all(), "patients missing in clinician_split.csv"
# this time only load test data (20% of ~750k rows --> 150k rows, prevalence ~0.0152)
test_rows = features[features["split"] == "test"].reset_index(drop=True)

with open(TRAIN_RESULTS_FILE) as file:
    train_results = json.load(file)
# now we can use the feature columns we wrote to the json in training; this already includes the exclusion of target features
# different number of features depending on FEATURE_SET
feature_columns = train_results["feature_columns"]


test_matrix = xgb.DMatrix(test_rows[feature_columns], enable_categorical=True)
print(f"test: {test_rows['person_id'].nunique()} patients, {len(test_rows)} rows, {len(feature_columns)} features, {FEATURE_SET} feature set")

# for the patient-level bootstrapn --> mapping of which rows belong to which patient
# bootstrap draws on patient level but the metrics ofc are computed on row level so we need to be able to translate between that; compute only once here
rows_per_patient = test_rows.groupby("person_id").indices     # {person_id: array of row positions}
test_patients = np.array(list(rows_per_patient.keys()))

# ------------------------------------------------
# 3) test every horizon
# ------------------------------------------------

test_metrics = {"feature_set": FEATURE_SET, "n_bootstrap": N_BOOTSTRAP}

for label_column in LABEL_COLUMNS:
    print(f"testing for {label_column} model starts now ...")
    model = xgb.Booster()
    model.load_model(RESULTS / MODEL_FILE_PATTERN.format(label_column=label_column))
    threshold = train_results[label_column]["threshold"]        # from the OOF predictions, not recomputed, already done in training

    labels = test_rows[label_column].to_numpy()
    predictions = model.predict(test_matrix)
    test_rows[f"prediction_{label_column}"] = predictions

    # same draws for every horizon, since the rng is reset with the same seed
    rng = np.random.default_rng(SEED)
    bootstrap = {"auroc": [], "auprc": [], "brier": [], "recall": [], "precision": []}
    for _ in range(N_BOOTSTRAP):
        sampled_patients = rng.choice(test_patients, size=len(test_patients), replace=True)
        sampled_rows = []
        # mapping sampled patient <> patient rows
        for patient_id in sampled_patients:
            sampled_rows.append(rows_per_patient[patient_id])
        sampled_rows = np.concatenate(sampled_rows)

        # compute metrics based on bootstraped samples
        sampled_labels = labels[sampled_rows]
        sampled_predictions = predictions[sampled_rows]
        sampled_alarms = sampled_predictions >= threshold
        bootstrap["auroc"].append(roc_auc_score(sampled_labels, sampled_predictions))
        bootstrap["auprc"].append(average_precision_score(sampled_labels, sampled_predictions))
        bootstrap["brier"].append(brier_score_loss(sampled_labels, sampled_predictions))
        bootstrap["recall"].append(sampled_labels[sampled_alarms].sum() / sampled_labels.sum())
        bootstrap["precision"].append(sampled_labels[sampled_alarms].mean())

    # point estimates on the full test set (for the model trained on the full train set); 95%CIs based on the bootstrapped calucalations of the according metric
    alarms = predictions >= threshold
    prevalence = labels.mean()
    point = {
        "auroc": roc_auc_score(labels, predictions),
        "auprc": average_precision_score(labels, predictions),
        "brier": brier_score_loss(labels, predictions),
        "recall": labels[alarms].sum() / labels.sum(),
        "precision": labels[alarms].mean(),
    }

    # the sole comparison of auprc between models is not meaningful since the prevelance increases proportional to window size
    # therefore we added "auprc_lift", which indicates how good the auprc is in context to the prevalence
    horizon_metrics = {"threshold": threshold, "prevalence": float(prevalence),
                       "auprc_lift": float(average_precision_score(labels, predictions) / prevalence),          
                       "brier_skill": float(1 - brier_score_loss(labels, predictions) / (prevalence * (1 - prevalence))),
                       "alarm_rate": float(alarms.mean())}
    # auroc
    horizon_metrics["auroc"] = roc_auc_score(labels, predictions)
    horizon_metrics["auroc_ci"] = [float(np.percentile(bootstrap["auroc"], 2.5)),
                                                    float(np.percentile(bootstrap["auroc"], 97.5))]
    # auprc
    horizon_metrics["auprc"] = average_precision_score(labels, predictions)
    horizon_metrics["auprc_ci"] = [float(np.percentile(bootstrap["auprc"], 2.5)),
                                                    float(np.percentile(bootstrap["auprc"], 97.5))]

    # brier
    horizon_metrics["brier"] = brier_score_loss(labels, predictions)
    horizon_metrics["brier_ci"] = [float(np.percentile(bootstrap["brier"], 2.5)),
                                                    float(np.percentile(bootstrap["brier"], 97.5))]

    # recall
    horizon_metrics["recall"] = labels[alarms].sum() / labels.sum()
    horizon_metrics["recall_ci"] = [float(np.percentile(bootstrap["recall"], 2.5)),
                                                    float(np.percentile(bootstrap["recall"], 97.5))]
    # precision
    horizon_metrics["precision"] = labels[alarms].mean()
    horizon_metrics["precision_ci"] = [float(np.percentile(bootstrap["precision"], 2.5)),
                                                    float(np.percentile(bootstrap["precision"], 97.5))]
    
    test_metrics[label_column] = horizon_metrics

    print(f"{label_column}: AUROC {point['auroc']:.3f} | AUPRC {point['auprc']:.3f} "
          f"(baseline {prevalence:.4f}, lift {point['auprc'] / prevalence:.1f}x) | "
          f"recall {point['recall']:.2f}, precision {point['precision']:.3f} at threshold {threshold:.4f}")


    # ------------------------------------------------
    # 3.5) Compute SHAP values for analysis in  interpret_clinician_model.py
    # ------------------------------------------------
    # TreeSHAP: one row per test row, one column per feature, last column = base value (log-odds)
    contributions = model.predict(test_matrix, pred_contribs=True)
    shap_table = pd.DataFrame(contributions[:, :-1], columns=feature_columns)
    shap_table.insert(0, "shap_base", contributions[:, -1])
    shap_table.insert(0, "pred_dt", test_rows["pred_dt"].to_numpy())
    shap_table.insert(0, "person_id", test_rows["person_id"].to_numpy())

    # check: base value + sum of all SHAP values = model output in log-odds
    margin = model.predict(test_matrix, output_margin=True)
    largest_gap = np.abs(contributions.sum(axis=1) - margin).max()
    print(f"{label_column}: SHAP additivity check, largest gap {largest_gap:.1e}")   # should be ~1e-5

    shap_table.to_parquet(RESULTS / f"shap_{label_column}.parquet", index=False)   # patient rows. .parquet safes it from being commited due to gitignore

# ------------------------------------------------
# 4) save
# ------------------------------------------------
with open(RESULTS / "test_metrics_clinician.json", "w") as file:
    json.dump(test_metrics, file, indent=2)

prediction_columns = ["person_id", "episode_id", "pred_dt"] + LABEL_COLUMNS
for label_column in LABEL_COLUMNS:
    prediction_columns.append(f"prediction_{label_column}")
test_rows[prediction_columns].to_parquet(RESULTS / "test_predictions.parquet", index=False)     # output (one row per patient x hour): person_id  episode_id  pred_dt  label_2h ... label_8h  prediction_label_2h ... prediction_label_8h