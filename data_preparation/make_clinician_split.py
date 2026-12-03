"""
Create data/clinician_split.csv: one row per patient with
  split = "train" / "test"   (20% test, stratified on whether the patient was extubated as planned)
  fold  = 0-4 for training patients (stratified 5-fold CV), -1 for test patients

Run once after prepare_clinician_data.py. Deterministic (fixed seed, sorted patients),
so everytime the same split is generated from the same data.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA = Path(__file__).resolve().parents[1] / "data"   # repo/data, wherever you run the script from
SEED = 42
N_FOLDS = 5

rows = pd.read_parquet(DATA / "clinician_features.parquet", columns=["person_id", "label_8h"])

# one row per patient: was this patient ever extubated as planned (any positive row)?
patients = rows.groupby("person_id")["label_8h"].max().rename("extubated").reset_index()
patients = patients.sort_values("person_id").reset_index(drop=True)   # fixed order -> reproducible split

# train / test on patient level, stratified so both parts have the same share of extubated patients
train_ids, test_ids = train_test_split(patients["person_id"], test_size=0.2,
                                       stratify=patients["extubated"], random_state=SEED)
patients["split"] = "train"
patients.loc[patients["person_id"].isin(test_ids), "split"] = "test"

# CV folds for the training patients only
patients["fold"] = -1
train_positions = patients.index[patients["split"] == "train"]
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_number = 0
for _, validation_positions in skf.split(train_positions, patients.loc[train_positions, "extubated"]):
    patients.loc[train_positions[validation_positions], "fold"] = fold_number
    fold_number += 1

patients[["person_id", "split", "fold"]].to_csv(DATA / "clinician_split.csv", index=False)
print(patients.groupby(["split", "fold"])["extubated"].agg(n="size", extubated_share="mean").round(3))