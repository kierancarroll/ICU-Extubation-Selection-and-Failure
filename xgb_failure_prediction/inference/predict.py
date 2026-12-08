"""
Predict the risk of reintubation within 48 h for new extubations with the final model (train_final_model.py).

Input : a parquet or CSV made by the same data prep pipeline: one row per planned extubation, 
    features from the 24 h before a cutoff 30 min before extubation.
Output: CSV with the id columns + the predicted risk.
        With --shap also the SHAP value (log-odds) of every input column + shap_base.

Run: python xgb_failure_prediction/inference/predict.py new_extubations.parquet --features list --out predictions.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import xgboost as xgb

ap = argparse.ArgumentParser()
ap.add_argument("data", help="parquet or csv with the same columns as failure_features.parquet")
ap.add_argument("--features", choices=["list", "all"], default="list", help="which final model to use")
ap.add_argument("--out", default="predictions.csv")
ap.add_argument("--shap", action="store_true", help="also save the SHAP values per input column")
args = ap.parse_args()

#load best model
MODEL_DIR = Path(__file__).resolve().parents[1] / f"final_model_{args.features}"
info = json.loads((MODEL_DIR / "params.json").read_text())
model = xgb.Booster()
model.load_model(MODEL_DIR / "model.json")

#load data (parquet or csv)
path = Path(args.data)
df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

# the model needs the training columns in the training order
cols = info["columns"]
absent = [c for c in cols if c not in df.columns]
if absent:
    print(f"WARNING: {len(absent)} input columns not in the data, treated as missing: {absent}")
X = df.reindex(columns=cols)  # extra columns dropped, absent columns become NaN
for c in cols:
    if c in info["categories"]: # same categories + codes as in training
        cats = info["categories"][c]
        unseen = X[c].notna() & ~X[c].isin(cats)
        if unseen.any():  #a category the model never saw: treat as missing
            print(f"WARNING: {c}: {unseen.sum()} values not seen in training {sorted(X.loc[unseen, c].unique())}, treated as missing")
        X[c] = pd.Categorical(X[c].where(~unseen), categories=cats)
    else:
        X[c] = pd.to_numeric(X[c], errors="coerce")
d = xgb.DMatrix(X, enable_categorical=True)

ids = [c for c in ["person_id", "episode_id", "extubation_dt"] if c in df.columns]
out = df[ids].copy()
out["predicted_risk"] = model.predict(d)
if args.shap: # exact TreeSHAP like in nested_cv_xgb.py
    contribs = model.predict(d, pred_contribs=True)
    shap = pd.DataFrame(contribs[:, :-1], columns=cols, index=df.index).add_prefix("shap_")
    out = pd.concat([out, shap], axis=1)
    out["shap_base"] = contribs[:, -1]
out.to_csv(args.out, index=False)
print(f"{len(out)} predictions saved to {args.out} (mean predicted risk {out['predicted_risk'].mean():.3f})")
