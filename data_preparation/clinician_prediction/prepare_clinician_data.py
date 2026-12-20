"""
Download the clinician model table from BigQuery and build clinician_features.parquet.
Unlike the failure model, the table is already wide (pivoted in SQL script 13): one row per
prediction time (episode x hour from hour 24), so no pivot or join is needed here.
Run once after the SQL scripts 10, 11, 12 and 13.

Output: clinician_features.parquet          (input data for the clinician model training)
        clinician_feature_summary.csv       (use as checks before training, for things like units, and amount of missing values)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from google.cloud import bigquery

PROJECT = "project-71f189c0-e73d-403e-989" # Google cloud project ID
OUT = f"{PROJECT}.extubation"     # the dataset in the Big Query cloud

# output folder repo/data (next to data_prep/). __file__ = this script, .resolve() = its full path,
# .parents[2] = three levels up (clinician_prediction/ -> repo root), so it works wherever you run the script from
DATA = Path(__file__).resolve().parents[2] / "data"
DATA.mkdir(exist_ok=True)   # create the folder if it does not exist yet

client = bigquery.Client(project=PROJECT) # creates connection to big query, looks up login credentials, need to log in once beforehand in terminal

# one table: ~750k rows (prediction times) x ~270 columns. With google-cloud-bigquery-storage installed
# the download is fast (seconds instead of minutes)
df = client.query(f"SELECT * FROM `{OUT}.clinician_features`").to_dataframe()
print(f"downloaded {len(df)} rows, {df.shape[1]} columns")

# rename to the naming of the failure model / feature_list.py: BigQuery PIVOT names the columns
# statistic first (last_fio2_set), the repo uses variable first (fio2_set_last)
stats = ["last", "mean_6h", "min_24h", "max_24h", "slope_24h", "since_last"]
new_names = {}
for column_name in df.columns:
    for stat in stats:
        # startswith only checks the beginning, so "since_last_po2" never matches "last"
        if column_name.startswith(stat + "_"):
            variable_name = column_name[len(stat) + 1:]
            new_names[column_name] = f"{variable_name}_{stat}"
            break
df = df.rename(columns=new_names)

# BigQuery NUMERIC columns (e.g. values taken directly from value_as_number, such as the APACHE score or weight)
# arrive as Python Decimal objects, so pandas stores the column as dtype "object" (= treated as text).
# Try to convert every object column to numbers: values that are not a number become NaN (errors="coerce").
# Only if NO value was lost (same number of non-missing values before and after) was the column numeric,
# then replace it by floats. Real text columns (e.g. admitted_from) lose all values, so they stay text.
for c in df.columns:
    if df[c].dtype == object:
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().sum() == df[c].notna().sum() and df[c].notna().any(): # notna().any(): skip columns that are completely empty
            df[c] = converted.astype(float)

# convert true/false flags to 1.0/0.0
flag_cols = [c for c in df if str(df[c].dtype) in ("bool", "boolean")]
df[flag_cols] = df[flag_cols].astype(float)


def col(name):  # a column may be missing if a variable had no data at all, then return all NaN instead of erroring
    return df[name] if name in df else pd.Series(float("nan"), index=df.index)


# derived clinical variables (identical to prepare_failure_data.py, so both models get the same features)
df["rsbi_mean_6h"] = col("rr_total_mean_6h") / (col("vt_exp_mean_6h") / 1000)  # convert VT mL to L
df["pf_ratio_last"] = col("po2_last") / col("fio2_set_last")   #mmHg

# anion gap (mmol/L): use the measured value if there is one, otherwise compute it from the last
# sodium, chloride and bicarbonate: AG = Na - (Cl + HCO3). fillna only fills the rows where the measured value is missing
df["anion_gap_last"] = col("anion_gap_last").fillna(col("sodium_last") - (col("chloride_last") + col("hco3_last")))
# albumin-corrected anion gap (Figge): AG + 0.25 x (40 - albumin [g/L]).
# low albumin (common in the ICU) lowers the anion gap and can hide an acidosis, this corrects for it
df["anion_gap_corr_last"] = col("anion_gap_last") + 0.25 * (40 - col("albumin_last"))

# S/F ratio: SpO2 (%) / FiO2 (fraction). Oxygenation like P/F, but without a blood gas, so available much more often
# (Rice 2007: S/F 235 corresponds to roughly P/F 200; less informative when SpO2 > 97%, the flat part of the oxygen curve)
df["sf_ratio_last"] = col("spo2_last") / col("fio2_set_last")

# tidal volume per kg PREDICTED body weight (ARDSNet formula from height and sex; actual weight overestimates lung size)
# is_male is 1.0/0.0 here (converted above), so (1 - is_male) is 1 for women: 50 - 4.5 = 45.5 kg base for women
pbw = 50 - 4.5 * (1 - col("is_male")) + 0.91 * (col("height_cm") - 152.4)
df["vt_per_pbw_mean_6h"] = col("vt_exp_mean_6h") / pbw   # mL/kg, ~6-8 is the usual target on the ventilator

# GCS eye + motor (verbal is not realiably assessable while intubated)
# sum the two column values per row, only if both present (else NaN), otherwise missing interpreted as 0 which articifially lowers scores
df["gcs_em_last"] = pd.concat([col("gcs_eye_last"), col("gcs_motor_last")], axis=1).sum(axis=1, min_count=2)

# ventilation mode, 95% is "assisted" so convert to a binary flag that indicated whether last ventilation mode is "assisted"
# or some other. Prevents rare ventilation modes from adding noise / prevent overfitting
if "vent_mode_last" in df:
    controlled = ["Controlled ventilation", "SIMV(PC)+PS", "Mandatory minute ventilation"]
    df["vent_controlled_last"] = df["vent_mode_last"].isin(controlled).astype(float) # 0 if assisted, 1 if one of other three
    # isin also returns False for a missing value, which gets converted to 0 = assited falsely, so convert missing values to NaN:
    df.loc[df["vent_mode_last"].isna(), "vent_controlled_last"] = float("nan")
    df = df.drop(columns="vent_mode_last") # drop old column

# labels to whole numbers. No missing labels here: SQL script 13 only keeps rows with a known 8 h label,
# and a known 8 h label implies known 2/4/6 h labels
label_cols = ["label_2h", "label_4h", "label_6h", "label_8h"]
assert df[label_cols].notna().all().all(), "missing labels: check SQL script 13 (label_8h IS NOT NULL)"
df[label_cols] = df[label_cols].astype(int)

# division by zero (e.g. tidal volume 0 or FiO2 0) gives inf, instead exclude (missing) since not meaningfull signal
num_cols = df.select_dtypes("number").columns # select numeric column
n_inf = int(df[num_cols].isin([float("inf"), float("-inf")]).sum().sum()) #sum all +- inf values (first per numeric column and then over all numeric columns)
df[num_cols] = df[num_cols].replace([float("inf"), float("-inf")], float("nan")) #replace +- inf values with NaN
print(f"replaced {n_inf} infinite values with NaN")

# float64 -> float32 halves the memory (~1.6 GB -> ~0.8 GB); XGBoost uses float32 internally anyway
float_cols = df.select_dtypes("float64").columns
df[float_cols] = df[float_cols].astype(np.float32)

df.to_parquet(DATA / "clinician_features.parquet", index=False) # save final table as parquet file

# describe some stats per variables for manual sanity checks
# (own file name, so the summary of the failure model is not overwritten)
summary = df.describe(percentiles=[.05, .5, .95], include="all").T #transpose so each row is a variable
summary["missing_pct"] = (df.isna().mean() * 100).round(1) #percentage of missing values in each column
summary.to_csv(DATA / "clinician_feature_summary.csv")

print(f"{len(df)} prediction times, {df['person_id'].nunique()} patients, {df.shape[1]} columns")
for label in label_cols:
    print(f"  {label}: {df[label].sum()} positive rows, prevalence {df[label].mean():.4f}")