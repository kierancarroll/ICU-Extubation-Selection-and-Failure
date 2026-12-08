"""
Adapted version of compare_models.py to work with the clinician timing model.
Paired comparison of two clinician models (e.g. all vs list) on the same test rows,
using the test predictions of evaluate_clinician_xgb.py
(test_predictions.parquet: person_id, episode_id, pred_dt, label_2h ... label_8h, prediction_label_2h ... prediction_label_8h).

Per horizon and metric it computes (and prints): model A and B results, the difference A - B,
a paired-bootstrap 95% CI of that difference and a two-sided p-value (calculated per drawn sample rather then based on the final CIs / results).

Paired bootstrap: draw the PATIENTS with replacement (important the same draw for both models), take ALL ROWS
of the drawn patients, compute the metric of A and B on these rows and take the difference -> one difference per draw.
# CHANGED: PATIENTS ARE DRAWN, NOT ROWS, BECAUSE ONE PATIENT HAS MANY CORRELATED PREDICTION HOURS
Then the 95% CI is the 2.5th-97.5th percentile of these differences.
p-value = 2 x the share of draws on the other side of 0 (note 0 outside the 95% CI means p < 0.05 and vice versa).

Run:
  python evaluation/compare_clinician_models.py xgb_timing_prediction/results_all/test_predictions.parquet \
        xgb_timing_prediction/results_list/test_predictions.parquet --names all list \
        --out xgb_timing_prediction/compare_all_vs_list.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("a", help="test_predictions.parquet of model A")   
ap.add_argument("b", help="test_predictions.parquet of model B")
ap.add_argument("--names", nargs=2, default=["A", "B"], help="names of model A and B in the output")
ap.add_argument("--n-boot", type=int, default=1000, help="number of bootstrap draws")   # 1000 instead of 2000 as we have much more rows 
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=None, help="optional CSV to save the result table (no patient data)")
args = ap.parse_args()
name_a, name_b = args.names

LABEL_COLUMNS = ["label_2h", "label_4h", "label_6h", "label_8h"]
KEY_COLUMNS = ["person_id", "episode_id", "pred_dt"]

# the same rows, the same labels
A, B = pd.read_parquet(args.a), pd.read_parquet(args.b)

# changed: we now merge on patient + pred. time instead of person_id only
prediction_columns = []
for label_column in LABEL_COLUMNS:
    prediction_columns.append(f"prediction_{label_column}")
d = A[KEY_COLUMNS + LABEL_COLUMNS + prediction_columns].merge(
    B[KEY_COLUMNS + LABEL_COLUMNS + prediction_columns], on=KEY_COLUMNS, suffixes=("_a", "_b"), validate="one_to_one")
assert len(d) == len(A) == len(B), "the two files do not contain exactly the same test rows"
for label_column in LABEL_COLUMNS:
    assert (d[f"{label_column}_a"] == d[f"{label_column}_b"]).all(), f"{label_column} differs between the two files"

# this id added: which rows belong to which patient (for pat. level bootstrap)
rows_per_patient = d.groupby("person_id").indices     # {person_id: array of row positions}
patients = np.array(list(rows_per_patient.keys()))
n_patients = len(patients)

y, pa, pb = {}, {}, {}
for label_column in LABEL_COLUMNS:
    y[label_column] = d[f"{label_column}_a"].to_numpy(int)
    pa[label_column] = d[f"prediction_{label_column}_a"].to_numpy()
    pb[label_column] = d[f"prediction_{label_column}_b"].to_numpy()

metrics = {"AUROC": roc_auc_score, "AUPRC": average_precision_score, "Brier": brier_score_loss}


def both(metric, label_column, idx):
    """Metric of A and of B on the rows idx for one horizon."""
    # CHANGED: NO AVERAGING OVER REPEATS, ONE PREDICTION PER ROW
    a = metric(y[label_column][idx], pa[label_column][idx])
    b = metric(y[label_column][idx], pb[label_column][idx])
    return a, b


# point estimates of metrics on all test rows
all_rows = np.arange(len(d))
point = {}
for label_column in LABEL_COLUMNS:
    for m, f in metrics.items():
        point[(label_column, m)] = both(f, label_column, all_rows)

# paired bootstrap
rng = np.random.default_rng(args.seed)  # intialize rng
diffs = {}
for key in point:
    diffs[key] = []
for _ in range(args.n_boot):  # number of bootstraps --> 1000
   
    sampled_patients = rng.choice(patients, size=n_patients, replace=True)
    sampled_rows = []
    for patient_id in sampled_patients:
        sampled_rows.append(rows_per_patient[patient_id])
    i = np.concatenate(sampled_rows)
    for label_column in LABEL_COLUMNS:
        if y[label_column][i].min() == y[label_column][i].max():  # need positives and negatives for AUROC
            continue
        for m, f in metrics.items():
            a, b = both(f, label_column, i)
            diffs[(label_column, m)].append(a - b)

# make table of results
rows = []
for (label_column, m) in point:  # loop over horizon AND metric
    dd = np.array(diffs[(label_column, m)])
    lo, hi = np.percentile(dd, [2.5, 97.5])  # 95% CI of the difference
    tail = min((dd <= 0).mean(), (dd >= 0).mean())  # share of draws on the other side of 0
    a, b = point[(label_column, m)]
    rows.append({"horizon": label_column, "metric": m, name_a: a, name_b: b,
                 "difference": a - b, "ci_low": lo, "ci_high": hi,
                 "p": min(1.0, 2 * tail), "p_below_resolution": tail == 0, "n_draws": len(dd)})
res = pd.DataFrame(rows)

print(f"{len(d)} test rows of {n_patients} patients, {args.n_boot} paired bootstrap draws (patients resampled)")
print(f"difference = {name_a} - {name_b}  (Brier: lower is better, so there a negative difference means {name_a} is better)\n")

for r in res.to_dict("records"):
    p = f"< {2 / r['n_draws']:.4f}" if r["p_below_resolution"] else f"{r['p']:.3f}"
    print(f"  {r['horizon']:<9} {r['metric']:<6} {name_a} {r[name_a]:.3f} | "
          f"{name_b} {r[name_b]:.3f} | difference {r['difference']:+.3f} "
          f"(95% CI {r['ci_low']:+.3f} to {r['ci_high']:+.3f}) | p {p}")
if args.out:
    res.drop(columns="p_below_resolution").to_csv(args.out, index=False)
    print(f"\nsaved {args.out}")