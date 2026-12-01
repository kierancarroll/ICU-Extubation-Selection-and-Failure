"""
Paired comparison of two models on the same patients, using the out-of-fold predictions of the repeated nested CV 
(oof_predictions.csv: person_id, p_r0, p_r1, p_r2, p_mean, y).

Per metric it prints: model A and B (mean over repeats), the difference A - B,
a paired-bootstrap 95% CI of that difference and a two-sided p-value.

Paired bootstrap: draw the patients with replacement (important the same draw for both models), compute in every repeat the metric of A and B 
on that draw by selecting the predicted value for those patients in each repeat, and average the differences over the repeats 
-> one difference per draw. Then the 95% CI is the 2.5th-97.5th percentile of these differences.
p-value = 2 x the share of draws on the other side of 0 (note 0 outside the 95% CI means p < 0.05 and vice versa).

Run:
  python evaluation/compare_models.py xgb_failure_prediction/nested_cv_list/oof_predictions.csv \
        xgb_failure_prediction/nested_cv_all/oof_predictions.csv --names XGB-list XGB-all
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("a", help="oof_predictions.csv of model A")
ap.add_argument("b", help="oof_predictions.csv of model B")
ap.add_argument("--names", nargs=2, default=["A", "B"], help="names of model A and B in the output")
ap.add_argument("--n-boot", type=int, default=2000, help="number of bootstrap draws")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=None, help="optional CSV to save the result table (no patient data)")
args = ap.parse_args()
name_a, name_b = args.names

# the same patients, the same repeats
A, B = pd.read_csv(args.a), pd.read_csv(args.b) #load csv files
reps = [c for c in A.columns if re.fullmatch(r"p_r\d+", c) and c in B.columns]   # find repeat columns present in both files
assert reps, "no common repeat columns (p_r0, p_r1, ...) in the two files" #ensure we have common repeat columns in both files

# merge (on person_id) just label and repeat scores for both models (use suffixes to keep them apart).
# validate one_to_one checks that each person_id appears at most once in A and at most once in B so that the merge doesn't silently create extra rows 
d = A[["person_id", "y"] + reps].merge(B[["person_id", "y"] + reps], on="person_id", suffixes=("_a", "_b"), validate="one_to_one")
assert len(d) == len(A) == len(B), "the two files do not contain exactly the same patients"
assert (d["y_a"] == d["y_b"]).all(), "the outcome differs between the two files"
y = d["y_a"].to_numpy(int) #convert labels to numpy ints for fast processing
pa = d[[f"{c}_a" for c in reps]].to_numpy()  # all repeat scores for model A
pb = d[[f"{c}_b" for c in reps]].to_numpy()  # all repeat scores for model B
n = len(y) #number of patients

metrics = {"AUROC": roc_auc_score, "AUPRC": average_precision_score, "Brier": brier_score_loss}


def both(metric, idx):
    """Metric of A and of B on the patients idx, then averaged over the repeats."""
    a = np.mean([metric(y[idx], pa[idx, j]) for j in range(len(reps))])
    b = np.mean([metric(y[idx], pb[idx, j]) for j in range(len(reps))])
    return a, b


# point estimates of metrics on all patients
point = {m: both(f, np.arange(n)) for m, f in metrics.items()}

# paired bootstrap
rng = np.random.default_rng(args.seed) # intialize rng
diffs = {m: [] for m in metrics} # want for each metric the differences in the metrics between the two models for all n_boot bootstraps
for _ in range(args.n_boot): #number of bootstraps
    i = rng.integers(0, n, n) # one random draw of patients with replacement, used for both models
    if y[i].min() == y[i].max():  # need failures and non-failures for metric like AUROC to be defined
        continue
    for m, f in metrics.items():
        a, b = both(f, i) #get metric for both models for this sample of patients, averaged over the repeats
        diffs[m].append(a - b) #append difference between models on this metric on this bootstrap sample

# make table of results
rows = []
for m in metrics: #loop over metrics
    dd = np.array(diffs[m]) 
    lo, hi = np.percentile(dd, [2.5, 97.5]) # 95% CI of metric of bootstrap samples
    tail = min((dd <= 0).mean(), (dd >= 0).mean())  # share of draws on the other side of 0
    rows.append({"metric": m, name_a: point[m][0], name_b: point[m][1], # point estimates per model (on all patients, averaged over repeats)
                 "difference": point[m][0] - point[m][1], "ci_low": lo, "ci_high": hi, 
                 "p": min(1.0, 2 * tail), "p_below_resolution": tail == 0}) #two-sided p-value
res = pd.DataFrame(rows)

print(f"{n} patients ({y.sum()} failures), {len(reps)} repeats, {len(diffs['AUROC'])} paired bootstrap draws")
print(f"difference = {name_a} - {name_b}  (Brier: lower is better, so there a negative difference means {name_a} is better)\n")

for r in res.itertuples(index=False): #loop over rows (each row is an object whose columns you can access)
    p = f"< {2 / len(diffs[r.metric]):.4f}" if r.p_below_resolution else f"{r.p:.3f}"
    print(f"  {r.metric:<6} {name_a} {point[r.metric][0]:.3f} | "
          f"{name_b} {point[r.metric][1]:.3f} | difference {r.difference:+.3f} "
          f"(95% CI {r.ci_low:+.3f} to {r.ci_high:+.3f}) | p {p}")
if args.out:
    res.drop(columns="p_below_resolution").to_csv(args.out, index=False) #save to csv without below resolution flag and without row indices as first column
    print(f"\nsaved {args.out}")
