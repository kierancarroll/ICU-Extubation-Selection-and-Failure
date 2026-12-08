"""
TBD add comment intro
"""

from sklearn.metrics import precision_recall_curve, roc_curve, auc
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from pathlib import Path
import pandas as pd
import json
# ---------------------------------------------
# PR & ROC curve
# ---------------------------------------------
FEATURE_SET = "list"  #! adapt: "all", "list" or "physiology": which training run to evaluate
REPO = Path("/local/data/ipv577/projects/ICU-Extubation-Selection-and-Failure")
DATA = REPO / "data"
RESULTS = REPO / "xgb_timing_prediction" / f"results_{FEATURE_SET}"

LABEL_COLUMNS = ["label_2h", "label_4h", "label_6h", "label_8h"]
HORIZON_COLORS_PR = ["#86b6ef", "#2a78d6", "#184f95", "#0d366b"]   # AUPRC
HORIZON_COLORS_ROC = ["#8fd4b0", "#3aa872", "#1f7a4f", "#0d4a2f"]   # AUROC
HORIZON_COLORS_CAL = ["#f4a3a0", "#e34948", "#b02a2a", "#6e1414"]   # calibration curves

with open(RESULTS / "test_metrics_clinician.json") as file:
    test_metrics = json.load(file)

predictions_table = pd.read_parquet(RESULTS / "test_predictions.parquet")
figure, axes = plt.subplots(1,2,figsize=(7, 3.5))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7})
pr_axis = axes[0]
roc_axis = axes[1]

for i, label_column in enumerate(LABEL_COLUMNS):
    labels = predictions_table[label_column].to_numpy()
    predictions = predictions_table[f"prediction_{label_column}"].to_numpy()

    # auprc
    precision, recall, thresholds = precision_recall_curve(labels, predictions)
    auprc = test_metrics[label_column]["auprc"]

    pr_axis.plot(recall, precision, color=HORIZON_COLORS_PR[i], label=f"{label_column} (AUPRC {auprc:.3f})")
    pr_axis.axhline(labels.mean(), linestyle="--", linewidth=1, color=HORIZON_COLORS_PR[i])   # no skill = prevalence

    # operating point: the 80 % recall threshold from training
    threshold = test_metrics[label_column]["threshold"]
    alarms = predictions >= threshold
    pr_axis.scatter(labels[alarms].sum() / labels.sum(), labels[alarms].mean(),
                 color=HORIZON_COLORS_PR[i], edgecolor="black", zorder=3)

    # auroc
    fpr, tpr, _ = roc_curve(labels, predictions)
    roc_auc = test_metrics[label_column]["auroc"]

    roc_axis.plot(fpr, tpr, color=HORIZON_COLORS_ROC[i], label=f"{label_column} (AUC {roc_auc:.3f})")


roc_axis.plot([0, 1], [0, 1], 'grey',linestyle="--", label='Random Guess')
pr_axis.plot([], [], linestyle="--", linewidth=1, color="grey", label="no skill (prevalence)") # empty line; just here to add the PR prevalence baselines as 1 item to the legend
pr_axis.set(xlabel="recall", ylabel="precision", title="PR curve per horizon (test set)",
         xlim=(0, 1), ylim=(0, 1))
pr_axis.legend()

roc_axis.set(xlabel="FPR", ylabel="TPR", title=f"ROC per horizon (test set)",
         xlim=(0, 1), ylim=(0, 1))
roc_axis.legend()

figure.savefig(RESULTS / f"pr_roc_curves_{FEATURE_SET}_features.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------
# Calibration plot
# ---------------------------------------------

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7})
figure, axis = plt.subplots(figsize=(3.5, 3.5))

top = 0
for i, label_column in enumerate(LABEL_COLUMNS):
    labels = predictions_table[label_column].to_numpy()
    predictions = predictions_table[f"prediction_{label_column}"].to_numpy()

    # returns the observed fraction first, then the mean prediction; quantile = same number of rows per bin
    fraction_positives, mean_predicted = calibration_curve(labels, predictions, n_bins=10, strategy="quantile")

    axis.plot(mean_predicted, fraction_positives, marker="o", markersize=3, color=HORIZON_COLORS_CAL[i], label=label_column)
    top = max(top, mean_predicted.max(), fraction_positives.max())

top = top * 1.1      # zoom to the range where the data is

axis.set_xscale("log")
axis.set_yscale("log")
axis.set(xlim=(1e-4, top), ylim=(1e-4, top))

axis.plot([0, 1], [0, 1], 'grey',linestyle="--", label='Perfectly calibrated model')

axis.plot([0, top], [0, top], color="grey", linestyle="--", label="perfect calibration")
axis.set(xlabel="mean predicted probability (per decile)", ylabel="observed fraction of positives",
         title="Calibration (test set)", xlim=(0, top), ylim=(0, top))
axis.legend()

figure.savefig(RESULTS / f"calibration_curve_{FEATURE_SET}_features.png", dpi=200, bbox_inches="tight")

