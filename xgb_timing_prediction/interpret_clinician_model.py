"""
Performance and SHAP interpretation figures of the final clinician models (one per horizon) of one training run.
Same chart style as xgb_failure_prediction/interpret_failure_model.py, so M1 and M2 figures can be compared directly.

Reads what evaluate_clinician_xgb.py saved (test_predictions.parquet, test_metrics_clinician.json, shap_label_*h.parquet)
and the final models, and makes (in results_<feature_set>/figures/):
  fig1_performance.png              ROC, precision-recall and calibration curves on the test set, one line per horizon
  fig2_shap_importance_{label}.png  top 15 clinical variables by mean |SHAP| (all summaries of a variable added up),
                                    coloured by feature group (physiology, settings, treatment, ...)
  fig3_shap_beeswarm_{label}.png    top 15 single features: SHAP per row, coloured by the feature's value
  fig4_dependence_ale_{label}.png   SHAP dependence + ALE curve for guideline variables, with literature thresholds
  fig5_group_shares.png             share of the total mean |SHAP| per feature group, one bar per horizon
and the numbers behind them (no patient data): performance.csv, shap_importance.csv, shap_group_shares.csv, ale.csv

Patients with a long ventilation have many more rows than short ones. To let every patient count once,
mean |SHAP| is first averaged over the rows of a patient and then over the patients.

Run: python xgb_timing_prediction/interpret_clinician_model.py --feature_set all
"""
import sys
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import precision_recall_curve, roc_curve
from statsmodels.api import GLM, add_constant, families

# ------------------------------------------------
# 1) settings
# ------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--feature_set", default="all", choices=["all", "list", "physiology"], help="which training run to interpret")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
FEATURE_SET = args.feature_set
SEED = args.seed

REPO = Path(__file__).resolve().parents[1]   # repository root, wherever the repo is
DATA = REPO / "data"
RESULTS = REPO / "xgb_timing_prediction" / f"results_{FEATURE_SET}"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(exist_ok=True)
MODEL_FILE_PATTERN = "xgb_clinician_{label_column}.json"

LABEL_COLUMNS = ["label_2h", "label_4h", "label_6h", "label_8h"]
NON_FEATURE_COLUMNS = ["person_id", "episode_id", "pred_dt",
                       "label_2h", "label_4h", "label_6h", "label_8h", "split", "fold"]
N_TOP = 15
N_SAMPLE_ROWS = 20000        # random test rows in the beeswarm and dependence plots, more is just an unreadable blob
N_CALIBRATION_BINS = 20      # equal-count bins: most predicted risks are below 5%, equal-width bins would be empty
ALE_LABEL = "label_4h"       # horizon for the dependence + ALE figure
N_ALE_BINS = 10

# summaries that belong to one clinical variable: heart_rate_last, heart_rate_mean_6h, ... -> heart_rate
STAT_SUFFIXES = ["_last", "_mean_6h", "_min_24h", "_max_24h", "_slope_24h"]

sys.path.insert(0, str(REPO / "data_preparation" / "clinician_prediction"))
from feature_list import SETTINGS_FEATURES, TREATMENT_FEATURES, MIXED_FEATURES

# not physiology and not a clinician decision: who the patient is and how long they have been ventilated
CONTEXT_FEATURES = ["age", "is_male", "weight_kg", "height_cm", "bmi", "admitted_from", "adm_surgical",
                    "apache_ii_score", "admission_reason", "dx", "hours_on_vent", "hours_since_admission"]

# guideline variables for the dependence / ALE figure: same variables and thresholds as for the failure model
# Sources: MacIntyre et al., Chest 2001 (ACCP/AARC/ACCCM weaning guideline: Recommendation 2 and Table 3);
#          Boles et al., Eur Respir J 2007 (international weaning consensus: readiness and SBT-failure criteria);
#          Yang & Tobin, N Engl J Med 1991 (RSBI); Mokhlesi et al., Respir Care 2007 (PaCO2 >= 44 mmHg).
GUIDE = {
    "peep_set_last":    ("PEEP set (cmH2O)", [8], "readiness: PEEP ≤ 8 (Boles 2007; MacIntyre 2001: 5–8)"),
    "fio2_set_last":    ("FiO2 set (fraction)", [0.4, 0.5], "readiness: FiO2 ≤ 0.4–0.5 (MacIntyre 2001)"),
    "pf_ratio_last":    ("P/F ratio (mmHg)", [150, 200], "readiness: P/F ≥ 150–200 (MacIntyre 2001)"),
    "rsbi_mean_6h":     ("RSBI, mean last 6 h", [105], "readiness: RSBI < 105 (Yang & Tobin 1991)"),
    "pco2_last":        ("pCO2 (mmHg)", [44], "risk: PaCO2 ≥ 44 (Mokhlesi 2007)"),
    "heart_rate_last":  ("Heart rate (/min)", [140], "readiness: HR ≤ 140; SBT failure: > 140 (Boles 2007)"),
    "temperature_last": ("Temperature (°C)", [38], "trial entry: T ≤ 38 °C (MacIntyre 2001)"),
    "gcs_em_last":      ("GCS eye + motor", [], "no E+M threshold: guidelines use total GCS"),
}

# chart style: same colours and settings as interpret_failure_model.py
TEXT, TEXT2, MUTED, GRID = "#0b0b0b", "#52514e", "#8f8e8a", "#e6e5e1"
BLUE, ORANGE, RED, POINT = "#2a78d6", "#eb6834", "#e34948", "#b3b2ad"
VALUE_COLORS = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
HORIZON_COLORS = {"label_2h": "#86b6ef", "label_4h": "#2a78d6", "label_6h": "#184f95", "label_8h": "#0d366b"}
GROUP_COLORS = {"physiology": BLUE, "mixed": "#86b6ef", "context": POINT,
                "settings": RED, "treatment": ORANGE, "measurement process": TEXT2}
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelcolor": TEXT,
    "axes.edgecolor": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def hours_of(label_column):
    return label_column.replace("label_", "").replace("h", " h")      # "label_4h" -> "4 h"


def logit(predictions):
    predictions = np.clip(predictions, 1e-6, 1 - 1e-6)               # avoid log(0)
    return np.log(predictions / (1 - predictions))


def save_figure(figure, file_name):
    figure.savefig(FIGURES / file_name)
    plt.close(figure)
    print(f"  saved {FIGURES / file_name}")


# ------------------------------------------------
# 2) test rows, loaded exactly as in evaluate_clinician_xgb.py (also needed to recompute predictions for the ALE)
# ------------------------------------------------
features = pd.read_parquet(DATA / "clinician_features.parquet")
for column_name in features.columns:
    if column_name in NON_FEATURE_COLUMNS:
        continue
    if not pd.api.types.is_numeric_dtype(features[column_name]):
        features[column_name] = features[column_name].astype("category")
split = pd.read_csv(DATA / "clinician_split.csv")
features = features.merge(split, on="person_id", how="left", validate="many_to_one")
test_rows = features[features["split"] == "test"].reset_index(drop=True)

with open(RESULTS / "best_params_clinician.json") as file:
    feature_columns = json.load(file)["feature_columns"]
with open(RESULTS / "test_metrics_clinician.json") as file:
    test_metrics = json.load(file)
test_predictions = pd.read_parquet(RESULTS / "test_predictions.parquet")
assert (test_predictions["person_id"].to_numpy() == test_rows["person_id"].to_numpy()).all(), "row order differs from the test set"

# ------------------------------------------------
# 3) map every feature column to its clinical variable and its group
# ------------------------------------------------
variable_of = {}     # feature column -> clinical variable
group_of = {}        # clinical variable -> feature group
for column_name in feature_columns:
    # measurement timing stays its own variable, so it is not mixed with the measured value
    if column_name.endswith("_since_last"):
        variable_name = column_name.replace("_since_last", " (timing)")
        variable_of[column_name] = variable_name
        group_of[variable_name] = "measurement process"
        continue

    variable_name = column_name
    for suffix in STAT_SUFFIXES:
        if column_name.endswith(suffix):
            variable_name = column_name[:-len(suffix)]
            break
    variable_of[column_name] = variable_name

    group = "physiology"
    for name in CONTEXT_FEATURES:
        if column_name == name or column_name.startswith(name + "_"):
            group = "context"
    for name in MIXED_FEATURES:
        if column_name == name or column_name.startswith(name + "_"):
            group = "mixed"
    for name in SETTINGS_FEATURES:
        if column_name == name or column_name.startswith(name + "_"):
            group = "settings"
    for name in TREATMENT_FEATURES:
        if column_name == name or column_name.startswith(name + "_"):
            group = "treatment"
    group_of[variable_name] = group

# number of features (summaries) per clinical variable, shown next to the variable name
n_features_of = {}
for column_name in feature_columns:
    variable_name = variable_of[column_name]
    n_features_of[variable_name] = n_features_of.get(variable_name, 0) + 1

print(f"{len(feature_columns)} features -> {len(n_features_of)} clinical variables")
for group in GROUP_COLORS:
    n_variables = 0
    for variable_name in group_of:
        if group_of[variable_name] == group:
            n_variables += 1
    print(f"  {group}: {n_variables} variables")

# ------------------------------------------------
# 4) figure 1: ROC, precision-recall and calibration on the test set, one line per horizon
#    AUROC/AUPRC + 95% CI are taken from test_metrics_clinician.json (patient bootstrap), not recomputed
# ------------------------------------------------
print("Figure 1: performance")
performance_rows = []
figure, axes = plt.subplots(1, 3, figsize=(14, 4.4))
roc_axis, pr_axis, calibration_axis = axes

roc_axis.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED, label="chance (0.5)")
pr_axis.plot([], [], ls="--", lw=1, color=MUTED, label="no skill (= prevalence)")     # legend entry only
all_predictions = []
calibration_points = []

for label_column in LABEL_COLUMNS:
    labels = test_predictions[label_column].to_numpy()
    predictions = test_predictions[f"prediction_{label_column}"].to_numpy()
    all_predictions.append(predictions)
    metrics = test_metrics[label_column]
    color = HORIZON_COLORS[label_column]

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, predictions)
    roc_axis.plot(false_positive_rate, true_positive_rate, lw=1.5, color=color,
                  label=f"{hours_of(label_column)}: {metrics['auroc']:.3f} ({metrics['auroc_ci'][0]:.3f} to {metrics['auroc_ci'][1]:.3f})")

    precision, recall, _ = precision_recall_curve(labels, predictions)
    pr_axis.plot(recall, precision, lw=1.5, color=color,
                 label=f"{hours_of(label_column)}: {metrics['auprc']:.3f} ({metrics['auprc_ci'][0]:.3f} to {metrics['auprc_ci'][1]:.3f})")
    pr_axis.axhline(labels.mean(), ls="--", lw=1, color=color, alpha=0.7)

    # calibration intercept and slope, as in the failure model: logistic regression of the outcome on logit(prediction)
    # intercept ideally 0 (> 0: risks too low on average), slope ideally 1 (< 1: predictions too extreme)
    intercept = GLM(labels, np.ones(len(predictions)), family=families.Binomial(), offset=logit(predictions)).fit().params[0]
    slope = GLM(labels, add_constant(logit(predictions)), family=families.Binomial()).fit().params[1]

    # equal-count bins: mean predicted risk vs observed extubation rate per bin
    order = np.argsort(predictions)
    mean_predicted = []
    observed_rate = []
    for bin_rows in np.array_split(order, N_CALIBRATION_BINS):
        mean_predicted.append(predictions[bin_rows].mean())
        observed_rate.append(labels[bin_rows].mean())
    mean_predicted = np.array(mean_predicted)
    observed_rate = np.array(observed_rate)
    has_events = observed_rate > 0          # a bin without extubations cannot be shown on the log scale
    calibration_axis.plot(mean_predicted[has_events], observed_rate[has_events], marker="o", markersize=3.5, lw=1.5,
                          color=color, label=f"{hours_of(label_column)}: intercept {intercept:.2f}, slope {slope:.2f}")
    calibration_points.append(mean_predicted[has_events])
    calibration_points.append(observed_rate[has_events])

    performance_rows.append({"horizon": label_column, "prevalence": metrics["prevalence"],
                             "auroc": metrics["auroc"], "auroc_ci_low": metrics["auroc_ci"][0], "auroc_ci_high": metrics["auroc_ci"][1],
                             "auprc": metrics["auprc"], "auprc_ci_low": metrics["auprc_ci"][0], "auprc_ci_high": metrics["auprc_ci"][1],
                             "brier": metrics["brier"], "calibration_intercept": intercept, "calibration_slope": slope})

roc_axis.set(title="ROC curve", xlabel="1 − specificity", ylabel="sensitivity", xlim=(0, 1), ylim=(0, 1))
roc_axis.legend(loc="lower right", fontsize=9, title="AUROC (95% CI)", title_fontsize=9)
pr_axis.set(title="Precision-recall curve", xlabel="recall (sensitivity)", ylabel="precision (PPV)", xlim=(0, 1), ylim=(0, 1))
pr_axis.legend(loc="upper right", fontsize=9, title="AUPRC (95% CI)", title_fontsize=9)

# log scale on both axes: with 1-3% prevalence almost all predictions are close to 0
calibration_values = np.concatenate(calibration_points)
lowest, highest = calibration_values.min() * 0.7, min(1.0, calibration_values.max() * 1.4)
calibration_axis.plot([lowest, highest], [lowest, highest], ls="--", lw=1, color=MUTED, label="perfect calibration")
histogram_axis = calibration_axis.twinx()                     # histogram of the predictions along the bottom
counts, _, _ = histogram_axis.hist(np.concatenate(all_predictions), bins=np.geomspace(lowest, highest, 40), color=POINT, alpha=0.5)
histogram_axis.set_ylim(0, counts.max() * 5)                  # bars fill the bottom fifth of the panel
histogram_axis.set_axis_off()
calibration_axis.set(xscale="log", yscale="log", xlim=(lowest, highest), ylim=(lowest, highest),
                     title="Calibration", xlabel="predicted risk (log scale)", ylabel="observed extubation rate (log scale)")
calibration_axis.legend(loc="upper left", fontsize=8.5)
figure.suptitle(f"Held-out test set, {test_predictions['person_id'].nunique()} patients, {len(test_predictions)} prediction times "
                f"({FEATURE_SET} features), one line per horizon; 95% patient-bootstrap CI", fontsize=11, color=TEXT2, y=1.02)
save_figure(figure, "fig1_performance.png")
pd.DataFrame(performance_rows).to_csv(RESULTS / "performance.csv", index=False)

# ------------------------------------------------
# 5) per horizon: importance per variable, group shares, figures 2 and 3
# ------------------------------------------------
importance_per_horizon = {}
shares_per_horizon = {}
shap_tables = {}

for label_column in LABEL_COLUMNS:
    shap_table = pd.read_parquet(RESULTS / f"shap_{label_column}.parquet")
    assert (shap_table["person_id"].to_numpy() == test_rows["person_id"].to_numpy()).all(), "row order differs from the test set"
    shap_tables[label_column] = shap_table

    # add up the summaries of one variable (SHAP values are additive), per row
    per_variable = shap_table[feature_columns].T.groupby(variable_of).sum().T

    # mean |SHAP| per patient first, then over patients: every patient counts once
    absolute = per_variable.abs()
    absolute["person_id"] = shap_table["person_id"].to_numpy()
    importance = absolute.groupby("person_id").mean().mean().sort_values(ascending=False)
    importance_per_horizon[label_column] = importance

    # share of the total importance per group
    shares = {}
    for group in GROUP_COLORS:
        shares[group] = 0.0
    for variable_name in importance.index:
        shares[group_of[variable_name]] += importance[variable_name]
    total = importance.sum()
    for group in shares:
        shares[group] = shares[group] / total
    shares_per_horizon[label_column] = shares

    print(f"{label_column}: top 5 = {', '.join(importance.index[:5])}")

    # --- figure 2: top 15 clinical variables, coloured by group ---
    print(f"Figure 2: SHAP importance, {label_column}")
    top = importance.head(N_TOP).iloc[::-1]          # reversed: largest at the top of the plot
    bar_colors = []
    tick_labels = []
    for variable_name in top.index:
        bar_colors.append(GROUP_COLORS[group_of[variable_name]])
        tick_labels.append(f"{variable_name}  ({n_features_of[variable_name]})")

    figure, axis = plt.subplots(figsize=(7.5, 6))
    positions = np.arange(len(top))
    axis.barh(positions, top.to_numpy(), height=0.62, color=bar_colors)
    axis.set_yticks(positions, tick_labels)
    axis.grid(axis="y", visible=False)
    axis.set(xlabel="mean |SHAP| (log-odds), patient-weighted",
             title=f"Which clinical variables drive the predictions? ({hours_of(label_column)})")
    legend_entries = []                  # coloured boxes for the legend, nothing is plotted
    for group in GROUP_COLORS:
        legend_entries.append(Patch(color=GROUP_COLORS[group], label=group))
    axis.legend(handles=legend_entries, loc="lower right", fontsize=9)
    axis.text(0, -0.16, "(n) = number of features summed into the variable (last, mean, min, max, slope)",
              transform=axis.transAxes, fontsize=8.5, color=TEXT2)
    save_figure(figure, f"fig2_shap_importance_{label_column}.png")

    # --- figure 3: beeswarm of the top 15 single features on a random sample of rows ---
    print(f"Figure 3: SHAP beeswarm, {label_column}")
    single_importance = shap_table[feature_columns].abs().mean().sort_values(ascending=False)
    top_features = list(single_importance.head(N_TOP).index[::-1])
    rng = np.random.default_rng(SEED)
    sample_rows = rng.choice(len(shap_table), size=min(N_SAMPLE_ROWS, len(shap_table)), replace=False)

    figure, axis = plt.subplots(figsize=(8.5, 6.5))
    for position, feature_name in enumerate(top_features):
        shap_values = shap_table[feature_name].to_numpy()[sample_rows]
        jitter = position + rng.uniform(-0.32, 0.32, len(sample_rows))
        values = test_rows[feature_name].iloc[sample_rows]
        if pd.api.types.is_numeric_dtype(values):
            value_rank = values.rank(pct=True).to_numpy()        # colour by rank, so outliers do not dominate
            is_missing = np.isnan(value_rank)
            axis.scatter(shap_values[is_missing], jitter[is_missing], s=5, color=POINT, alpha=0.5, linewidths=0)
            axis.scatter(shap_values[~is_missing], jitter[~is_missing], s=5, c=VALUE_COLORS(value_rank[~is_missing]),
                         alpha=0.75, linewidths=0)
        else:
            axis.scatter(shap_values, jitter, s=5, color=POINT, alpha=0.5, linewidths=0)
    axis.axvline(0, color=MUTED, lw=1)
    axis.set_yticks(range(len(top_features)), top_features)
    axis.grid(axis="y", visible=False)
    axis.set(xlabel=f"SHAP value (effect on log-odds of extubation within {hours_of(label_column)})",
             title="Top 15 features: effect per prediction time, coloured by the feature's value")
    color_bar = figure.colorbar(plt.cm.ScalarMappable(cmap=VALUE_COLORS), ax=axis, fraction=0.03, pad=0.02, ticks=[0, 1])
    color_bar.ax.set_yticklabels(["low", "high"])
    color_bar.set_label("feature value (grey = missing or categorical)", color=TEXT2)
    color_bar.outline.set_visible(False)
    save_figure(figure, f"fig3_shap_beeswarm_{label_column}.png")

# ------------------------------------------------
# 6) figure 4: SHAP dependence + ALE for the guideline variables (one horizon)
#    positive values = higher chance that the clinician extubates within the horizon
# ------------------------------------------------
def accumulated_local_effect(model, rows, feature_name, bin_edges):
    """ALE of one feature (log-odds) on the bin edges: move every row to the lower and upper edge of its bin,
    average the change in prediction per bin and add these up. Centred, so the average effect is 0."""
    rows = rows[rows[feature_name].notna()]
    n_bins = len(bin_edges) - 1
    bin_of_row = np.clip(np.searchsorted(bin_edges, rows[feature_name].to_numpy(), side="left"), 1, n_bins) - 1
    rows_at_lower_edge = rows.copy()
    rows_at_upper_edge = rows.copy()
    rows_at_lower_edge[feature_name] = bin_edges[bin_of_row]
    rows_at_upper_edge[feature_name] = bin_edges[bin_of_row + 1]
    change = (model.predict(xgb.DMatrix(rows_at_upper_edge, enable_categorical=True), output_margin=True)
              - model.predict(xgb.DMatrix(rows_at_lower_edge, enable_categorical=True), output_margin=True))
    rows_per_bin = np.bincount(bin_of_row, minlength=n_bins)
    mean_change = np.divide(np.bincount(bin_of_row, weights=change, minlength=n_bins), rows_per_bin,
                            out=np.zeros(n_bins), where=rows_per_bin > 0)
    curve = np.concatenate([[0.0], np.cumsum(mean_change)])
    bin_centres = (curve[:-1] + curve[1:]) / 2
    return curve - np.sum(bin_centres * rows_per_bin) / rows_per_bin.sum()


print(f"Figure 4: dependence + ALE, {ALE_LABEL}")
model = xgb.Booster()
model.load_model(RESULTS / MODEL_FILE_PATTERN.format(label_column=ALE_LABEL))
feature_rows = test_rows[feature_columns]
shap_table = shap_tables[ALE_LABEL]

guide_features = []
for feature_name in GUIDE:
    if feature_name in feature_columns and pd.api.types.is_numeric_dtype(feature_rows[feature_name]) \
            and feature_rows[feature_name].notna().sum() > 50:
        guide_features.append(feature_name)

rng = np.random.default_rng(SEED)
sample_rows = rng.choice(len(feature_rows), size=min(N_SAMPLE_ROWS, len(feature_rows)), replace=False)
ale_rows = []
n_columns = min(4, len(guide_features))
n_rows = int(np.ceil(len(guide_features) / n_columns))
figure, axes = plt.subplots(n_rows, n_columns, figsize=(4 * n_columns, 3.4 * n_rows), squeeze=False)
for axis, feature_name in zip(axes.flat, guide_features):
    title, thresholds, note = GUIDE[feature_name]
    values = feature_rows[feature_name].to_numpy()[sample_rows]
    shap_values = shap_table[feature_name].to_numpy()[sample_rows]
    is_observed = ~np.isnan(values)
    axis.scatter(values[is_observed], shap_values[is_observed], s=4, color=POINT, alpha=0.35, linewidths=0,
                 label="SHAP, per prediction time")

    bin_edges = np.unique(np.quantile(feature_rows[feature_name].dropna(), np.linspace(0, 1, N_ALE_BINS + 1)))
    if len(bin_edges) >= 3:
        ale_curve = accumulated_local_effect(model, feature_rows, feature_name, bin_edges)
        axis.plot(bin_edges, ale_curve, color=ORANGE, lw=2, label="ALE")
        for edge, effect in zip(bin_edges, ale_curve):
            ale_rows.append({"horizon": ALE_LABEL, "feature": feature_name, "x": edge, "ale": effect})
    for threshold in thresholds:
        axis.axvline(threshold, ls="--", lw=1.2, color=TEXT2, label="literature threshold" if threshold == thresholds[0] else None)
    axis.axhline(0, color=MUTED, lw=0.8)

    lowest_x, highest_x = np.nanpercentile(feature_rows[feature_name], [1, 99])
    if thresholds:                                   # always keep the threshold lines in view
        lowest_x, highest_x = min(lowest_x, min(thresholds)), max(highest_x, max(thresholds))
    margin = (highest_x - lowest_x) * 0.03
    axis.set_xlim(lowest_x - margin, highest_x + margin)
    axis.set(title=title, xlabel=note, ylabel="effect on log-odds")
    axis.xaxis.label.set_color(TEXT2)
    axis.xaxis.label.set_size(8)
for axis in list(axes.flat)[len(guide_features):]:
    axis.set_visible(False)
handles, labels = axes.flat[0].get_legend_handles_labels()
figure.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=9.5, markerscale=4)
figure.suptitle(f"Do clinicians extubate where the guidelines say they should? (extubation within {hours_of(ALE_LABEL)})",
                fontsize=13, fontweight="bold", y=1.01)
figure.tight_layout()
save_figure(figure, f"fig4_dependence_ale_{ALE_LABEL}.png")
pd.DataFrame(ale_rows).to_csv(RESULTS / "ale.csv", index=False)

# ------------------------------------------------
# 7) figure 5: group shares over the horizons (stacked bars) + tables
# ------------------------------------------------
print("Figure 5: group shares")
figure, axis = plt.subplots(figsize=(6.5, 4.4))
horizon_names = []
for label_column in LABEL_COLUMNS:
    horizon_names.append(hours_of(label_column))
bottom = np.zeros(len(LABEL_COLUMNS))
for group in GROUP_COLORS:
    group_shares = []
    for label_column in LABEL_COLUMNS:
        group_shares.append(shares_per_horizon[label_column][group])
    axis.bar(horizon_names, group_shares, bottom=bottom, width=0.62, color=GROUP_COLORS[group], label=group)
    bottom = bottom + np.array(group_shares)
axis.grid(axis="x", visible=False)
axis.set(xlabel="horizon", ylabel="share of total mean |SHAP|", ylim=(0, 1),
         title=f"What does the model rely on? ({FEATURE_SET} features)")
axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
save_figure(figure, "fig5_group_shares.png")

importance_table = pd.DataFrame(importance_per_horizon)
importance_table.insert(0, "group", importance_table.index.map(group_of))
importance_table.to_csv(RESULTS / "shap_importance.csv", index_label="variable")
pd.DataFrame(shares_per_horizon).to_csv(RESULTS / "shap_group_shares.csv", index_label="group")

print("\nperformance on the test set:")
print(pd.DataFrame(performance_rows).set_index("horizon").round(3).to_string())
print("\nshare of total mean |SHAP| per group:")
print(pd.DataFrame(shares_per_horizon).round(3).to_string())
print(f"\nsaved figures to {FIGURES}")