"""
Shared evaluation for every model (ExpertRuleFit, XGBoost, logistic baselines).

Metrics: AUROC, AUPRC, Brier score, precision / recall / specificity / NPV / F1 at a
threshold, calibration intercept & slope, with bootstrap 95% CIs, plus a figure
with ROC, precision-recall and calibration curves.

Use from Python:   evaluate_predictions(y, p, threshold, out_dir, name)
Or from the shell, for any CSV with columns y and p (e.g. XGBoost output):
    python -m erf.evaluate test_predictions.csv --threshold 0.15 --out results/xgb
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             roc_curve, precision_recall_curve)


# ---- threshold ------------------------------------------------------------------
def threshold_for_recall(y, p, target_recall):
    """Highest threshold whose recall is still >= target (choose this on TRAIN CV predictions)."""
    y, p = np.asarray(y), np.asarray(p)
    for t in np.sort(np.unique(p))[::-1]:
        if (p[y == 1] >= t).mean() >= target_recall:
            return float(t)
    return float(p.min())


# ---- calibration intercept / slope -------------------------------------------------
def _logistic_fit(x, y, offset, fit_slope, n_iter=50):
    """Tiny Newton solver: logit P(y) = a + b*x + offset (b fixed at 0 if not fit_slope)."""
    X = np.column_stack([np.ones_like(x), x]) if fit_slope else np.ones((len(x), 1))
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-(X @ beta + offset)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def calibration_intercept_slope(y, p):
    """Calibration-in-the-large (ideal 0) and calibration slope (ideal 1)."""
    y = np.asarray(y, float)
    lp = np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1))
    intercept = _logistic_fit(lp, y, offset=lp, fit_slope=False)[0]
    if np.ptp(lp) < 1e-9:            # constant prediction (e.g. empty model): slope undefined
        return float(intercept), float("nan")
    slope = _logistic_fit(lp, y, offset=np.zeros_like(lp), fit_slope=True)[1]
    return float(intercept), float(slope)


# ---- metrics -------------------------------------------------------------------------
def threshold_metrics(y, p, t):
    pred = p >= t
    tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
    fn, tn = np.sum(~pred & (y == 1)), np.sum(~pred & (y == 0))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return {"precision": prec, "recall": rec,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "npv": tn / (tn + fn) if tn + fn else np.nan,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else np.nan,
            "flagged_pct": pred.mean() * 100}


def all_metrics(y, p, threshold):
    y, p = np.asarray(y, int), np.asarray(p, float)
    cal_int, cal_slope = calibration_intercept_slope(y, p)
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p),
            # scaled Brier: 1 - Brier / Brier of always predicting the prevalence
            "Brier_scaled": 1 - brier_score_loss(y, p) / (y.mean() * (1 - y.mean())),
            "cal_intercept": cal_int, "cal_slope": cal_slope,
            **threshold_metrics(y, p, threshold)}


def bootstrap_metrics(y, p, threshold, n_boot=1000, seed=42):
    """Point estimate + percentile 95% CI for every metric (threshold kept fixed)."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    point = all_metrics(y, p, threshold)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():            # need both classes
            boot.append(all_metrics(y[i], p[i], threshold))
    boot = pd.DataFrame(boot)
    with warnings.catch_warnings():            # all-NaN metric (e.g. slope of a constant model)
        warnings.simplefilter("ignore", RuntimeWarning)
        rows = [{"metric": k, "value": v,
                 "ci_low": np.nanpercentile(boot[k], 2.5), "ci_high": np.nanpercentile(boot[k], 97.5)}
                for k, v in point.items()]
    rows.append({"metric": "threshold", "value": threshold, "ci_low": np.nan, "ci_high": np.nan})
    rows.append({"metric": "prevalence (AUPRC of random model)", "value": y.mean(),
                 "ci_low": np.nan, "ci_high": np.nan})
    return pd.DataFrame(rows)


def calibration_table(y, p, n_bins=10):
    """Observed vs predicted risk per quantile bin of the predicted risk."""
    d = pd.DataFrame({"y": y, "p": p})
    if d["p"].nunique() < 2:          # constant prediction: one bin
        d["bin"] = "all"
    else:
        d["bin"] = pd.qcut(d["p"], q=n_bins, duplicates="drop")
    return (d.groupby("bin", observed=True)
             .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
             .reset_index())


# ---- figure ---------------------------------------------------------------------------
def plot_curves(y, p, threshold, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MAIN, REF, MUTED = "#2b6cb0", "#9aa1ab", "#4a5260"
    y, p = np.asarray(y, int), np.asarray(p, float)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))

    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot([0, 1], [0, 1], ls="--", lw=1, color=REF)
    ax[0].plot(fpr, tpr, lw=2, color=MAIN)
    ax[0].set(xlabel="1 - specificity", ylabel="Sensitivity (recall)",
              title=f"ROC  (AUROC {roc_auc_score(y, p):.3f})")

    prec, rec, _ = precision_recall_curve(y, p)
    ax[1].axhline(y.mean(), ls="--", lw=1, color=REF)
    ax[1].text(0.99, y.mean(), " random model", color=MUTED, ha="right", va="bottom", fontsize=9)
    ax[1].plot(rec, prec, lw=2, color=MAIN)
    tm = threshold_metrics(y, p, threshold)
    ax[1].plot(tm["recall"], tm["precision"], "o", ms=8, color=MAIN, mec="white", mew=2)
    ax[1].annotate(f"threshold {threshold:.3f}", (tm["recall"], tm["precision"]),
                   xytext=(8, 8), textcoords="offset points", color=MUTED, fontsize=9)
    ax[1].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
              title=f"Precision-recall  (AUPRC {average_precision_score(y, p):.3f})")

    cal = calibration_table(y, p)
    hi = max(cal["mean_predicted"].max(), cal["observed_rate"].max()) * 1.1
    if not np.isfinite(hi) or hi <= 0:
        hi = 1.0
    ax[2].plot([0, hi], [0, hi], ls="--", lw=1, color=REF)
    ax[2].plot(cal["mean_predicted"], cal["observed_rate"], "-o", lw=2, ms=8,
               color=MAIN, mec="white", mew=2)
    a, b = calibration_intercept_slope(y, p)
    ax[2].set(xlabel="Predicted risk", ylabel="Observed failure rate", xlim=(0, hi), ylim=(0, hi),
              title=f"Calibration  (Brier {brier_score_loss(y, p):.3f}, slope {b:.2f}, int. {a:.2f})"
              if np.isfinite(b) else f"Calibration  (Brier {brier_score_loss(y, p):.3f}, constant prediction)")
    ax2 = ax[2].twinx()                                  # distribution of predictions
    ax2.hist(p, bins=30, range=(0, hi), color=REF, alpha=0.35)
    ax2.set_yticks([])
    ax2.set_ylim(0, ax2.get_ylim()[1] * 4)

    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
        a_.grid(alpha=0.2, lw=0.6)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_predictions(y, p, threshold, out_dir, name="model", n_boot=1000, seed=42, n_bins=10):
    """Write metrics.csv, calibration_table.csv and curves.png to out_dir; return metrics."""
    os.makedirs(out_dir, exist_ok=True)
    m = bootstrap_metrics(y, p, threshold, n_boot, seed)
    m.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    calibration_table(y, p, n_bins).to_csv(os.path.join(out_dir, "calibration_table.csv"), index=False)
    plot_curves(y, p, threshold, os.path.join(out_dir, "curves.png"), title=f"{name} - test set")
    for _, r in m.iterrows():
        ci = "" if np.isnan(r["ci_low"]) else f"  (95% CI {r['ci_low']:.3f}-{r['ci_high']:.3f})"
        print(f"  {r['metric']:<36}{r['value']:.3f}{ci}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate a CSV with columns y and p")
    ap.add_argument("csv")
    ap.add_argument("--threshold", type=float, required=True,
                    help="decision threshold, chosen on TRAINING data (not on this test set)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--name", default="model")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    evaluate_predictions(d["y"], d["p"], a.threshold, a.out or os.path.dirname(a.csv) or ".", a.name)
