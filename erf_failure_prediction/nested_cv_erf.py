"""
Repeated nested cross-validation for ExpertRuleFit, the same scheme as nested_cv_xgb.py.

Outer loop : 3 repeats x 5 folds over ALL patients (nested_folds.csv, from make_split.py)
             -> every patient is predicted 3 times, each time by a model that never saw them
Inner loop : within the outer training part only, 5-fold CV chooses the rule setting
             (config.RULE_GRID) and lambda (config.CV_METRIC + config.LAMBDA_CHOICE);
             the rules are regenerated inside every inner fold (no leakage)
Per outer fold: final model on the whole outer training part -> predictions for the held-out
             patients + the terms of that model

Outputs (folder given by --out, default results/nested_erf):
  fold_r{r}_k{k}.csv   per outer fold: person_id, repeat, outer_fold, y, p, threshold
  terms_r{r}_k{k}.csv      the non-zero terms (and all expert terms) of that fold's model
  choices_r{r}_k{k}.csv    chosen rule setting, lambda, inner CV scores
  oof_predictions.csv      person_id, y, p_r0, p_r1, p_r2, p_mean
  metrics.csv / calibration_table.csv / curves.png   on the averaged predictions (95% CI)
  metrics_per_repeat.csv   AUROC, AUPRC, Brier ... per repeat
  expert_terms_stability.csv  per expert term: in how many of the 15 models, mean coefficient
  variable_importance.csv  importance per clinical variable, summed over all terms that use it
  shap_r{r}_k{k}.csv       per outer fold: exact SHAP value (log-odds) per feature for the held-out patients
  shap_importance.csv      mean |SHAP| per clinical variable (summaries combined), as nested_cv_xgb.py
The run is RESUMABLE: outer folds that are already saved are skipped.

Run from the repository root (data and folds are taken from repo/data by default):
  python erf_failure_prediction/nested_cv_erf.py --out erf_failure_prediction/results/rulefit_baseline
  python erf_failure_prediction/nested_cv_erf.py --rules erf_failure_prediction/rules/expert_score_khamiees.yaml --out erf_failure_prediction/results/erf_khamiees
See README.md in this folder for all runs.
Quick test first: add --quick (one rule setting, 10 lambdas, 1 repeat).
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold

import config as C
from erf import ExpertRuleFit, load_expert_rules, threshold_for_recall
from erf.evaluate import evaluate_predictions, all_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=C.FEATURES_FILE)
ap.add_argument("--folds", default=C.FOLDS_FILE)
ap.add_argument("--rules", default=C.EXPERT_RULES_FILE)
ap.add_argument("--out", default=str(C.HERE / "results" / "nested_erf"))
ap.add_argument("--expert-only", action="store_true",
                help="reference model: only the expert terms (no data rules, no linear terms)")
ap.add_argument("--no-shap", action="store_true", help="skip the SHAP values (faster)")
ap.add_argument("--all-features", action="store_true",
                help="sensitivity analysis: ALL columns of the data (incl. 24-h slopes) instead of config.FEATURES")
ap.add_argument("--quick", action="store_true",
                help="test run: first rule setting only, 10 lambdas, first repeat only")
args = ap.parse_args()
if args.expert_only:
    C.RULE_GRID = [{"n_trees": 0, "mean_depth": 1}]
    C.INCLUDE_LINEAR = False
    print("expert-only model: no data rules and no linear terms")
if args.all_features:
    C.FEATURES, C.EXCLUDE_SUFFIXES = None, []
    print("sensitivity analysis: all columns of the data are candidate features")
if args.quick:
    C.RULE_GRID, C.N_LAMBDAS = C.RULE_GRID[:1], 10
    print("QUICK test run: do not report these results")
os.makedirs(args.out, exist_ok=True)
N_INNER = 5

# ---- data + outer folds (same as nested_cv_xgb.py) ---------------------------------------
df = pd.read_parquet(args.data) if args.data.endswith(".parquet") else pd.read_csv(args.data)
folds = pd.read_csv(args.folds)
outer_cols = sorted(c for c in folds.columns if c.startswith("outer_r"))
all_outer_cols = list(outer_cols)                      # never features, also not in --quick
if args.quick:
    outer_cols = outer_cols[:1]
df = df.merge(folds, on="person_id", how="left", validate="one_to_one")
assert df[outer_cols].notna().all().all(), "run make_split.py first (nested_folds.csv)"
df = df.sort_values("person_id").reset_index(drop=True)
y = df[C.LABEL].to_numpy(int)

# ---- feature selection: config.FEATURES minus EXCLUDE_SUFFIXES (as train_failure_erf.py) -
id_cols = C.ID_COLS + ["split", "fold"] + all_outer_cols
id_cols += [c for c in df.columns if any(c.endswith(s) for s in C.EXCLUDE_SUFFIXES) and c not in id_cols]
if C.FEATURES is not None:
    def selected(col):
        return any(col == f or col.startswith(f + "_") for f in C.FEATURES)
    candidates = [c for c in df.columns if c not in id_cols + [C.LABEL]]
    used = [c for c in candidates if selected(c)]
    id_cols += [c for c in candidates if c not in used]
    print(f"{len(used)} feature columns from {len(C.FEATURES)} variables in config.FEATURES")
else:
    # never use date/time columns or text columns with very many values (ids) as features
    for c in df.columns:
        if c in id_cols or c == C.LABEL:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]) or \
                (not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 50):
            id_cols.append(c)
            print(f"  not used as feature: {c} (date/time or text with > 50 values)")
    n_feat = len([c for c in df.columns if c not in id_cols + [C.LABEL]])
    print(f"{n_feat} feature columns (all columns of the data except ids, label and folds)")
print(f"{len(y)} extubations, {y.sum()} failures ({y.mean():.1%}) | "
      f"{len(outer_cols)} repeat(s) x 5 outer folds, {N_INNER} inner folds")

expert = load_expert_rules(args.rules, C.PENALTY_FACTOR)
print(f"{len(expert)} expert terms from {args.rules}")


def make_model(cfg, seed):
    return ExpertRuleFit(
        expert, C.PENALTY_FACTOR, id_cols, C.LABEL,
        n_trees=cfg["n_trees"], mean_depth=cfg["mean_depth"], max_depth=C.MAX_RULE_LENGTH,
        learning_rate=C.LEARNING_RATE, subsample=C.SUBSAMPLE,
        min_samples_leaf=C.MIN_SAMPLES_LEAF, min_support=C.MIN_SUPPORT,
        include_linear=C.INCLUDE_LINEAR, winsor_q=C.WINSOR_Q, random_state=seed,
        alpha=getattr(C, "ALPHA", 1.0))


def score(y_true, p):
    """Selection score per config.CV_METRIC, higher = better."""
    if C.CV_METRIC == "logloss":
        return -log_loss(y_true, p, labels=[0, 1])
    if C.CV_METRIC == "auroc":
        return roc_auc_score(y_true, p) if np.ptp(p) > 0 else 0.5
    return average_precision_score(y_true, p)


# ---- inner loop: choose rule setting + lambda on one outer training part ------------------
def tune_and_fit(train, y_tr, seed):
    inner = np.zeros(len(y_tr), int)
    for k, (_, va) in enumerate(StratifiedKFold(N_INNER, shuffle=True, random_state=seed).split(train, y_tr)):
        inner[va] = k
    best = None
    for ci, cfg in enumerate(C.RULE_GRID):
        full = make_model(cfg, seed).fit_terms(train, y_tr)
        lambdas = full.lambda_max() * np.logspace(0, np.log10(C.LAMBDA_MIN_RATIO), C.N_LAMBDAS)
        oof = np.zeros((len(y_tr), len(lambdas)))
        sc = np.zeros((N_INNER, len(lambdas)))
        for k in range(N_INNER):
            tr, va = inner != k, inner == k
            m = make_model(cfg, seed).fit_terms(train[tr], y_tr[tr]).fit_path(lambdas)
            oof[va] = m.predict_proba(train[va], all_lambdas=True)
            sc[k] = [score(y_tr[va], oof[va, j]) for j in range(len(lambdas))]
        mean, se = sc.mean(0), sc.std(0, ddof=1) / np.sqrt(N_INNER)
        j_best = int(np.argmax(mean))
        j = j_best if C.LAMBDA_CHOICE == "best" else int(np.argmax(mean >= mean[j_best] - se[j_best]))
        if best is None or mean[j] > best["score"]:
            best = {"score": mean[j], "config": ci, **cfg, "lambda_index": j, "lambda": lambdas[j],
                    "model": full, "lambdas": lambdas, "oof": oof[:, j],
                    "inner_logloss": log_loss(y_tr, oof[:, j], labels=[0, 1]),
                    "inner_auroc": roc_auc_score(y_tr, oof[:, j]) if np.ptp(oof[:, j]) > 0 else 0.5,
                    "inner_auprc": average_precision_score(y_tr, oof[:, j])}
    model = best["model"].fit_path(best["lambdas"][:best["lambda_index"] + 1]).select(best["lambda_index"])
    threshold = threshold_for_recall(y_tr, best["oof"], C.TARGET_RECALL)
    return model, threshold, best


# ---- outer loop -----------------------------------------------------------------------------
for col in outer_cols:
    r = int(col.replace("outer_r", ""))
    for k in range(int(df[col].max()) + 1):
        path = f"{args.out}/fold_r{r}_k{k}.csv"
        if os.path.exists(path):
            print(f"repeat {r} fold {k}: already done, skipped")
            continue
        te, tr = (df[col] == k).to_numpy(), (df[col] != k).to_numpy()
        seed = 100 * r + k                       # same seeds as nested_cv_xgb.py
        train, test = df[tr].reset_index(drop=True), df[te].reset_index(drop=True)
        model, threshold, best = tune_and_fit(train, y[tr], seed)
        p = model.predict_proba(test)

        pd.DataFrame({"person_id": test["person_id"], "repeat": r, "outer_fold": k,
                      "y": y[te], "p": p, "threshold": threshold}).to_csv(path, index=False)
        if not args.no_shap:                    # exact SHAP, background = outer training part
            sh, base = model.shap_values(test, train, max_background=500, seed=seed)
            sh.insert(0, "shap_base", base)
            sh.insert(0, "outer_fold", k)
            sh.insert(0, "repeat", r)
            sh.insert(0, "person_id", test["person_id"].to_numpy())
            sh.to_csv(f"{args.out}/shap_r{r}_k{k}.csv", index=False)
        terms = model.rules_table()
        tv = dict(zip(model.term_names_, model.term_variables()))
        terms["variables"] = [";".join(tv[t]) for t in terms["term"]]
        terms.insert(0, "outer_fold", k)
        terms.insert(0, "repeat", r)
        terms.to_csv(f"{args.out}/terms_r{r}_k{k}.csv", index=False)
        nz_all = int((model.coefs_[model.k_] != 0).sum())
        nz_exp = int((model.coefs_[model.k_][:len(expert)] != 0).sum())   # expert terms come first
        pd.DataFrame([{"repeat": r, "outer_fold": k, **{c: best[c] for c in
                       ["config", "n_trees", "mean_depth", "lambda_index", "lambda",
                        "inner_logloss", "inner_auroc", "inner_auprc"]},
                       "n_nonzero": nz_all, "n_expert_nonzero": nz_exp, "n_expert_total": len(expert),
                       "threshold": threshold}]
                     ).to_csv(f"{args.out}/choices_r{r}_k{k}.csv", index=False)
        print(f"repeat {r} fold {k}: setting {best['config']}, lambda #{best['lambda_index']}, "
              f"{nz_all} terms ({nz_exp}/{len(expert)} expert) | inner CV logloss {best['inner_logloss']:.4f} "
              f"| outer AUROC {roc_auc_score(y[te], p) if np.ptp(p) > 0 else 0.5:.3f} (n={te.sum()})")

# ---- collect ----------------------------------------------------------------------------------
preds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{args.out}/fold_r*_k*.csv"))])
terms = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{args.out}/terms_r*_k*.csv"))])
choices = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{args.out}/choices_r*_k*.csv"))])
choices.to_csv(f"{args.out}/choices.csv", index=False)
terms.to_csv(f"{args.out}/terms_all_folds.csv", index=False)
n_models = len(choices)

oof = preds.pivot(index="person_id", columns="repeat", values="p").add_prefix("p_r")
oof["p_mean"] = oof.mean(axis=1)
oof = oof.join(preds.groupby("person_id")["y"].first()).reset_index()
oof.to_csv(f"{args.out}/oof_predictions.csv", index=False)

# per repeat: every patient once, with the threshold of the fold that predicted them
rows = []
for r, g in preds.groupby("repeat"):
    m = all_metrics(g["y"].to_numpy(), g["p"].to_numpy(), threshold=0.5)
    pred = g["p"] >= g["threshold"]
    tp, fp = (pred & (g["y"] == 1)).sum(), (pred & (g["y"] == 0)).sum()
    fn = (~pred & (g["y"] == 1)).sum()
    m.update({"precision": tp / (tp + fp) if tp + fp else np.nan,
              "recall": tp / (tp + fn) if tp + fn else np.nan, "flagged_pct": pred.mean() * 100})
    rows.append({"repeat": r, **{k_: m[k_] for k_ in
                 ["AUROC", "AUPRC", "Brier", "Brier_scaled", "cal_intercept", "cal_slope",
                  "precision", "recall", "flagged_pct"]}})
per_rep = pd.DataFrame(rows)
per_rep.to_csv(f"{args.out}/metrics_per_repeat.csv", index=False)
print(f"\nOut-of-fold performance on all {len(oof)} patients ({int(oof['y'].sum())} failures), "
      f"{n_models} outer models")
print("per repeat:")
print(per_rep.round(3).to_string(index=False))
print("mean (sd) over repeats: " + " | ".join(
    f"{c} {per_rep[c].mean():.3f} ({per_rep[c].std(ddof=0):.3f})" for c in ["AUROC", "AUPRC", "Brier", "cal_slope"]))

# averaged predictions: bootstrap CI, calibration, figure (threshold = mean of the fold thresholds)
print("\naveraged predictions (p_mean):")
evaluate_predictions(oof["y"].to_numpy(), oof["p_mean"].to_numpy(), float(choices["threshold"].mean()),
                     args.out, name="ExpertRuleFit (nested CV, averaged OOF)",
                     n_boot=C.N_BOOTSTRAP, seed=C.SEED, n_bins=C.N_CAL_BINS)

# ---- stability of the expert terms across the outer models -----------------------------------
exp = terms[terms["origin"].str.startswith("expert")]
if len(expert):
    n_exp_used = exp[exp["coef"] != 0].groupby(["repeat", "outer_fold"]).size() \
        .reindex(choices.set_index(["repeat", "outer_fold"]).index, fill_value=0)
    print(f"\nexpert terms used per model (of {len(expert)}): mean {n_exp_used.mean():.1f}, "
          f"min {n_exp_used.min()}, max {n_exp_used.max()} | models with at least one expert term: "
          f"{int((n_exp_used > 0).sum())}/{n_models} | all terms per model: mean "
          f"{choices['n_nonzero'].mean():.1f}")

    # expert knowledge accordance, per outer model:
    #   share_all   = expert terms / all non-zero terms in the model
    #   share_top10 = expert terms among the 10 most important non-zero terms (|coef| x sd)
    acc = []
    for (r_, k_), g in terms[terms["coef"] != 0].groupby(["repeat", "outer_fold"]):
        is_exp = g["origin"].str.startswith("expert")
        top = g.sort_values("importance", ascending=False).head(10)
        acc.append({"repeat": r_, "outer_fold": k_, "n_terms": len(g), "n_expert": int(is_exp.sum()),
                    "share_all": is_exp.mean(),
                    "n_top10": len(top), "n_expert_top10": int(top["origin"].str.startswith("expert").sum()),
                    "share_top10": top["origin"].str.startswith("expert").mean()})
    acc = pd.DataFrame(acc)
    empty = n_models - len(acc)                           # models without any non-zero term
    acc.to_csv(f"{args.out}/expert_accordance.csv", index=False)
    if len(acc):
        print(f"expert knowledge accordance (mean over {len(acc)} non-empty models"
              f"{f'; {empty} empty models left out' if empty else ''}): "
              f"share of expert terms in the model {acc['share_all'].mean():.1%} "
              f"(range {acc['share_all'].min():.0%}-{acc['share_all'].max():.0%}) | "
              f"share among the 10 most important terms {acc['share_top10'].mean():.1%} "
              f"(range {acc['share_top10'].min():.0%}-{acc['share_top10'].max():.0%})")
if len(exp):
    stab = (exp.groupby(["term", "definition"])
               .agg(selected_in=("coef", lambda c: int((c != 0).sum())),
                    mean_coef=("coef", "mean"), min_coef=("coef", "min"), max_coef=("coef", "max"),
                    mean_or_per_unit=("odds_ratio_per_unit", "mean"))
               .reset_index().sort_values("selected_in", ascending=False))
    stab["selected_in"] = stab["selected_in"].astype(str) + f"/{n_models}"
    stab.to_csv(f"{args.out}/expert_terms_stability.csv", index=False)
    print(f"\nexpert terms: in how many of the {n_models} outer models (coefficient != 0)")
    print(stab.round(3).to_string(index=False))

# ---- importance per clinical variable (all terms that use it; split over the variables of a rule)
nz = terms[terms["coef"] != 0].copy()
nz["vars"] = nz["variables"].fillna("").str.split(";")


def base(v):
    v = v.split("=")[0]                                           # one-hot: "cough_reflex_last=Geen"
    return re.sub(r"_(last|mean_6h|min_24h|max_24h|slope_24h)$", "", v)


rows = []
for _, t in nz.iterrows():
    vs = sorted({base(v) for v in t["vars"] if v})
    for v in vs:
        rows.append({"repeat": t["repeat"], "outer_fold": t["outer_fold"], "variable": v,
                     "importance": t["importance"] / len(vs)})
if rows:
    vi = pd.DataFrame(rows)
    per_model = vi.groupby(["repeat", "outer_fold", "variable"])["importance"].sum().reset_index()
    imp = (per_model.groupby("variable")
           .agg(mean_importance=("importance", lambda s: s.sum() / n_models),
                in_models=("importance", "size"))
           .sort_values("mean_importance", ascending=False).reset_index())
    imp["in_models"] = imp["in_models"].astype(str) + f"/{n_models}"
    imp.to_csv(f"{args.out}/variable_importance.csv", index=False)
    print("\nTop 15 clinical variables by mean importance (|coef| x sd, summed over the terms that use them):")
    print(imp.head(15).round(4).to_string(index=False))

# ---- SHAP (same summary as nested_cv_xgb.py) -------------------------------------------------
shap_files = sorted(glob.glob(f"{args.out}/shap_r*_k*.csv"))
if shap_files and len(shap_files) < n_models:
    print(f"\nSHAP: only {len(shap_files)} of {n_models} folds have SHAP values "
          f"(folds run with an older script version); delete the folder and rerun for a full SHAP analysis")
elif shap_files:
    from scipy.stats import spearmanr
    shap_all = pd.concat([pd.read_csv(f) for f in shap_files]).fillna(0.0)
    feat_cols = [c for c in shap_all.columns if c not in ("person_id", "repeat", "outer_fold", "shap_base")]
    # FIRST sum the summaries of one clinical variable per patient (pco2_last + pco2_mean_6h + ...
    # -> pco2; SHAP values are additive), THEN measure stability and importance on those variables
    var = {c: (c if c.startswith("expert:") else base(c)) for c in feat_cols}
    per_patient_group = shap_all[feat_cols].T.groupby(var).sum().T
    imp = per_patient_group.abs().groupby(shap_all["repeat"].to_numpy()).mean()   # repeat x variable
    reps = list(imp.index)
    if len(reps) > 1:
        rhos = [spearmanr(imp.loc[a], imp.loc[b])[0] for i, a in enumerate(reps) for b in reps[i + 1:]]
        top10 = [set(imp.loc[a].nlargest(10).index) for a in reps]
        print(f"\nSHAP stability across repeats (per clinical variable, summaries combined): "
              f"Spearman rank correlation {', '.join(f'{v:.2f}' for v in rhos)}; "
              f"variables in the top 10 of every repeat: {len(set.intersection(*top10))}/10")
    grouped = per_patient_group.abs().mean().sort_values(ascending=False)
    grouped.rename("mean_abs_shap").to_csv(f"{args.out}/shap_importance.csv")
    print("Top 15 clinical variables by mean |SHAP| (log-odds) across patients, all summaries of a variable combined:")
    print(grouped.head(15).round(3).to_string())
