"""
Final ExpertRuleFit model on ALL patients, with the same tuning as nested_cv_erf.py.

The nested cross-validation (nested_cv_erf.py) estimates how well this procedure performs; this
script applies the same procedure once to all patients to get ONE model with ONE set of rules:
  - 5-fold inner CV on all patients chooses the rule setting (config.RULE_GRID) and lambda
    (config.CV_METRIC + config.LAMBDA_CHOICE, e.g. log loss + one-standard-error rule)
  - the final model is fitted on all patients with that setting and lambda
Do not report performance of this model on the same patients: use the nested CV results.

Outputs (folder given by --out):
  final_terms.csv     every non-zero term (and all expert terms): definition, coefficient, odds ratio,
                      support, importance (|coef| x sd)
  final_terms.tex     the same as a LaTeX table (\\usepackage{array} \\usepackage{float})
  final_choice.csv    chosen rule setting, lambda and inner CV scores
  final_model.joblib  the fitted model (use model.predict_proba(df) on new data)

Run (same --rules / --expert-only / --all-features as the nested run it belongs to):
  python erf_failure_prediction/final_erf.py --rules erf_failure_prediction/rules/expert_score_khamiees.yaml --out erf_failure_prediction/results/final_erf_khamiees
  python erf_failure_prediction/final_erf.py --rules erf_failure_prediction/rules/expert_rules.yaml --out erf_failure_prediction/results/final_rulefit
"""
import argparse
import math
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import config as C
from erf import ExpertRuleFit, load_expert_rules

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=C.FEATURES_FILE)
ap.add_argument("--rules", default=C.EXPERT_RULES_FILE)
ap.add_argument("--out", default=str(C.HERE / "results" / "final_erf"))
ap.add_argument("--expert-only", action="store_true", help="only the expert terms")
ap.add_argument("--all-features", action="store_true", help="all columns instead of config.FEATURES")
ap.add_argument("--title", default=None, help="caption of the LaTeX table")
args = ap.parse_args()
if args.expert_only:
    C.RULE_GRID = [{"n_trees": 0, "mean_depth": 1}]
    C.INCLUDE_LINEAR = False
    print("expert-only model: no data rules and no linear terms")
if args.all_features:
    C.FEATURES, C.EXCLUDE_SUFFIXES = None, []
os.makedirs(args.out, exist_ok=True)
N_INNER = 5
SEED = C.SEED

# ---- data and features (same selection as nested_cv_erf.py) -------------------------------------
df = pd.read_parquet(args.data) if args.data.endswith(".parquet") else pd.read_csv(args.data)
df = df.sort_values("person_id").reset_index(drop=True)
y = df[C.LABEL].to_numpy(int)
id_cols = C.ID_COLS + ["split", "fold"] + [c for c in df.columns if c.startswith("outer_r")]
id_cols += [c for c in df.columns if any(c.endswith(s) for s in C.EXCLUDE_SUFFIXES) and c not in id_cols]
if C.FEATURES is not None:
    def selected(col):
        return any(col == f or col.startswith(f + "_") for f in C.FEATURES)
    candidates = [c for c in df.columns if c not in id_cols + [C.LABEL]]
    used = [c for c in candidates if selected(c)]
    id_cols += [c for c in candidates if c not in used]
    print(f"{len(used)} feature columns from {len(C.FEATURES)} variables in config.FEATURES")
else:
    for c in df.columns:
        if c in id_cols or c == C.LABEL:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]) or \
                (not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 50):
            id_cols.append(c)
    print(f"{len([c for c in df.columns if c not in id_cols + [C.LABEL]])} feature columns (all columns)")
print(f"{len(y)} extubations, {y.sum()} failures ({y.mean():.1%})")

expert = load_expert_rules(args.rules, C.PENALTY_FACTOR)
print(f"{len(expert)} expert terms from {args.rules}")


def make_model(cfg):
    return ExpertRuleFit(
        expert, C.PENALTY_FACTOR, id_cols, C.LABEL,
        n_trees=cfg["n_trees"], mean_depth=cfg["mean_depth"], max_depth=C.MAX_RULE_LENGTH,
        learning_rate=C.LEARNING_RATE, subsample=C.SUBSAMPLE,
        min_samples_leaf=C.MIN_SAMPLES_LEAF, min_support=C.MIN_SUPPORT,
        include_linear=C.INCLUDE_LINEAR, winsor_q=C.WINSOR_Q, random_state=SEED,
        alpha=getattr(C, "ALPHA", 1.0))


def score(y_true, p):
    if C.CV_METRIC == "logloss":
        return -log_loss(y_true, p, labels=[0, 1])
    if C.CV_METRIC == "auroc":
        return roc_auc_score(y_true, p) if np.ptp(p) > 0 else 0.5
    return average_precision_score(y_true, p)


# ---- tuning: 5-fold CV on all patients, exactly as the inner loop of the nested CV --------------
inner = np.zeros(len(y), int)
for k, (_, va) in enumerate(StratifiedKFold(N_INNER, shuffle=True, random_state=SEED).split(df, y)):
    inner[va] = k
best = None
for ci, cfg in enumerate(C.RULE_GRID):
    full = make_model(cfg).fit_terms(df, y)
    lambdas = full.lambda_max() * np.logspace(0, np.log10(C.LAMBDA_MIN_RATIO), C.N_LAMBDAS)
    oof = np.zeros((len(y), len(lambdas)))
    sc = np.zeros((N_INNER, len(lambdas)))
    for k in range(N_INNER):
        tr, va = inner != k, inner == k
        m = make_model(cfg).fit_terms(df[tr], y[tr]).fit_path(lambdas)
        oof[va] = m.predict_proba(df[va], all_lambdas=True)
        sc[k] = [score(y[va], oof[va, j]) for j in range(len(lambdas))]
    mean, se = sc.mean(0), sc.std(0, ddof=1) / np.sqrt(N_INNER)
    j_best = int(np.argmax(mean))
    j = j_best if C.LAMBDA_CHOICE == "best" else int(np.argmax(mean >= mean[j_best] - se[j_best]))
    print(f"setting {ci} {cfg}: {len(full.rules_)} candidate data rules | lambda #{j} | "
          f"CV log loss {log_loss(y, oof[:, j], labels=[0, 1]):.4f}")
    if best is None or mean[j] > best["score"]:
        best = {"score": mean[j], "config": ci, **cfg, "lambda_index": j, "lambda": lambdas[j],
                "model": full, "lambdas": lambdas,
                "cv_logloss": log_loss(y, oof[:, j], labels=[0, 1]),
                "cv_auroc": roc_auc_score(y, oof[:, j]) if np.ptp(oof[:, j]) > 0 else 0.5,
                "cv_auprc": average_precision_score(y, oof[:, j])}

model = best["model"].fit_path(best["lambdas"][:best["lambda_index"] + 1]).select(best["lambda_index"])
joblib.dump(model, f"{args.out}/final_model.joblib")
n_nz = int((model.coefs_[model.k_] != 0).sum())
pd.DataFrame([{c: best[c] for c in ["config", "n_trees", "mean_depth", "lambda_index", "lambda",
                                    "cv_logloss", "cv_auroc", "cv_auprc"]}
              | {"n_terms": n_nz, "intercept": float(model.intercepts_[model.k_])}]
             ).to_csv(f"{args.out}/final_choice.csv", index=False)
print(f"\nchosen: setting {best['config']} ({best['n_trees']} trees, depth {best['mean_depth']}), "
      f"lambda #{best['lambda_index']} -> {n_nz} terms")

# ---- the terms of the final model -----------------------------------------------------------------
terms = model.rules_table()
lin_scale = {f"lin_{model.columns_[j]}": st for j, st in model.linear_}


def odds_ratio(t):
    if t["origin"] == "linear":                      # per SD: the term is scaled to SD 0.4
        return math.exp(0.4 * t["coef"]), "per SD"
    if t["origin"].startswith("expert") and "(linear)" in t["definition"]:
        return t["odds_ratio_per_unit"], "per point"
    return math.exp(t["coef"]), ""


terms["OR"], terms["OR_unit"] = zip(*[odds_ratio(t) for _, t in terms.iterrows()]) if len(terms) else ([], [])
terms.to_csv(f"{args.out}/final_terms.csv", index=False)
show = terms[["term", "origin", "definition", "coef", "OR", "OR_unit", "support", "importance"]]
pd.set_option("display.width", 220, "display.max_colwidth", 90)
print(f"\nterms of the final model (intercept {model.intercepts_[model.k_]:.3f}), most important first:")
print(show.round(3).to_string(index=False))

# ---- LaTeX table ------------------------------------------------------------------------------
VAR = {
    "age": "Age", "is_male": "Male sex", "weight_kg": "Weight", "height_cm": "Height", "bmi": "BMI",
    "dx_copd_asthma": "COPD/asthma", "dx_heart_failure": "Heart failure", "dx_pneumonia": "Pneumonia",
    "dx_neuromuscular": "Neuromuscular disease", "admission_reason": "APACHE IV diagnosis",
    "admission_specialty": "Specialty", "adm_surgical": "Surgical admission",
    "apache_ii_score": "APACHE II", "gcs_eye": "GCS eye", "gcs_motor": "GCS motor",
    "gcs_verbal": "GCS verbal", "rass": "RASS", "delirium_pos_24h": "Delirium screen (24 h)",
    "muscle_strength": "MRC muscle strength", "hours_on_vent": "Duration of ventilation (h)",
    "vent_controlled": "Controlled mode", "fio2_set": "FiO$_2$", "peep_set": "PEEP",
    "ps_set": "Pressure support", "vt_exp": "Tidal volume", "vt_per_pbw": "Tidal volume/PBW",
    "rr_total": "Respiratory rate", "po2": "PaO$_2$", "pco2": "PaCO$_2$", "pf_ratio": "PaO$_2$/FiO$_2$",
    "sf_ratio": "SpO$_2$/FiO$_2$", "rsbi": "RSBI", "heart_rate": "Heart rate", "map": "MAP",
    "temperature": "Temperature", "norepi_6h": "Norepinephrine (6 h)", "hemoglobin": "Hemoglobin",
    "albumin": "Albumin", "anion_gap": "Anion gap", "anion_gap_corr": "Corrected anion gap",
    "cough_reflex": "Cough strength", "secretion_amount": "Sputum amount",
    "suction_24h": "Suctionings (24 h)", "saline_instill_24h": "Saline instillations (24 h)",
    "productive_cough_24h": "Productive cough (24 h)", "urine_output_24h": "Urine output (24 h)",
    "propofol_6h": "Propofol (6 h)", "midazolam_6h": "Midazolam (6 h)", "opioid_6h": "Opioid (6 h)",
    "hours_since_sedation": "Hours since sedation", "sedation_days": "Sedation days",
}
SUFFIX = {"_last": "", "_mean_6h": " (mean 6 h)", "_min_24h": " (min 24 h)",
          "_max_24h": " (max 24 h)", "_slope_24h": " (slope 24 h)"}
LEVEL_BY_VAR = {"cough_reflex": {"Geen": "absent"}, "secretion_amount": {"Geen": "none"}}
LEVEL = {"Geen": "none", "Matig": "weak", "Redelijk": "fair", "Goed": "good", "Gering": "little",
         "Normaal": "normal", "Ruim": "moderate", "Veel": "copious", "Productief": "productive",
         "Prikkelhoest": "irritative", "Niet prod.": "non-productive"}
EXPERT = {
    "khamiees_score": "Khamiees score (0--3)",
    "age_over_65": "Age $>$ 65", "chronic_cardiac_or_respiratory": "Chronic cardiac or respiratory disease",
    "age65_and_cardiorespiratory": "Age $>$ 65 and chronic disease",
    "ventilated_over_7_days": "Ventilation $>$ 7 days", "pneumonia_reason_for_ventilation": "Pneumonia",
    "rsbi_over_57": "RSBI $>$ 57", "hemoglobin_10gdl_or_lower": "Hemoglobin $\\leq$ 6.2 mmol/L",
    "not_following_commands": "GCS motor $<$ 6", "weak_cough": "Weak or absent cough",
    "moderate_to_abundant_secretions": "Moderate or copious secretions",
    "weak_cough_and_secretions": "Weak cough and secretions",
}
NEQ, LEQ, GT = "$\\neq$", "$\\leq$", "$>$"
COND = re.compile(r"^\(?(?P<var>.+?) (?P<op><=|>|is not|is) (?P<thr>[-\d.e+]+)(?P<miss> or missing)?\)?$")


def tex(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def var_name(col):
    col, level = (col.split("=", 1) + [None])[:2]
    suf = ""
    for s, txt in SUFFIX.items():
        if col.endswith(s):
            col, suf = col[: -len(s)], txt
            break
    if level:
        level = LEVEL_BY_VAR.get(col, {}).get(level) or LEVEL.get(level) or tex(level)
    return VAR.get(col, tex(col)) + suf, level


def readable(t):
    if t["origin"].startswith("expert"):
        return EXPERT.get(t["term"], tex(t["term"]))
    if t["origin"] == "linear":
        name, level = var_name(t["term"][len("lin_"):])
        return f"{name}{' = ' + level if level else ''} (linear)"
    parts = []
    for part in t["definition"].split(" and "):
        m = COND.match(part.strip())
        if not m:
            return tex(t["definition"])
        name, level = var_name(m["var"])
        if m["op"] in ("is", "is not"):
            if level:
                s = f"{name} {'=' if m['op'] == 'is' else NEQ} {level}"
            elif m["var"] == "is_male":
                s = "Male sex" if m["op"] == "is" else "Female sex"
            else:
                s = name if m["op"] == "is" else "no " + name[0].lower() + name[1:]
        else:
            thr = float(m["thr"])
            s = f"{name} {LEQ if m['op'] == '<=' else GT} {thr:.3g}"
        if m["miss"]:
            s = f"({s} or missing)"
        parts.append(s)
    return " and ".join(parts)


def kind(t):
    if t["origin"].startswith("expert"):
        return "Expert, " + ("confirmatory" if "confirmatory" in t["origin"] else "optional")
    return {"linear": "Linear", "data rule": "Data rule"}.get(t["origin"], t["origin"])


rows = []
for _, t in terms.iterrows():
    sel = t["coef"] != 0
    or_txt = (f"{t['OR']:.2f}" + (f" {t['OR_unit']}" if t["OR_unit"] else "")) if sel else "--"
    sup = "" if pd.isna(t["support"]) else f"{t['support'] * 100:.0f}\\%"
    rows.append(f"{readable(t)} & {kind(t)} & {or_txt} & {sup} & {t['importance']:.3f} \\\\")
caption = args.title or "Terms of the final ExpertRuleFit model, fitted on all patients"
latex = rf"""\begin{{table}}[H]
\caption{{{caption} ({n_nz} terms; sorted by importance, $|\beta| \times$ SD of the term). OR: odds
ratio (rules: rule true vs false; linear terms: per standard deviation; score: per point). Support:
percentage of patients for whom a rule applies. Expert terms with OR -- were not selected.}}
\label{{tab:final_terms}}
\centering\scriptsize
\begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{6.8cm}}llll}}
\hline
Term & Type & OR & Support & Importance \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
"""
with open(f"{args.out}/final_terms.tex", "w", encoding="utf-8") as f:
    f.write(latex)
print(f"\nsaved {args.out}/final_terms.csv, final_terms.tex, final_choice.csv, final_model.joblib")
