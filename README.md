# Readiness versus Risk: Explainable Prediction of Extubation Decisions and Failure in the ICU

Code for the Group 5 project of *Machine Learning and Reasoning for Health* (VU Amsterdam, 2026).
Kieran Carroll, Jonathan Sierks, Melissa Steenbakker.

**Abstract.** Extubation decisions of ventilated intensive care patients is difficult, as both premature and delayed extubation can cause harm. Using AmsterdamUMCdb, we developed and internally evaluated explainable ML models predicting whether clinicians will extubate within 2--8 hours (M1, XGBoost) and whether a planned extubation fails, defined as reintubation within 48 hours (3,007 patients, 363 failures), using XGBoost (M2) and (Expert)RuleFit with literature-based rules (M3). 
SHAP values were used as an interpretability method to compare key predictors in both tasks. Clinicians' decisions were predicted accurately (AUROC 0.91--0.94), thought mainly from clinician-set variables such as ventilator settings. Failure prediction performed poorly (XGBoost AUROC 0.612, ExpertRuleFit 0.589), and expert rules added no discrimination. PEEP was important for both tasks, with effects changing near guideline
thresholds. Once clinicians judge patients ready, routinely recorded data appear to carry little additional signal on failure; richer predictors and external evaluation are needed.

We develop and internally evaluate three explainable models on AmsterdamUMCdb v1.5.0 (OMOP CDM 5.4):

| Model | Task | Method | Folder |
|---|---|---|---|
| **M1** | Will clinicians extubate within 2, 4, 6 or 8 h? (hourly predictions from 24 h after intubation) | XGBoost + TreeSHAP | `xgb_timing_prediction/` |
| **M2** | Will a planned extubation fail (reintubation within 48 h)? | XGBoost + TreeSHAP | `xgb_failure_prediction/` |
| **M3** | Same task as M2 | RuleFit / ExpertRuleFit (literature-based rules) | `erf_failure_prediction/` |

> **Data use agreement.** AmsterdamUMCdb data and anything derived from it at patient level
> (parquet files, predictions, SHAP values, splits) must never be committed. The `.gitignore`
> excludes `data/`, `*.parquet`, `*.csv`, `*.json` and all result folders. Only aggregate
> tables and figures may be shared.

---

## Repository structure

```
sql/                                  BigQuery scripts (cohorts, features)
  01_build_cohorts.sql                shared base cohort + failure cohort
  02_flowchart_counts.sql             cohort flowchart numbers
  03_failure_features.sql             M2/M3 features (long format)
  06_failure_features_extra.sql       M2/M3 extra risk factors
  10_clinician_cohort.sql             M1 prediction times + labels
  11_clinician_hourly.sql             M1 hourly summaries of all measurements
  12_clinician_window.sql             M1 24 h look-back windows
  13_clinician_features.sql           M1 final wide feature table
  00, 04, 05, 08, 09                  exploration and label checks (optional)
data_preparation/
  failure_prediction/                 download + split for M2/M3, shared feature_list.py
  clinician_prediction/               download + split for M1, feature_list.py with feature groups
xgb_timing_prediction/                M1: training, test-set evaluation, interpretation
xgb_failure_prediction/               M2: nested CV, final model, interpretation, inference
erf_failure_prediction/               M3: config, ERF implementation, expert rules (rules/*.yaml)
evaluation/                           paired-bootstrap model comparisons
data/                                 created locally by data preparation (git-ignored)
```

---

## 1. Setup

**Access.** AmsterdamUMCdb requires a credentialed application (see the
[AmsterdamUMCdb repository](https://github.com/AmsterdamUMC/AmsterdamUMCdb)). Once granted, the
database is available in Google BigQuery as `amsterdamumcdb.version1_5_0`.

**Google Cloud.** Create a GCP project with a BigQuery dataset called `extubation`. The SQL scripts
and `prepare_*_data.py` contain our project ID (`project-71f189c0-e73d-403e-989`).

**Python environment** (Python 3.11+):

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install statsmodels             # needed by the interpretation scripts
gcloud auth application-default login   # once, so the BigQuery client finds your credentials
```

---

## 2. Build the cohorts (BigQuery)

Open the BigQuery console, paste each script and run it as a whole:

1. `sql/01_build_cohorts.sql`: ventilation episodes, base cohort (5,074 patients), failure cohort
2. `sql/02_flowchart_counts.sql` (optional): numbers for the cohort flowchart

---

## 3. M1: clinician timing model

### 3.1 Features

Run in BigQuery, in order: `10_clinician_cohort.sql` → `11_clinician_hourly.sql` →
`12_clinician_window.sql` → `13_clinician_features.sql`. Then:

```bash
python data_preparation/clinician_prediction/prepare_clinician_data.py   # -> data/clinician_features.parquet (764,796 rows)
python data_preparation/clinician_prediction/make_clinician_split.py     # -> data/clinician_split.csv (80/20 patient split, 5 CV folds)
```

### 3.2 Training

Hyperparameters are tuned once on the 4 h label (Optuna TPE, 50 trials, 5-fold patient-level CV,
objective AUPRC), then one final model per horizon is trained on the full training set.

```bash
# set FEATURE_SET = "all" in the script, run; then set FEATURE_SET = "list" and run again
python xgb_timing_prediction/cv_xgb_timing.py
python xgb_timing_prediction/cv_xgb_timing_physiology_features.py   # physiology set (process-bias analysis)
```

Expect long runtimes on CPU (610,893 training rows × 50 trials), script uses GPU by default if available. Output per feature set in
`xgb_timing_prediction/results_<feature_set>/`: `best_params_clinician.json` and
`xgb_clinician_label_{2,4,6,8}h.json`.

### 3.3 Test-set evaluation (held-out 20%)

```bash
python xgb_timing_prediction/test_clinician_model.py --feature_set all
python xgb_timing_prediction/test_clinician_model.py --feature_set list
python xgb_timing_prediction/test_clinician_model.py --feature_set physiology
```

Output: `test_metrics_clinician.json` (AUROC, AUPRC, Brier, recall/precision @80%-recall threshold, 95% CIs from 1,000 patient-level bootstraps), `test_predictions.parquet`, `shap_label_*h.parquet`.

### 3.4 Feature-set comparison (paired patient-level bootstrap)

```bash
python evaluation/compare_clinician_models.py \
    xgb_timing_prediction/results_all/test_predictions.parquet \
    xgb_timing_prediction/results_list/test_predictions.parquet \
    --names all list --out xgb_timing_prediction/compare_all_vs_list.csv

python evaluation/compare_clinician_models.py \
    xgb_timing_prediction/results_all/test_predictions.parquet \
    xgb_timing_prediction/results_physiology/test_predictions.parquet \
    --names all physiology --out xgb_timing_prediction/compare_all_vs_physiology.csv
```

### 3.5 Interpretation

```bash
python xgb_timing_prediction/interpret_clinician_model.py --feature_set all   # and list, physiology
```

Nothing is retrained. Figures go to `results_<feature_set>/figures/`:
performance (ROC, PR, calibration), SHAP importance per variable, beeswarm, SHAP dependence with
ALE curves and guideline thresholds, and SHAP share per feature group. The aggregate numbers behind
them are saved as `performance.csv`, `shap_importance.csv`, `shap_group_shares.csv` and `ale.csv`.

---

## 4. M2: XGBoost failure model

### 4.1 Features

Run in BigQuery: `03_failure_features.sql` → `06_failure_features_extra.sql`. Then:

```bash
python data_preparation/failure_prediction/prepare_failure_data.py   # -> data/failure_features.parquet (3,007 extubations)
python data_preparation/failure_prediction/make_split.py             # -> data/nested_folds.csv (3 repeats x 5 folds)
```

M2 and M3 use the same `nested_folds.csv`, so both are evaluated on identical folds.

### 4.2 Repeated nested cross-validation

```bash
python xgb_failure_prediction/nested_cv_xgb.py --features list   # main model (94 pre-specified inputs)
python xgb_failure_prediction/nested_cv_xgb.py --features all    # sensitivity analysis (266 inputs)
```

Output in `xgb_failure_prediction/nested_cv_<features>/`: out-of-fold predictions
(`oof_predictions.csv`), chosen hyperparameters per fold and SHAP values. The run is resumable:
finished outer folds are skipped. For a quick test, set `N_TRIALS = 5` first.

### 4.3 Interpretation and final model

```bash
python xgb_failure_prediction/interpret_failure_model.py --features list   # figures -> figures_list/
python xgb_failure_prediction/train_final_model.py --features list         # -> final_model_list/model.json, params.json
```

### 4.4 Comparison list vs all

```bash
python evaluation/compare_models_failure.py \
    xgb_failure_prediction/nested_cv_list/oof_predictions.csv \
    xgb_failure_prediction/nested_cv_all/oof_predictions.csv \
    --names XGB-list XGB-all
```

### 4.5 EF inference on new data

```bash
python xgb_failure_prediction/inference/predict.py new_extubations.parquet --features list --out predictions.csv --shap
```

The input must be built with the same pipeline (same columns as `failure_features.parquet`, features from the 24 h before a cutoff 30 min before extubation). The output is a predicted risk per extubation, optionally with SHAP values. No decision threshold is applied.

---

## 5. M3: (Expert)RuleFit failure model

Uses the same `data/failure_features.parquet` and `data/nested_folds.csv` as M2. All settings
(rule grid, penalties, lambda choice) are in `erf_failure_prediction/config.py`; expert rules are
YAML files in `erf_failure_prediction/rules/`.

### 5.1 Nested cross-validation of all variants

```bash
cd erf_failure_prediction

python nested_cv_erf.py --out results/rulefit                                                     # RuleFit (data rules only)
python nested_cv_erf.py --rules rules/expert_score_khamiees.yaml --out results/erf_khamiees      # + Khamiees score (confirmatory)
python nested_cv_erf.py --rules rules/expert_score_khamiees.yaml --expert-only --out results/khamiees_only
python nested_cv_erf.py --rules rules/expert_rules_failure.yaml --out results/erf_rules          # + 11 literature rules (optional)
python nested_cv_erf.py --rules rules/expert_rules_failure_conf.yaml --expert-only --out results/rules_only
```

Add `--quick` for a short test run. Each output folder contains `oof_predictions.csv`,
`metrics.csv`, the selected terms per fold, expert-term stability and SHAP importance.

### 5.2 Final model

```bash
cd erf_failure_prediction
python final_erf.py --rules rules/expert_score_khamiees.yaml --out results/final_erf
```

Output: `final_terms.csv` / `final_terms.tex` (all non-zero terms with coefficient, odds ratio,
support and importance), `final_choice.csv` and `final_model.joblib`
(`model.predict_proba(df)` on new data).

### 5.3 Comparisons

```bash
# value of expert knowledge: RuleFit + Khamiees vs RuleFit
python evaluation/compare_models_failure.py \
    erf_failure_prediction/results/erf_khamiees/oof_predictions.csv \
    erf_failure_prediction/results/rulefit/oof_predictions.csv \
    --names ERF-Khamiees RuleFit

# M2 vs M3
python evaluation/compare_models_failure.py \
    xgb_failure_prediction/nested_cv_list/oof_predictions.csv \
    erf_failure_prediction/results/erf_khamiees/oof_predictions.csv \
    --names XGB-list ERF-Khamiees
```

---

## Citation

Carroll, K., Sierks, J., Steenbakker, M.: *Readiness versus Risk: Explainable Prediction of Extubation Decisions and Failure in the ICU.* VU Amsterdam (2026). Data: AmsterdamUMCdb v1.5.0, Amsterdam UMC.