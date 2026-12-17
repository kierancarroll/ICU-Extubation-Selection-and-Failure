"""
Settings for the ExpertRuleFit (ERF) failure model. Change things here, not inside the scripts.

Data and variables are SHARED with the XGBoost model:
  - data:      repo/data/failure_features.parquet and repo/data/nested_folds.csv, made by
               data_preparation/ (prepare_failure_data.py, make_split.py)
  - variables: FEATURES and EXCLUDE_SUFFIXES are imported from feature_list.py, so ERF and
               XGBoost always use exactly the same predictors
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # erf_failure_prediction/
REPO = HERE.parent                              # repository root

# ---- data (made by data_preparation/, never on GitHub) -------------------------
DATA = REPO / "data"
FEATURES_FILE = str(DATA / "failure_features.parquet")
FOLDS_FILE = str(DATA / "nested_folds.csv")
EXPERT_RULES_FILE = str(HERE / "rules" / "expert_rules.yaml")   # no expert rules = plain RuleFit

# ---- shared variable list ------------------------------------------------------
# feature_list.py lives in data_preparation/ (or data_preparation/failure_prediction/)
for _p in (REPO / "data_preparation" / "failure_prediction", REPO / "data_preparation"):
    if (_p / "feature_list.py").exists():
        sys.path.insert(0, str(_p))
        break
from feature_list import FEATURES, EXCLUDE_SUFFIXES   # noqa: E402

# never used as features
ID_COLS = ["person_id", "visit_occurrence_id", "episode_id", "intubation_dt", "extubation_dt",
           "feature_cutoff_dt", "died_without_reintubation"]
LABEL = "failure"
SEED = 42

# ---- rule generation -----------------------------------------------------------
# tuned in the inner cross-validation: one of these settings is chosen per outer fold
RULE_GRID = [
    {"n_trees": 100, "mean_depth": 2},
    {"n_trees": 100, "mean_depth": 3},
    {"n_trees": 200, "mean_depth": 3},
]
MAX_RULE_LENGTH = 3        # max number of conditions per rule (= max tree depth)
LEARNING_RATE = 0.1        # boosting step of the trees that produce the rules
SUBSAMPLE = 0.5            # each tree sees a random half of the training patients
MIN_SAMPLES_LEAF = 20      # no rules about tiny groups
MIN_SUPPORT = 0.02         # drop rules that apply to < 2% or > 98% of patients

# ---- linear terms (Friedman & Popescu 2008) ---------------------------------------
INCLUDE_LINEAR = True      # every numeric feature also as a linear term
WINSOR_Q = 0.025           # clipped at the 2.5% / 97.5% quantile, scaled to SD 0.4, missing -> median

# ---- penalties: factor that multiplies the L1 penalty of a term --------------------
PENALTY_FACTOR = {
    "data": 1.0,           # rules found by the trees
    "linear": 1.0,         # linear terms
    "confirmatory": 0.0,   # expert terms that must stay in the model (never penalised)
    "optional": 0.5,       # expert terms with half the penalty: a head start, but can be dropped
}

# ---- lasso path and tuning -------------------------------------------------------
N_LAMBDAS = 30
LAMBDA_MIN_RATIO = 1e-3
ALPHA = 1.0                # 1 = lasso
CV_METRIC = "logloss"      # inner CV criterion (binary cross-entropy)
LAMBDA_CHOICE = "1se"      # sparsest model within 1 SE of the best log loss

# ---- evaluation -----------------------------------------------------------------
TARGET_RECALL = 0.80       # only for the (unreported) threshold metrics
N_BOOTSTRAP = 2000         # same as XGBoost
N_CAL_BINS = 10
