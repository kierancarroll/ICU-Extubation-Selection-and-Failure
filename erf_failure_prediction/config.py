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

DATA = REPO / "data"
FEATURES_FILE = str(DATA / "failure_features.parquet")
FOLDS_FILE = str(DATA / "nested_folds.csv")
EXPERT_RULES_FILE = str(HERE / "rules" / "expert_rules.yaml")   # no expert rules = plain RuleFit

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

# rule generation 
# tuned in the inner cross-validation: one of these settings is chosen per outer fold
RULE_GRID = [
    {"n_trees": 100, "mean_depth": 2},
    {"n_trees": 100, "mean_depth": 3},
    {"n_trees": 200, "mean_depth": 3},
]
MAX_RULE_LENGTH = 3        
LEARNING_RATE = 0.1        
SUBSAMPLE = 0.5            
MIN_SAMPLES_LEAF = 20      
MIN_SUPPORT = 0.02         

#  linear terms 
INCLUDE_LINEAR = True      
WINSOR_Q = 0.025           

PENALTY_FACTOR = {
    "data": 1.0,           
    "linear": 1.0,         
    "confirmatory": 0.0,   
    "optional": 0.5,      
}

# lasso path and tuning 
LAMBDA_MIN_RATIO = 1e-3
ALPHA = 1.0                
CV_METRIC = "logloss"      
LAMBDA_CHOICE = "1se"      

#  evaluation 
TARGET_RECALL = 0.80      
N_BOOTSTRAP = 2000         
N_CAL_BINS = 10
