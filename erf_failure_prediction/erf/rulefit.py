"""
ExpertRuleFit for a binary outcome.

Model (RuleFit, Friedman & Popescu 2008, with expert knowledge as in
"Compatible Expert RuleFit", Nalenz & Augustin):

    logit P(failure) = b0 + sum_k a_k * expert_term_k
                          + sum_m b_m * data_rule_m
                          + sum_j c_j * linear_term_j

All coefficients get an L1 (lasso) penalty  lambda * w * |coef|  with a penalty
factor w per term (config.PENALTY_FACTOR):
    w = 1   data rules and linear terms
    w = 0   confirmatory expert rules: never shrunk, always in the model
    0<w<1   optional expert rules: a head start, but can still drop out

Data rules come from shallow regression trees grown by gradient boosting on the
training patients only. Missing values are kept: the trees learn which side a
missing value goes, and the rule text says "(or missing)" when it applies.
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from .expert_rules import evaluate_rule


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def encode_features(df, id_cols, label, columns=None):
    """Numeric feature matrix (NaN kept). Text/category columns are one-hot encoded.

    `columns` = the training columns; pass it for validation/test data so the
    columns line up (a category unseen in training just gets all zeros).
    """
    X = df.drop(columns=[c for c in id_cols + [label] if c in df.columns])
    cat_cols = [c for c in X if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype == bool]
    bool_cols = [c for c in cat_cols if X[c].dtype == bool]
    X[bool_cols] = X[bool_cols].astype(float)
    cat_cols = [c for c in cat_cols if c not in bool_cols]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, prefix_sep="=", dtype=float)
    X = X.astype(float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def _fista(Z1, y, pen, lam, x, tol, max_iter, alpha=1.0):
    """FISTA with adaptive restart on columns Z1 (first column = intercept)."""
    n = len(y)
    step = 4 * n / np.linalg.norm(Z1, 2) ** 2          # 1 / Lipschitz constant
    thr = step * lam * alpha * pen                     # L1 part
    shrink = 1.0 + step * lam * (1 - alpha) * pen      # L2 part (elastic net)
    x_old, v, t = x.copy(), x.copy(), 1.0
    for _ in range(max_iter):
        u = v - step * (Z1.T @ (_sigmoid(Z1 @ v) - y) / n)
        x_new = np.sign(u) * np.maximum(np.abs(u) - thr, 0.0) / shrink   # elastic-net prox
        if (v - x_new) @ (x_new - x_old) > 0:                         # restart momentum
            t = 1.0
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v = x_new + (t - 1) / t_new * (x_new - x_old)
        done = np.max(np.abs(x_new - x_old)) < tol * (1 + np.max(np.abs(x_new)))
        x_old, t = x_new, t_new
        if done:
            break
    return x_old


def weighted_l1_logistic_path(Z, y, w, lambdas, tol=1e-6, max_iter=5000, alpha=1.0):
    """L1-penalised logistic regression with a penalty factor per column.

    minimise  mean logloss(y, b0 + Z beta)
              + lambda * sum_j w_j * (alpha * |beta_j| + (1 - alpha) / 2 * beta_j^2)
    alpha = 1 is the lasso, alpha < 1 elastic net (as glmnet / R ExpertRuleFit).

    Solved for every lambda in `lambdas` (largest first), each warm-started from
    the previous one, like glmnet. For speed only the columns that can be non-zero
    (sequential strong rule) are optimised; afterwards the optimality (KKT)
    conditions are checked on ALL columns and violators are added, so the answer
    is the same as optimising everything. Returns (intercepts, coefs[n_lambda, p]).
    """
    n, p = Z.shape
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    b0 = np.log(y.mean() / (1 - y.mean()))
    beta = np.zeros(p)
    lam_prev = None
    b0s, betas = [], []
    for lam in lambdas:
        grad = np.abs(Z.T @ (_sigmoid(b0 + Z @ beta) - y)) / n
        lp = lam if lam_prev is None else lam_prev
        active = (w == 0) | (beta != 0) | (grad >= alpha * w * (2 * lam - lp))   # strong rule
        while True:
            idx = np.flatnonzero(active)
            Z1 = np.column_stack([np.ones(n), Z[:, idx]])
            x = _fista(Z1, y, np.concatenate([[0.0], w[idx]]), lam,
                       np.concatenate([[b0], beta[idx]]), tol, max_iter, alpha)
            b0, beta = x[0], np.zeros(p)
            beta[idx] = x[1:]
            grad = np.abs(Z.T @ (_sigmoid(b0 + Z @ beta) - y)) / n
            viol = ~active & (grad > alpha * w * lam * (1 + 1e-4))         # KKT check
            if not viol.any():
                break
            active |= viol
        lam_prev = lam
        b0s.append(b0)
        betas.append(beta.copy())
    return np.array(b0s), np.array(betas)


# --------------------------------------------------------------------------
# rules
# --------------------------------------------------------------------------
class Rule:
    """A conjunction of conditions (feature_index, op, threshold, missing_is_true)."""

    def __init__(self, conditions):
        self.conditions = self._simplify(conditions)

    @staticmethod
    def _simplify(conditions):
        # keep the tightest threshold per (feature, direction); x<=5 & x<=3 -> x<=3
        best = {}
        for f, op, t, nan_ok in conditions:
            key = (f, op)
            if key not in best:
                best[key] = (f, op, t, nan_ok)
            else:
                _, _, t0, n0 = best[key]
                t_new = min(t, t0) if op == "<=" else max(t, t0)
                best[key] = (f, op, t_new, n0 and nan_ok)
        return tuple(sorted(best.values()))

    def evaluate(self, X):
        out = np.ones(X.shape[0], dtype=bool)
        for f, op, t, nan_ok in self.conditions:
            x = X[:, f]
            with np.errstate(invalid="ignore"):
                ok = x <= t if op == "<=" else x > t
            out &= ok | (np.isnan(x) if nan_ok else False)
        return out

    def to_text(self, names, binary, has_missing):
        parts = []
        for f, op, t, nan_ok in self.conditions:
            if binary[f]:
                s = f"{names[f]} {'is not' if op == '<=' else 'is'} 1"
            else:
                s = f"{names[f]} {op} {t:.4g}"
            if nan_ok and has_missing[f]:   # only mention it if the variable is ever missing
                s = f"({s} or missing)"
            parts.append(s)
        return " and ".join(parts)


def _rules_from_tree(tree):
    """Every node except the root becomes a rule (the path from the root to it)."""
    t = tree.tree_
    rules = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            return
        f, thr = int(t.feature[node]), float(t.threshold[node])
        miss_left = bool(t.missing_go_to_left[node])
        for child, cond in ((t.children_left[node], (f, "<=", thr, miss_left)),
                            (t.children_right[node], (f, ">", thr, not miss_left))):
            new = conds + [cond]
            rules.append(Rule(new))
            walk(child, new)

    walk(0, [])
    return rules


def generate_rules(X, y, n_trees, mean_depth, learning_rate, subsample,
                   min_samples_leaf, random_state, max_depth=None):
    """Grow boosted regression trees on the logistic gradient and collect their rules.

    Tree depth varies per tree (around `mean_depth`) so we get both short and
    longer rules, as in the original RuleFit.
    """
    rng = np.random.default_rng(random_state)
    n = len(y)
    F = np.full(n, np.log(y.mean() / (1 - y.mean())))
    rules = []
    for _ in range(n_trees):
        depth = int(np.clip(1 + rng.poisson(mean_depth - 1), 1, max_depth or 2 * mean_depth))
        idx = rng.choice(n, size=int(subsample * n), replace=False)
        resid = y - _sigmoid(F)
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_samples_leaf,
                                     random_state=int(rng.integers(1 << 31)))
        tree.fit(X[idx], resid[idx])
        F += learning_rate * tree.predict(X)
        rules.extend(_rules_from_tree(tree))
    return rules


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class ExpertRuleFit:
    def __init__(self, expert_rules, penalty_factor, id_cols, label="failure",
                 n_trees=100, mean_depth=3, max_depth=None, learning_rate=0.1, subsample=0.5,
                 min_samples_leaf=20, min_support=0.02, include_linear=True,
                 winsor_q=0.025, random_state=42, alpha=1.0):
        self.expert_rules = list(expert_rules)
        self.penalty_factor = penalty_factor
        self.id_cols, self.label = id_cols, label
        self.n_trees, self.mean_depth, self.max_depth = n_trees, mean_depth, max_depth
        self.learning_rate, self.subsample = learning_rate, subsample
        self.min_samples_leaf, self.min_support = min_samples_leaf, min_support
        self.include_linear, self.winsor_q = include_linear, winsor_q
        self.random_state = random_state
        self.alpha = alpha                 # 1 = lasso, <1 = elastic net

    # ---- building the terms (rules + linear) on training data ----------------
    def fit_terms(self, df, y):
        """Generate rules and linear-term settings from TRAINING data only."""
        y = np.asarray(y, float)
        Xdf = encode_features(df, self.id_cols, self.label)
        self.columns_ = list(Xdf.columns)
        X = Xdf.to_numpy()
        self.binary_ = [set(np.unique(c[~np.isnan(c)])) <= {0.0, 1.0} for c in X.T]
        self.has_missing_ = np.isnan(X).any(axis=0)

        # expert terms: linear expert terms get the same treatment as linear terms
        expert_cols, self.expert_linear_ = [], {}
        for r in self.expert_rules:
            v = evaluate_rule(r, df)
            if r.kind == "linear":
                # discrete terms such as a 0-3 score are not winsorised (that would cut off the top)
                discrete = len(np.unique(v[~np.isnan(v)])) <= 10
                self.expert_linear_[r.name] = self._linear_settings(v, winsorise=not discrete)
                v = self._apply_linear(v, self.expert_linear_[r.name])
            expert_cols.append(v)

        # data rules: drop rare/near-universal ones, duplicates, complements and
        # rules identical to an expert rule
        seen = {np.packbits(c.astype(bool)).tobytes()
                for c, r in zip(expert_cols, self.expert_rules) if r.kind == "rule"}
        kept = []
        for rule in generate_rules(X, y, self.n_trees, self.mean_depth, self.learning_rate,
                                   self.subsample, self.min_samples_leaf, self.random_state,
                                   self.max_depth):
            col = rule.evaluate(X)
            s = col.mean()
            if s < self.min_support or s > 1 - self.min_support:
                continue
            key, comp = np.packbits(col).tobytes(), np.packbits(~col).tobytes()
            if key in seen or comp in seen:
                continue
            seen.add(key)
            kept.append(rule)
        self.rules_ = kept

        # linear terms: winsorise, impute median, scale to 0.4/sd (Friedman)
        self.linear_ = []
        if self.include_linear:
            for j, c in enumerate(X.T):
                st = self._linear_settings(c)
                if st is not None:
                    self.linear_.append((j, st))

        self.term_names_ = ([r.name for r in self.expert_rules]
                            + [f"rule_{i}" for i in range(len(self.rules_))]
                            + [f"lin_{self.columns_[j]}" for j, _ in self.linear_])
        self.term_origin_ = ([f"expert ({r.penalty_label})" for r in self.expert_rules]
                             + ["data rule"] * len(self.rules_) + ["linear"] * len(self.linear_))
        self.weights_ = np.array([r.penalty for r in self.expert_rules]
                                 + [self.penalty_factor["data"]] * len(self.rules_)
                                 + [self.penalty_factor["linear"]] * len(self.linear_))
        self.Z_train_, self.y_train_ = self.transform(df), y
        return self

    def _linear_settings(self, v, winsorise=True):
        v = np.asarray(v, float)
        ok = v[~np.isnan(v)]
        if len(ok) == 0:
            return None
        q = self.winsor_q if winsorise else 0.0
        lo, hi = np.quantile(ok, [q, 1 - q])
        clipped = np.clip(ok, lo, hi)
        sd = clipped.std()
        if sd == 0:
            return None
        return {"lo": lo, "hi": hi, "median": float(np.median(clipped)), "scale": 0.4 / sd}

    @staticmethod
    def _apply_linear(v, st):
        v = np.clip(np.asarray(v, float), st["lo"], st["hi"])
        v = np.where(np.isnan(v), st["median"], v)
        return (v - st["median"]) * st["scale"]

    def transform(self, df):
        """Design matrix [expert terms | data rules | linear terms] for any dataframe."""
        X = encode_features(df, self.id_cols, self.label, columns=self.columns_).to_numpy()
        cols = []
        for r in self.expert_rules:
            v = evaluate_rule(r, df)
            cols.append(self._apply_linear(v, self.expert_linear_[r.name]) if r.kind == "linear" else v)
        cols += [r.evaluate(X).astype(float) for r in self.rules_]
        cols += [self._apply_linear(X[:, j], st) for j, st in self.linear_]
        return np.column_stack(cols) if cols else np.zeros((len(df), 0))

    # ---- fitting the penalised logistic regression --------------------------------
    def lambda_max(self):
        """Smallest lambda for which every penalised term is zero."""
        Z, y, w = self.Z_train_, self.y_train_, self.weights_
        b0, B = weighted_l1_logistic_path(Z, y, w, [1e6], alpha=self.alpha)   # only unpenalised terms
        p = _sigmoid(b0[0] + Z @ B[0])
        g = np.abs(Z.T @ (p - y)) / len(y)
        pen = w > 0
        return float(np.max(g[pen] / (self.alpha * w[pen]))) if pen.any() else 1.0

    def fit_path(self, lambdas):
        self.lambdas_ = np.asarray(lambdas, float)
        self.intercepts_, self.coefs_ = weighted_l1_logistic_path(
            self.Z_train_, self.y_train_, self.weights_, self.lambdas_, alpha=self.alpha)
        self.k_ = len(self.lambdas_) - 1
        return self

    def select(self, k):
        """Choose which lambda on the path is used for prediction."""
        self.k_ = int(k)
        return self

    def predict_proba(self, df, all_lambdas=False):
        Z = self.transform(df)
        if all_lambdas:
            return _sigmoid(self.intercepts_[None, :] + Z @ self.coefs_.T)   # n x n_lambda
        return _sigmoid(self.intercepts_[self.k_] + Z @ self.coefs_[self.k_])

    # ---- interpretation ----------------------------------------------------------------
    def rules_table(self, all_terms=False):
        """Terms in the chosen model, sorted by importance.

        importance = |coef| * sd(term) on the training data  (Friedman & Popescu),
        odds_ratio = exp(coef) for rules (1 vs 0); for linear terms per 0.4 sd step.
        """
        beta = self.coefs_[self.k_]
        Z = self.Z_train_
        defs = ([r.condition or f"{r.feature} (linear)" for r in self.expert_rules]
                + [r.to_text(self.columns_, self.binary_, self.has_missing_) for r in self.rules_]
                + [f"{self.columns_[j]} (linear, winsorised {st['lo']:.4g}-{st['hi']:.4g})"
                   for j, st in self.linear_])
        n_exp, n_rules = len(self.expert_rules), len(self.rules_)
        is_rule = np.array([r.kind == "rule" for r in self.expert_rules]
                           + [True] * n_rules + [False] * len(self.linear_))
        expected = [r.direction for r in self.expert_rules] + [None] * (len(beta) - n_exp)
        sign_warning = [
            (e == "+" and b < 0) or (e == "-" and b > 0) for e, b in zip(expected, beta)]

        scales = ([self.expert_linear_[r.name]["scale"] if r.kind == "linear" else 1.0
                   for r in self.expert_rules]
                  + [1.0] * n_rules + [st["scale"] for _, st in self.linear_])
        tab = pd.DataFrame({
            "term": self.term_names_, "origin": self.term_origin_, "definition": defs,
            "coef": beta, "odds_ratio": np.exp(beta),
            # for linear terms: odds ratio per 1 unit of the original variable (e.g. per score point)
            "odds_ratio_per_unit": np.where(is_rule, np.nan, np.exp(beta * np.array(scales))),
            "support": np.where(is_rule, Z.mean(axis=0), np.nan),
            "importance": np.abs(beta) * Z.std(axis=0),
            "penalty_factor": self.weights_,
            "expected_direction": expected, "wrong_direction": sign_warning,
        })
        if not all_terms:
            tab = tab[(tab["coef"] != 0) | tab["origin"].str.startswith("expert")]
        return tab.sort_values("importance", ascending=False).reset_index(drop=True)

    def shap_values(self, df, background, max_background=200, seed=0):
        """Exact (interventional) SHAP values in log-odds, one column per feature column.

        The model is additive over terms, so the SHAP value of a term is
        beta * (term(x) - mean term over the background). A data rule uses up to 3 variables;
        its share is split over them with the exact Shapley formula (at most 8 subsets).
        Expert terms get their own column "expert:<name>". Returns (DataFrame, base_value),
        where base_value + row sum = the model's log-odds for that patient.
        """
        from itertools import combinations
        from math import factorial

        rng = np.random.default_rng(seed)
        bg = background if len(background) <= max_background else \
            background.iloc[rng.choice(len(background), max_background, replace=False)]
        X = encode_features(df, self.id_cols, self.label, columns=self.columns_).to_numpy()
        B = encode_features(bg, self.id_cols, self.label, columns=self.columns_).to_numpy()
        Z, Zb = self.transform(df), self.transform(bg)
        beta, b0 = self.coefs_[self.k_], self.intercepts_[self.k_]
        n = len(df)
        out = {c: np.zeros(n) for c in self.columns_}
        n_exp = len(self.expert_rules)

        for i, r in enumerate(self.expert_rules):                 # expert terms: own column
            out[f"expert:{r.name}"] = beta[i] * (Z[:, i] - Zb[:, i].mean())

        def cond(x, op, t, nan_ok):
            with np.errstate(invalid="ignore"):
                ok = x <= t if op == "<=" else x > t
            return ok | (np.isnan(x) if nan_ok else False)

        for j, rule in enumerate(self.rules_):                   # data rules: Shapley over variables
            b = beta[n_exp + j]
            if b == 0:
                continue
            feats = sorted({f for f, _, _, _ in rule.conditions})
            cx, cb = {}, {}
            for f in feats:
                cs = [c for c in rule.conditions if c[0] == f]
                cx[f] = np.logical_and.reduce([cond(X[:, f], op, t, na) for _, op, t, na in cs]).astype(float)
                cb[f] = np.logical_and.reduce([cond(B[:, f], op, t, na) for _, op, t, na in cs]).astype(float)
            m = {}                                                # mean over background of the product
            for size in range(len(feats) + 1):
                for T in combinations(feats, size):
                    m[T] = np.prod([cb[f] for f in T], axis=0).mean() if T else 1.0
            V = len(feats)
            for f in feats:
                others = [g for g in feats if g != f]
                phi = np.zeros(n)
                for size in range(len(others) + 1):
                    w = factorial(size) * factorial(V - size - 1) / factorial(V)
                    for S in combinations(others, size):
                        with_f = tuple(sorted(S + (f,)))
                        rest_with = tuple(g for g in feats if g not in with_f)
                        rest_without = tuple(g for g in feats if g not in S)
                        px = np.prod([cx[g] for g in S], axis=0) if S else np.ones(n)
                        phi += w * (px * cx[f] * m[rest_with] - px * m[rest_without])
                out[self.columns_[f]] += b * phi

        for t, (col, _) in enumerate(self.linear_):              # linear terms
            idx = n_exp + len(self.rules_) + t
            out[self.columns_[col]] += beta[idx] * (Z[:, idx] - Zb[:, idx].mean())

        base = float(b0 + Zb.mean(axis=0) @ beta)
        return pd.DataFrame(out, index=df.index), base

    def term_variables(self):
        """Per term (same order as term_names_): the feature columns it uses.
        Expert terms return ["expert:<name>"]; used to sum importance per clinical variable."""
        out = [[f"expert:{r.name}"] for r in self.expert_rules]
        out += [sorted({self.columns_[f] for f, _, _, _ in r.conditions}) for r in self.rules_]
        out += [[self.columns_[j]] for j, _ in self.linear_]
        return out

    def __repr__(self):
        n = (self.coefs_[self.k_] != 0).sum() if hasattr(self, "coefs_") else "?"
        return (f"ExpertRuleFit({len(self.expert_rules)} expert terms, "
                f"{len(getattr(self, 'rules_', []))} data rules, {n} non-zero)")
