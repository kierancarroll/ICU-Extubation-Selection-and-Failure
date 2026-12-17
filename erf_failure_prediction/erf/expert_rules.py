"""
Read the expert rules from YAML and turn them into 0/1 (or linear) columns.

Expert rules are evaluated on the ORIGINAL dataframe (before one-hot encoding),
so you can write text comparisons such as  sputum_last == "abundant".
"""
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd
import yaml


@dataclass
class ExpertRule:
    name: str
    penalty: float                 # penalty factor, 0 = unpenalised
    kind: str                      # "rule" or "linear"
    condition: str | None = None   # for kind == "rule"
    feature: str | None = None     # for kind == "linear"
    direction: str | None = None   # "+", "-" or None
    source: str = ""
    penalty_label: str = ""        # confirmatory / optional / custom


def load_expert_rules(path, penalty_factors):
    """Read rules/expert_rules.yaml and check that every entry is complete."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    rules, seen = [], set()
    for i, r in enumerate(raw.get("rules") or []):
        where = f"{path}, rule #{i + 1}"
        name = str(r.get("name", "")).strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"{where}: name '{name}' must be letters/digits/_ only")
        if name in seen:
            raise ValueError(f"{where}: duplicate name '{name}'")
        seen.add(name)

        has_cond, has_feat = "condition" in r, "feature" in r
        if has_cond == has_feat:
            raise ValueError(f"{where} ({name}): give exactly one of 'condition' or 'feature'")

        pen = r.get("penalty", "optional")
        if isinstance(pen, (int, float)) and not isinstance(pen, bool):
            if not 0 <= pen <= 1:
                raise ValueError(f"{where} ({name}): numeric penalty must be between 0 and 1")
            factor, label = float(pen), "custom"
        elif pen in ("confirmatory", "optional"):
            factor, label = float(penalty_factors[pen]), pen
        else:
            raise ValueError(f"{where} ({name}): penalty must be confirmatory, optional or a number")

        direction = r.get("direction")
        if direction is not None:
            direction = str(direction).strip()
            if direction not in ("+", "-"):
                raise ValueError(f"{where} ({name}): direction must be '+' or '-'")

        rules.append(ExpertRule(
            name=name, penalty=factor, penalty_label=label,
            kind="rule" if has_cond else "linear",
            condition=str(r["condition"]) if has_cond else None,
            feature=str(r["feature"]) if has_feat else None,
            direction=direction, source=str(r.get("source", "")),
        ))
    return rules


def evaluate_rule(rule, df):
    """Return a float array: 0/1 for a rule, raw values (may contain NaN) for a linear term."""
    if rule.kind == "linear":
        if rule.feature in df:                        # a column name
            return pd.to_numeric(df[rule.feature], errors="raise").to_numpy(float)
        try:                                          # or a formula, e.g. a clinical score
            out = df.eval(rule.feature, engine="python")
        except Exception as e:
            raise KeyError(f"expert term '{rule.name}': '{rule.feature}' is not a column "
                           f"and could not be evaluated as a formula\n  -> {e}") from e
        return pd.to_numeric(pd.Series(out, index=df.index), errors="raise").to_numpy(float)
    try:
        out = df.eval(rule.condition, engine="python")
    except Exception as e:  # make the error message point to the rule
        raise ValueError(f"expert rule '{rule.name}' could not be evaluated: "
                         f"{rule.condition!r}\n  -> {e}") from e
    out = pd.Series(out, index=df.index)
    if out.dtype != bool and not set(out.dropna().unique()) <= {0, 1, True, False}:
        raise ValueError(f"expert rule '{rule.name}' does not give True/False: {rule.condition!r}")
    return out.fillna(False).astype(float).to_numpy()


def describe_expert_rules(rules, df):
    """Support (fraction of patients where the rule is 1) and failure rate when 1 / 0."""
    rows = []
    y = df["failure"].to_numpy() if "failure" in df else None
    for r in rules:
        v = evaluate_rule(r, df)
        row = {"name": r.name, "penalty": r.penalty_label, "kind": r.kind,
               "definition": r.condition or r.feature}
        if r.kind == "rule":
            row["support"] = v.mean()
            if y is not None:
                row["failure_rate_if_1"] = y[v == 1].mean() if (v == 1).any() else np.nan
                row["failure_rate_if_0"] = y[v == 0].mean() if (v == 0).any() else np.nan
        else:
            row["missing_pct"] = np.isnan(v).mean() * 100
        rows.append(row)
    return pd.DataFrame(rows)
