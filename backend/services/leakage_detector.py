import re

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import normalized_mutual_info_score

_SUSPICIOUS_NAME = re.compile(
    r"(target|label|outcome|result|final|future|post|after|surviv|"
    r"diagnos|discharg|payment|paid|death|closed|resolution)",
    re.IGNORECASE,
)
_POST_OUTCOME_NAME = re.compile(
    r"(future|post|after|surviv|diagnos|discharg|payment|paid|death|closed|resolution)",
    re.IGNORECASE,
)


def _association_score(
    feature: pd.Series, target: pd.Series, problem_type: str
) -> float | None:
    valid = feature.notna() & target.notna()
    left = feature.loc[valid]
    right = target.loc[valid]
    if len(left) < 4:
        return None

    if problem_type == "regression":
        if not is_numeric_dtype(left):
            return None
        x = pd.to_numeric(left, errors="coerce").replace([np.inf, -np.inf], np.nan)
        y = pd.to_numeric(right, errors="coerce").replace([np.inf, -np.inf], np.nan)
        finite = x.notna() & y.notna()
        if finite.sum() < 4:
            return None
        correlation = x.loc[finite].corr(y.loc[finite])
        return abs(float(correlation)) if pd.notna(correlation) else None

    if is_numeric_dtype(left):
        numeric = pd.to_numeric(left, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if numeric.nunique() > 10:
            binned = pd.qcut(numeric, q=min(10, numeric.nunique()), duplicates="drop")
            left_codes, _ = pd.factorize(binned, sort=False)
        else:
            left_codes, _ = pd.factorize(numeric, sort=False)
    else:
        left_codes, _ = pd.factorize(left, sort=False)
    right_codes, _ = pd.factorize(right, sort=False)
    return float(normalized_mutual_info_score(left_codes, right_codes))


def detect_potential_leakage(
    dataframe: pd.DataFrame,
    target_column: str,
    problem_type: str,
    identifier_columns: list[dict],
) -> list[dict[str, str | bool]]:
    target = dataframe[target_column]
    identifiers = {item["column"] for item in identifier_columns}
    findings: dict[str, dict] = {}

    def add_finding(column: str, reason: str, risk_level: str) -> None:
        finding = findings.setdefault(
            column, {"feature": column, "reasons": [], "risk_level": risk_level}
        )
        finding["reasons"].append(reason)
        if risk_level == "high":
            finding["risk_level"] = "high"

    for column in dataframe.columns:
        name = str(column)
        if column == target_column:
            continue

        feature = dataframe[column]
        comparable = target.notna()
        if comparable.any() and feature.loc[comparable].notna().all():
            if feature.loc[comparable].reset_index(drop=True).equals(
                target.loc[comparable].reset_index(drop=True)
            ):
                add_finding(name, "Feature values are identical to the target.", "high")

        if _POST_OUTCOME_NAME.search(name):
            add_finding(
                name,
                "Column name suggests information recorded after the outcome.",
                "high",
            )
        elif _SUSPICIOUS_NAME.search(name):
            add_finding(
                name,
                "Column name contains a target or outcome-related term.",
                "medium",
            )

        if name in identifiers:
            add_finding(
                name,
                "Identifier-like features can encode row identity rather than generalizable signal.",
                "medium",
            )

        score = _association_score(feature, target, problem_type)
        threshold = 0.95 if problem_type == "regression" else 0.9
        if score is not None and score >= threshold:
            add_finding(
                name,
                f"Unusually strong univariate target association (score={score:.3f}).",
                "high" if score >= 0.98 else "medium",
            )

    return [
        {
            "feature": item["feature"],
            "reason": " ".join(item["reasons"]),
            "risk_level": item["risk_level"],
            "is_confirmed_leakage": False,
        }
        for item in findings.values()
    ]
