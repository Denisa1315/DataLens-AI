import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

_SUSPICIOUS_NAME = re.compile(
    r"(^|[_\s-])(target|label|outcome|result|final)([_\s-]|$)",
    re.IGNORECASE,
)
_POST_OUTCOME_NAME = re.compile(
    r"(future|post|after|surviv|diagnos|discharg|payment|paid|death|closed|resolution)",
    re.IGNORECASE,
)


def _exact_target_copy(feature: pd.Series, target: pd.Series) -> bool:
    valid = target.notna() & feature.notna()
    target_rows = int(target.notna().sum())
    comparable_rows = int(valid.sum())
    if comparable_rows < min(5, target_rows) or comparable_rows / max(target_rows, 1) < 0.8:
        return False
    if not valid.any() or not feature.loc[valid].reset_index(drop=True).equals(
        target.loc[valid].reset_index(drop=True)
    ):
        left = feature.loc[valid].reset_index(drop=True)
        right = target.loc[valid].reset_index(drop=True)
        if left.empty:
            return False
        left_numeric = pd.to_numeric(left, errors="coerce")
        right_numeric = pd.to_numeric(right, errors="coerce")
        if (
            left_numeric.notna().all()
            and right_numeric.notna().all()
            and np.array_equal(
                left_numeric.to_numpy(dtype=float),
                right_numeric.to_numpy(dtype=float),
            )
        ):
            return True
        return left.astype(str).equals(right.astype(str))
    return True


def _classification_determinism(
    feature: pd.Series, target: pd.Series
) -> tuple[float, int, int] | None:
    pairs = pd.DataFrame({"feature": feature, "target": target}).dropna()
    if len(pairs) < 10:
        return None
    feature_counts = pairs.groupby("feature", dropna=False, observed=True).size()
    if len(feature_counts) < 3 or feature_counts.min() < 2:
        return None
    if len(feature_counts) / len(pairs) > 0.8:
        return None
    target_counts = pairs.groupby("feature", dropna=False, observed=True)[
        "target"
    ].value_counts()
    maximum_by_feature = target_counts.groupby(level=0).max()
    purity = float(maximum_by_feature.sum() / len(pairs))
    return purity, int(len(feature_counts)), int(len(pairs))


def _regression_association(
    feature: pd.Series, target: pd.Series
) -> tuple[float, int] | None:
    if not is_numeric_dtype(feature.dtype) or not is_numeric_dtype(target.dtype):
        return None
    x = pd.to_numeric(feature, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(target, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = x.notna() & y.notna()
    if int(valid.sum()) < 10 or x.loc[valid].nunique() <= 2:
        return None
    correlation = x.loc[valid].corr(y.loc[valid])
    return (abs(float(correlation)), int(valid.sum())) if pd.notna(correlation) else None


def detect_potential_leakage(
    dataframe: pd.DataFrame,
    target_column: str,
    problem_type: str,
    identifier_columns: list[dict],
) -> list[dict[str, Any]]:
    target = dataframe[target_column]
    identifiers = {item["column"] for item in identifier_columns}
    findings: dict[str, dict[str, Any]] = {}

    def add_finding(
        column: str,
        finding_type: str,
        reason: str,
        evidence: list[str],
        risk_level: str,
        uncertainty: str,
        verification_steps: list[str],
    ) -> None:
        finding = findings.get(column)
        if finding is None:
            findings[column] = {
                "feature": column,
                "finding_type": finding_type,
                "reason": reason,
                "evidence": list(evidence),
                "risk_level": risk_level,
                "uncertainty": uncertainty,
                "verification_steps": list(verification_steps),
                "is_confirmed_leakage": False,
            }
            return
        finding["evidence"].extend(evidence)
        finding["reason"] = f"{finding['reason']} {reason}"
        if risk_level == "high":
            finding["risk_level"] = "high"
            finding["finding_type"] = finding_type
            finding["uncertainty"] = uncertainty
        elif finding["risk_level"] == "low" and risk_level == "medium":
            finding["risk_level"] = "medium"
            finding["finding_type"] = finding_type
            finding["uncertainty"] = uncertainty
        for step in verification_steps:
            if step not in finding["verification_steps"]:
                finding["verification_steps"].append(step)

    for column in dataframe.columns:
        name = str(column)
        if name == target_column:
            continue

        feature = dataframe[column]
        if _exact_target_copy(feature, target):
            add_finding(
                name,
                "exact_target_copy",
                "Feature values are identical to the target on rows where both are present.",
                ["Exact value comparison matched all comparable rows."],
                "high",
                "This is strong evidence of target duplication, but confirm the column's provenance and intended availability.",
                [
                    "Confirm how and when this column was created.",
                    "Check whether this field is available before the prediction outcome.",
                ],
            )

        if _POST_OUTCOME_NAME.search(name):
            add_finding(
                name,
                "post_outcome_name",
                "The column name suggests a possible post-outcome measurement.",
                ["Name-pattern heuristic matched a post-outcome term."],
                "medium",
                "A name pattern cannot establish when the field is recorded or whether it is available at prediction time.",
                [
                    "Check the data dictionary and event timestamp for this field.",
                    "Confirm its availability at the intended prediction time.",
                ],
            )
        elif _SUSPICIOUS_NAME.search(name):
            add_finding(
                name,
                "target_related_name",
                "The column name is target-related and merits a timing and provenance check.",
                ["Name-pattern heuristic matched a target-related term."],
                "low",
                "Column names are weak evidence and may be harmless domain terminology.",
                [
                    "Review the data dictionary and feature-generation code.",
                    "Confirm the field is available before the target is observed.",
                ],
            )

        if name in identifiers:
            add_finding(
                name,
                "identifier_overfitting",
                "Identifier-like values may encourage memorization or fail to generalize to new entities.",
                ["Identifier inference used multiple signals recorded in the feature-type summary."],
                "low",
                "An identifier can be legitimate, useful for grouping, or safe to use when the deployment population matches.",
                [
                    "Determine whether rows share entities or groups.",
                    "Evaluate with an entity-grouped split when records from the same entity can recur.",
                    "Check whether the identifier is available and stable at prediction time.",
                ],
            )

        if name in identifiers:
            continue
        if problem_type == "classification":
            association = _classification_determinism(feature, target)
            if association is not None and association[0] >= 0.98:
                purity, distinct_values, rows = association
                add_finding(
                    name,
                    "strong_class_association",
                    "Repeated feature values show an unusually deterministic association with the target.",
                    [
                        f"Observed class purity is {purity:.3f} across {distinct_values} feature values and {rows} rows."
                    ],
                    "medium",
                    "A strong association can be genuine; it does not prove leakage without temporal or provenance evidence.",
                    [
                        "Verify that the feature is not computed from the target or post-outcome information.",
                        "Compare feature availability and meaning at prediction time.",
                    ],
                )
        else:
            association = _regression_association(feature, target)
            if association is not None and association[0] >= 0.98:
                correlation, rows = association
                add_finding(
                    name,
                    "strong_regression_association",
                    "The feature has a very strong linear association with the regression target.",
                    [
                        f"Absolute Pearson correlation is {correlation:.3f} across {rows} finite rows."
                    ],
                    "medium",
                    "Correlation alone cannot distinguish a valid predictive relationship from target leakage.",
                    [
                        "Check whether the feature is derived from the target or measured after it.",
                        "Verify the feature can be obtained before the prediction is made.",
                    ],
                )

    return list(findings.values())
