import math

from backend.schemas.recommendations import (
    DatasetReadinessScore,
    RecommendationRequest,
    ReadinessCategoryScore,
    ReadinessStatus,
)

_WEIGHTS = {
    "data_completeness": 0.30,
    "duplicate_records": 0.15,
    "feature_quality": 0.20,
    "target_quality": 0.20,
    "leakage_risk_checks": 0.15,
}

_METHODOLOGY = (
    "Custom heuristic, not a scientifically validated measure of model suitability "
    "or expected accuracy. Category scores start at 100 and apply bounded deductions. "
    "Completeness = 100 - overall missing-cell percentage. Duplicates = 100 - "
    "duplicate-row percentage. Feature quality deducts up to 40 points for the share "
    "of constant/entirely-missing input columns, 25 for high-cardinality input share, "
    "15 for input columns with infinite values, and 20 times the mean numeric outlier "
    "percentage as a fraction. Classification target quality deducts up to 35 points "
    "for missing targets, 25 for singleton class share, and 40*log10(imbalance ratio) "
    "(capped at 40); regression deducts up to 35 points for missing targets, 25 for "
    "non-finite targets, and 40 times target outlier share. Leakage checks deduct "
    "35/20/10 per high/medium/low-risk finding, capped at 100. Weighted total uses "
    "the published category weights. Any critical validation failure forces the "
    "status to significant issues, but does not erase the numerical score."
)


def _bounded_score(deduction: float) -> float:
    return round(max(0.0, min(100.0, 100.0 - deduction)), 2)


def _status_for_score(
    score: float, critical_override: bool = False
) -> ReadinessStatus:
    if critical_override or score < 60:
        return "significant_issues_detected"
    if score < 85:
        return "needs_preprocessing"
    return "generally_ready_for_further_modelling"


def _critical_failures(request: RecommendationRequest) -> list[str]:
    failures = list(request.critical_validation_failures)
    target = request.target_analysis
    if request.feature_analysis.usable_target_rows == 0:
        failures.append("No usable target rows are available for feature analysis.")
    if request.problem_type == "classification" and len(target.class_counts) < 2:
        failures.append("Classification target has fewer than two observed classes.")
    if (
        request.problem_type == "regression"
        and (target.distribution is None or target.distribution.get("count", 0) <= 0)
    ):
        failures.append("Regression target has no usable finite values.")
    return list(dict.fromkeys(failures))


def calculate_readiness_score(
    request: RecommendationRequest,
) -> DatasetReadinessScore:
    rows = request.dataset.rows
    input_feature_count = max(1, request.dataset.columns_count - 1)
    explanations: dict[str, list[str]] = {key: [] for key in _WEIGHTS}

    missing_percentage = request.quality.overall_missing_cell_percentage
    completeness_score = _bounded_score(missing_percentage)
    if missing_percentage:
        explanations["data_completeness"].append(
            f"Missing cells reduce this category by {missing_percentage:.2f} points."
        )

    duplicate_percentage = request.quality.duplicate_percentage
    duplicate_score = _bounded_score(duplicate_percentage)
    if duplicate_percentage:
        explanations["duplicate_records"].append(
            f"Duplicate rows reduce this category by {duplicate_percentage:.2f} points."
        )

    constant_features = (
        set(request.quality.constant_columns)
        | set(request.quality.entirely_missing_columns)
    ) - {request.target_column}
    high_cardinality_features = {
        item.column for item in request.quality.high_cardinality_categorical_columns
    } - {request.target_column}
    infinite_features = {
        column for column, count in request.quality.infinite_values.items()
        if count > 0 and column != request.target_column
    }
    bad_ratio = min(1.0, len(constant_features) / input_feature_count)
    cardinality_ratio = min(1.0, len(high_cardinality_features) / input_feature_count)
    infinite_ratio = min(1.0, len(infinite_features) / input_feature_count)
    outlier_percentages = [
        item.percentage or 0.0
        for column, item in request.quality.potential_outliers_iqr.items()
        if column != request.target_column and item.percentage is not None
    ]
    average_outlier_fraction = (
        min(100.0, sum(outlier_percentages) / len(outlier_percentages)) / 100
        if outlier_percentages
        else 0.0
    )
    feature_deductions = (
        40 * bad_ratio
        + 25 * cardinality_ratio
        + 15 * infinite_ratio
        + 20 * average_outlier_fraction
    )
    feature_score = _bounded_score(feature_deductions)
    for label, amount in (
        ("constant or entirely missing input features", 40 * bad_ratio),
        ("high-cardinality input features", 25 * cardinality_ratio),
        ("input features containing infinite values", 15 * infinite_ratio),
        ("potential numeric outliers", 20 * average_outlier_fraction),
    ):
        if amount:
            explanations["feature_quality"].append(
                f"{label.capitalize()} reduce this category by {amount:.2f} points."
            )

    target = request.target_analysis
    target_missing_fraction = min(
        1.0, target.missing_target_values / max(rows, 1)
    )
    target_deductions = 35 * target_missing_fraction
    if request.problem_type == "classification":
        singleton_class_share = (
            sum(1 for item in target.class_counts if item.count < 2)
            / max(len(target.class_counts), 1)
        )
        imbalance_deduction = min(
            40.0,
            40 * math.log10(max(target.imbalance_ratio or 1.0, 1.0)),
        )
        target_deductions += 25 * singleton_class_share + imbalance_deduction
        if singleton_class_share:
            explanations["target_quality"].append(
                f"Singleton classes reduce this category by "
                f"{25 * singleton_class_share:.2f} points."
            )
        if imbalance_deduction:
            explanations["target_quality"].append(
                f"Class imbalance reduces this category by "
                f"{imbalance_deduction:.2f} points."
            )
    else:
        distribution = target.distribution or {}
        finite_count = max(int(distribution.get("count", 0)), 1)
        target_deductions += min(
            25.0,
            25 * target.non_finite_target_values / max(rows, 1),
        )
        outlier_data = target.potential_outliers_iqr or {}
        if hasattr(outlier_data, "count"):
            outlier_count = outlier_data.count
        else:
            outlier_count = int(outlier_data.get("count", 0))
        target_outlier_deduction = min(40.0, 40 * outlier_count / finite_count)
        target_deductions += target_outlier_deduction
        if target.non_finite_target_values:
            explanations["target_quality"].append(
                f"Non-finite targets reduce this category by "
                f"{min(25.0, 25 * target.non_finite_target_values / max(rows, 1)):.2f} points."
            )
        if target_outlier_deduction:
            explanations["target_quality"].append(
                f"Potential target outliers reduce this category by "
                f"{target_outlier_deduction:.2f} points."
            )
    if target_missing_fraction:
        explanations["target_quality"].append(
            f"Missing target values reduce this category by "
            f"{35 * target_missing_fraction:.2f} points."
        )
    target_score = _bounded_score(target_deductions)

    risk_deductions = {"high": 35.0, "medium": 20.0, "low": 10.0}
    leakage_deduction = min(
        100.0,
        sum(risk_deductions[item.risk_level] for item in request.potential_leakage),
    )
    leakage_score = _bounded_score(leakage_deduction)
    if leakage_deduction:
        explanations["leakage_risk_checks"].append(
            f"Potential leakage findings reduce this category by "
            f"{leakage_deduction:.2f} points; heuristic findings need verification."
        )

    scores = {
        "data_completeness": completeness_score,
        "duplicate_records": duplicate_score,
        "feature_quality": feature_score,
        "target_quality": target_score,
        "leakage_risk_checks": leakage_score,
    }
    category_scores = {
        category: ReadinessCategoryScore(
            score=score,
            weight=_WEIGHTS[category],
            deductions=explanations[category],
        )
        for category, score in scores.items()
    }
    weighted_score = round(
        sum(scores[name] * weight for name, weight in _WEIGHTS.items()), 2
    )
    critical_failures = _critical_failures(request)
    return DatasetReadinessScore(
        score=weighted_score,
        status=_status_for_score(weighted_score, bool(critical_failures)),
        category_scores=category_scores,
        critical_validation_failures=critical_failures,
        critical_override_applied=bool(critical_failures),
        methodology=_METHODOLOGY,
    )
