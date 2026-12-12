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
    "Custom deterministic heuristic, not a scientifically validated measure of "
    "model suitability or expected accuracy. Category scores are bounded to 0–100 "
    "and combined with fixed weights: data completeness 30%, duplicate records 15%, "
    "feature quality 20%, target quality 20%, and leakage risk checks 15%. "
    "Completeness uses missing input-feature cells only; missing targets are scored "
    "under target quality to avoid double counting. Duplicate quality uses the larger "
    "of exact-duplicate and conflicting-identifier affected-row rates, avoiding a "
    "sum that could count the same row twice. Feature quality deducts up to 40 points "
    "for constant/all-missing input columns, 20 for near-constant input columns, and "
    "40 for input columns containing infinities, scaled by the share of input features. "
    "Features containing infinities are assigned to that deduction first so one "
    "feature is not penalized twice in this category. Near-constant means one value "
    "accounts for at least 95% of observed values in a column with at least 20 rows. "
    "High cardinality and IQR outliers are reported but are not automatically treated "
    "as defects. Classification target quality deducts up to 35 points for missing "
    "labels, up to 40 combined points for singleton-class support and imbalance (the "
    "effects are capped together to reduce double counting), and 25 for non-finite "
    "numeric labels. Regression target quality deducts up to 35 points for missing "
    "labels and 25 for non-finite labels; statistical outliers are not assumed invalid. "
    "Leakage checks deduct 35/20/10 per high/medium/low heuristic finding, grouping "
    "multiple findings for one feature at its highest risk level; the deduction is "
    "capped at 100. Critical validation failures override the status, not the numerical "
    "score."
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


def _feature_names(values: set[str], limit: int = 8) -> str:
    names = sorted(values)
    if not names:
        return ""
    shown = ", ".join(names[:limit])
    return shown if len(names) <= limit else f"{shown}, and {len(names) - limit} more"


def calculate_readiness_score(
    request: RecommendationRequest,
) -> DatasetReadinessScore:
    rows = request.dataset.rows
    input_feature_count = max(0, request.dataset.columns_count - 1)
    explanations: dict[str, list[str]] = {key: [] for key in _WEIGHTS}

    missing_feature_cells = sum(
        values.count
        for column, values in request.quality.missing_values.items()
        if column != request.target_column
    )
    feature_cell_count = rows * input_feature_count
    missing_feature_percentage = (
        min(100.0, 100 * missing_feature_cells / feature_cell_count)
        if feature_cell_count
        else 0.0
    )
    completeness_score = _bounded_score(missing_feature_percentage)
    if missing_feature_percentage:
        explanations["data_completeness"].append(
            f"Missing input-feature cells reduce this category by "
            f"{missing_feature_percentage:.2f} points "
            f"({missing_feature_cells}/{feature_cell_count} cells); target missingness "
            "is scored separately."
        )

    duplicate_percentage = request.quality.duplicate_percentage
    conflicting_rows = max(
        (
            int(item.get("affected_rows", 0))
            for item in request.quality.conflicting_duplicate_records
        ),
        default=0,
    )
    conflicting_percentage = min(100.0, 100 * conflicting_rows / max(rows, 1))
    duplicate_deduction = max(duplicate_percentage, conflicting_percentage)
    duplicate_score = _bounded_score(duplicate_deduction)
    if duplicate_percentage:
        explanations["duplicate_records"].append(
            f"Exact duplicate rows reduce this category by "
            f"{duplicate_percentage:.2f} points."
        )
    if conflicting_percentage:
        explanations["duplicate_records"].append(
            f"Conflicting rows sharing an identifier affect {conflicting_rows}/{rows} "
            f"rows ({conflicting_percentage:.2f}%); the category uses the larger of "
            "this rate and the exact-duplicate rate to avoid double counting."
        )

    constant_features = (
        set(request.quality.constant_columns)
        | set(request.quality.entirely_missing_columns)
    ) - {request.target_column}
    infinite_features = {
        column
        for column, count in request.quality.infinite_values.items()
        if count > 0 and column != request.target_column
    }
    near_constant_features = {
        item.column for item in request.quality.near_constant_columns
    } - {request.target_column} - constant_features
    constant_features -= infinite_features
    near_constant_features -= infinite_features
    denominator = max(input_feature_count, 1)
    constant_ratio = min(1.0, len(constant_features) / denominator)
    near_constant_ratio = min(1.0, len(near_constant_features) / denominator)
    infinite_ratio = min(1.0, len(infinite_features) / denominator)
    feature_deductions = (
        40 * constant_ratio + 20 * near_constant_ratio + 40 * infinite_ratio
    )
    feature_score = _bounded_score(feature_deductions)
    for label, amount, names in (
        (
            "constant or entirely missing input features",
            40 * constant_ratio,
            constant_features,
        ),
        ("near-constant input features", 20 * near_constant_ratio, near_constant_features),
        ("input features containing infinities", 40 * infinite_ratio, infinite_features),
    ):
        if amount:
            explanations["feature_quality"].append(
                f"{len(names)}/{input_feature_count} {label} "
                f"({ _feature_names(names) }) reduce this category by {amount:.2f} points."
            )

    target = request.target_analysis
    target_missing_fraction = min(
        1.0, target.missing_target_values / max(rows, 1)
    )
    non_finite_fraction = min(
        1.0, target.non_finite_target_values / max(rows, 1)
    )
    target_deductions = 35 * target_missing_fraction
    if request.problem_type == "classification":
        singleton_class_share = (
            sum(1 for item in target.class_counts if item.count < 2)
            / max(len(target.class_counts), 1)
        )
        singleton_class_deduction = 25 * singleton_class_share
        imbalance_deduction = min(
            40.0,
            40 * math.log10(max(target.imbalance_ratio or 1.0, 1.0)),
        )
        non_finite_deduction = 25 * non_finite_fraction
        class_risk_deduction = min(
            40.0, singleton_class_deduction + imbalance_deduction
        )
        target_deductions += class_risk_deduction + non_finite_deduction
        if singleton_class_deduction or imbalance_deduction:
            explanations["target_quality"].append(
                f"Singleton-class support ({singleton_class_deduction:.2f} raw points) "
                f"and class imbalance ({imbalance_deduction:.2f} raw points) reduce "
                f"this category by {class_risk_deduction:.2f} combined points after "
                "a 40-point cap."
            )
    else:
        non_finite_deduction = 25 * non_finite_fraction
        target_deductions += non_finite_deduction

    if non_finite_deduction:
        explanations["target_quality"].append(
            f"Non-finite target values reduce this category by "
            f"{non_finite_deduction:.2f} points."
        )
    if target_missing_fraction:
        explanations["target_quality"].append(
            f"Missing target values reduce this category by "
            f"{35 * target_missing_fraction:.2f} points."
        )
    target_score = _bounded_score(target_deductions)

    risk_deductions = {"high": 35.0, "medium": 20.0, "low": 10.0}
    highest_risk_by_feature: dict[str, float] = {}
    for item in request.potential_leakage:
        highest_risk_by_feature[item.feature] = max(
            highest_risk_by_feature.get(item.feature, 0.0),
            risk_deductions[item.risk_level],
        )
    leakage_deduction = min(
        100.0,
        sum(highest_risk_by_feature.values()),
    )
    leakage_score = _bounded_score(leakage_deduction)
    if leakage_deduction:
        explanations["leakage_risk_checks"].append(
            f"{len(highest_risk_by_feature)} grouped heuristic feature finding(s) reduce "
            f"this category by {leakage_deduction:.2f} points; names and associations "
            "require human verification and do not prove leakage."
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
