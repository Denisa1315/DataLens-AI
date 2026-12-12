import asyncio
import json
import math
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

from backend.ai.llm import MissingAPIKeyError, create_chat_model
from backend.ai.prompts import RECOMMENDATION_PROMPT
from backend.config import GEMINI_TIMEOUT_SECONDS
from backend.schemas.recommendations import (
    ActionPlanStep,
    DatasetAssessment,
    DatasetRecommendationReport,
    EvaluationStrategy,
    FeatureRecommendation,
    LeakageWarning,
    ModelRecommendation,
    PreprocessingRecommendation,
    RecommendationDiagnostic,
    RecommendationRequest,
)

MAX_SUMMARY_COLUMNS = 40
MAX_SUMMARY_ITEMS = 30
MAX_SUMMARY_TEXT_LENGTH = 160
MAX_SUMMARY_BYTES = 16_000
MAX_CORRECTION_ATTEMPTS = 2

_CLASSIFICATION_ALGORITHMS = {
    "dummyclassifier",
    "logisticregression",
    "decisiontree",
    "decisiontreeclassifier",
    "randomforest",
    "randomforestclassifier",
    "extratrees",
    "extratreesclassifier",
    "gradientboosting",
    "gradientboostingclassifier",
    "histgradientboostingclassifier",
    "svc",
    "supportvectorclassifier",
    "linearsvc",
    "kneighbors",
    "kneighborsclassifier",
    "knearestneighbors",
    "knearestneighborsclassifier",
    "knn",
    "gaussiannaivebayes",
    "naivebayes",
}
_REGRESSION_ALGORITHMS = {
    "dummyregressor",
    "linearregression",
    "ridge",
    "ridgeregression",
    "elasticnet",
    "decisiontree",
    "decisiontreeregressor",
    "randomforest",
    "randomforestregressor",
    "extratrees",
    "extratreesregressor",
    "gradientboosting",
    "gradientboostingregressor",
    "histgradientboostingregressor",
    "svr",
    "supportvectorregressor",
    "kneighbors",
    "kneighborsregressor",
    "knearestneighbors",
    "knearestneighborsregressor",
    "knn",
}
_CLASSIFICATION_METRICS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f1score",
    "rocauc",
    "prauc",
    "averageprecision",
    "balancedaccuracy",
    "logloss",
    "confusionmatrix",
}
_REGRESSION_METRICS = {
    "mae",
    "meanabsoluteerror",
    "rmse",
    "rootmeansquarederror",
    "mse",
    "meansquarederror",
    "r2",
    "r2score",
    "rsquared",
    "medianabsoluteerror",
}
_METRIC_ALIASES = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f1score": "f1score",
    "rocauc": "rocauc",
    "aucroc": "rocauc",
    "areaunderthereceiveroperatingcharacteristiccurve": "rocauc",
    "prauc": "prauc",
    "aucpr": "prauc",
    "averageprecision": "averageprecision",
    "areaundertheprecisionrecallcurve": "prauc",
    "areaunderprecisionrecallcurve": "prauc",
    "balancedaccuracy": "balancedaccuracy",
    "logloss": "logloss",
    "logarithmicloss": "logloss",
    "confusionmatrix": "confusionmatrix",
    "mae": "mae",
    "meanabsoluteerror": "mae",
    "rmse": "rmse",
    "rootmeansquarederror": "rmse",
    "mse": "mse",
    "meansquarederror": "mse",
    "r2": "r2",
    "r2score": "r2",
    "rsquared": "r2",
    "coefficientofdetermination": "r2",
    "medianabsoluteerror": "medianabsoluteerror",
}


class InvalidRecommendationResponseError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: str = "invalid_structured_output",
        diagnostics: list[RecommendationDiagnostic] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.diagnostics = diagnostics or []


class RecommendationServiceError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: str = "failed",
        diagnostics: list[RecommendationDiagnostic] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.diagnostics = diagnostics or []


class RecommendationConsistencyError(ValueError):
    def __init__(self, diagnostics: list[RecommendationDiagnostic]) -> None:
        self.diagnostics = diagnostics
        detail = "; ".join(
            f"{item.field} [{item.rule}]: {item.reason}" for item in diagnostics
        )
        super().__init__(detail)


@dataclass(frozen=True)
class RecommendationGenerationResult:
    report: DatasetRecommendationReport
    status: str
    message: str
    diagnostics: list[RecommendationDiagnostic]
    unavailable_sections: list[str]
    attempts: int


def _short_text(value: Any, limit: int = MAX_SUMMARY_TEXT_LENGTH) -> str:
    return str(value)[:limit]


def _summary_scalar(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        return _short_text(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _short_text(value)


def prepare_statistical_summary(request: RecommendationRequest) -> dict:
    dataset = request.dataset
    quality = request.quality
    target = request.target_analysis
    features = request.feature_analysis

    columns = dataset.columns[:MAX_SUMMARY_COLUMNS]
    summary = {
        "dataset_dimensions": {
            "rows": dataset.rows,
            "columns": dataset.columns_count,
            "columns_omitted": max(0, dataset.columns_count - len(columns)),
        },
        "columns": [
            {
                "name": _short_text(name),
                "data_type": _short_text(dataset.column_types.get(name, "unknown"), 40),
                "semantic_type": _short_text(
                    dataset.semantic_feature_types.get(name, {}).get(
                        "semantic_type", "unknown"
                    ),
                    40,
                ),
                "inference_confidence": dataset.semantic_feature_types.get(
                    name, {}
                ).get("inference_confidence", "unknown"),
                "inference_evidence": [
                    _short_text(value, 100)
                    for value in dataset.semantic_feature_types.get(name, {}).get(
                        "inference_evidence", []
                    )[:2]
                ],
            }
            for name in columns
        ],
        "unique_value_counts": {
            _short_text(name): count
            for name, count in list(dataset.unique_value_counts.items())[
                :MAX_SUMMARY_COLUMNS
            ]
        },
        "problem_type": request.problem_type,
        "target_column": _short_text(request.target_column),
        "quality": {
            "overall_missing_cell_percentage": quality.overall_missing_cell_percentage,
            "missing_values": {
                _short_text(name): values.model_dump()
                for name, values in list(quality.missing_values.items())[
                    :MAX_SUMMARY_COLUMNS
                ]
            },
            "duplicate_rows": quality.duplicate_rows,
            "duplicate_percentage": quality.duplicate_percentage,
            "constant_columns": [
                _short_text(name)
                for name in quality.constant_columns[:MAX_SUMMARY_COLUMNS]
            ],
            "entirely_missing_columns": [
                _short_text(name)
                for name in quality.entirely_missing_columns[:MAX_SUMMARY_COLUMNS]
            ],
            "near_constant_features": [
                {
                    "column": _short_text(item.column),
                    "dominant_percentage": item.dominant_percentage,
                }
                for item in quality.near_constant_columns[:MAX_SUMMARY_ITEMS]
            ],
            "conflicting_duplicate_records": [
                {
                    "column": _short_text(item.get("column", "")),
                    "conflicting_groups": item.get("conflicting_groups", 0),
                    "affected_rows": item.get("affected_rows", 0),
                }
                for item in quality.conflicting_duplicate_records[:MAX_SUMMARY_ITEMS]
            ],
            "high_cardinality_features": [
                {
                    "column": _short_text(item.column),
                    "unique_count": item.unique_count,
                    "unique_percentage": item.unique_percentage,
                }
                for item in quality.high_cardinality_categorical_columns[
                    :MAX_SUMMARY_ITEMS
                ]
            ],
            "identifier_like_features": [
                {
                    "column": _short_text(item.column),
                    "unique_count": item.unique_count,
                    "unique_ratio": item.unique_ratio,
                    "evidence": [
                        _short_text(value, 120) for value in item.evidence[:5]
                    ],
                    "inference_confidence": item.inference_confidence,
                }
                for item in quality.identifier_columns[:MAX_SUMMARY_ITEMS]
            ],
            "infinite_values": dict(
                (_short_text(name), count)
                for name, count in list(quality.infinite_values.items())[
                    :MAX_SUMMARY_COLUMNS
                ]
            ),
            "outliers_iqr": {
                _short_text(name): item.model_dump()
                for name, item in list(quality.potential_outliers_iqr.items())[
                    :MAX_SUMMARY_COLUMNS
                ]
            },
        },
        "target_distribution": {
            "missing_target_values": target.missing_target_values,
            "non_finite_target_values": target.non_finite_target_values,
            "class_counts": [
                {
                    "class": _short_text(item.class_label, 80),
                    "count": item.count,
                    "percentage": item.percentage,
                }
                for item in target.class_counts[:MAX_SUMMARY_ITEMS]
            ],
            "imbalance_ratio": target.imbalance_ratio,
            "regression_distribution": (
                {
                    key: _summary_scalar(value)
                    for key, value in target.distribution.items()
                    if key
                    in {
                        "count",
                        "mean",
                        "median",
                        "standard_deviation",
                        "skewness",
                        "minimum",
                        "maximum",
                    }
                }
                if target.distribution
                else None
            ),
            "warnings": [
                _short_text(message, 300) for message in target.warnings[:10]
            ],
        },
        "feature_relevance": [
            {
                "feature": _short_text(item.feature),
                "mutual_information_score": item.score,
            }
            for item in features.mutual_information[:MAX_SUMMARY_ITEMS]
        ],
        "highly_correlated_features": [
            {
                "feature_1": _short_text(item.feature_1),
                "feature_2": _short_text(item.feature_2),
                "correlation": item.correlation,
            }
            for item in features.highly_correlated_feature_pairs[:MAX_SUMMARY_ITEMS]
        ],
        "features_excluded_as_constant_or_unusable": [
            _short_text(name)
            for name in features.constant_or_unusable_features_excluded[
                :MAX_SUMMARY_COLUMNS
            ]
        ],
        "feature_analysis_limits": {
            "mutual_information_rows_sampled": features.mutual_information_rows_sampled,
            "mutual_information_sampled_rows": features.mutual_information_sampled_rows,
            "mutual_information_features_omitted_count": len(
                features.mutual_information_features_omitted
            ),
            "mutual_information_omitted_examples": [
                _short_text(name)
                for name in features.mutual_information_features_omitted[
                    :10
                ]
            ],
            "correlation_features_omitted_count": len(
                features.correlation_features_omitted
            ),
            "correlation_omitted_examples": [
                _short_text(name)
                for name in features.correlation_features_omitted[
                    :10
                ]
            ],
        },
        "potential_leakage_warnings": [
            {
                "feature": _short_text(item.feature),
                "reason": _short_text(item.reason, 300),
                "risk_level": item.risk_level,
                "finding_type": _short_text(item.finding_type, 80),
                "evidence": [
                    _short_text(value, 160) for value in item.evidence[:5]
                ],
                "uncertainty": _short_text(item.uncertainty, 300),
                "verification_steps": [
                    _short_text(value, 200) for value in item.verification_steps[:5]
                ],
                "heuristic_only": True,
            }
            for item in request.potential_leakage[:MAX_SUMMARY_ITEMS]
        ],
        "critical_validation_failures": [
            _short_text(message, 300)
            for message in request.critical_validation_failures
        ],
    }
    trim_targets = [
        ("columns", summary["columns"]),
        ("unique_value_counts", summary["unique_value_counts"]),
        ("missing_values", summary["quality"]["missing_values"]),
        ("constant_columns", summary["quality"]["constant_columns"]),
        ("entirely_missing_columns", summary["quality"]["entirely_missing_columns"]),
        ("near_constant_features", summary["quality"]["near_constant_features"]),
        (
            "conflicting_duplicate_records",
            summary["quality"]["conflicting_duplicate_records"],
        ),
        ("high_cardinality_features", summary["quality"]["high_cardinality_features"]),
        ("identifier_like_features", summary["quality"]["identifier_like_features"]),
        ("infinite_values", summary["quality"]["infinite_values"]),
        ("outliers_iqr", summary["quality"]["outliers_iqr"]),
        ("class_counts", summary["target_distribution"]["class_counts"]),
        ("target_warnings", summary["target_distribution"]["warnings"]),
        ("feature_relevance", summary["feature_relevance"]),
        ("highly_correlated_features", summary["highly_correlated_features"]),
        (
            "mutual_information_omitted_examples",
            summary["feature_analysis_limits"]["mutual_information_omitted_examples"],
        ),
        (
            "correlation_omitted_examples",
            summary["feature_analysis_limits"]["correlation_omitted_examples"],
        ),
        (
            "features_excluded_as_constant_or_unusable",
            summary["features_excluded_as_constant_or_unusable"],
        ),
        ("potential_leakage_warnings", summary["potential_leakage_warnings"]),
        ("critical_validation_failures", summary["critical_validation_failures"]),
    ]
    omitted: dict[str, int] = {}
    while True:
        encoded = json.dumps(summary, ensure_ascii=True, allow_nan=False)
        if len(encoded.encode("utf-8")) <= MAX_SUMMARY_BYTES:
            break
        trimmed = False
        for name, values in trim_targets:
            if not values:
                continue
            if isinstance(values, dict):
                values.popitem()
            else:
                values.pop()
            omitted[name] = omitted.get(name, 0) + 1
            if name == "columns":
                summary["dataset_dimensions"]["columns_omitted"] += 1
            summary["truncated_items"] = omitted.copy()
            trimmed = True
        if not trimmed:
            raise ValueError("The statistical summary exceeds the safe prompt size limit.")
    return summary


def create_recommendation_chain():
    return RECOMMENDATION_PROMPT | create_chat_model().with_structured_output(
        DatasetRecommendationReport
    )


async def generate_recommendations_detailed(
    request: RecommendationRequest,
) -> RecommendationGenerationResult:
    summary = prepare_statistical_summary(request)
    payload = json.dumps(summary, ensure_ascii=True, allow_nan=False)
    try:
        chain = create_recommendation_chain()
    except MissingAPIKeyError:
        raise
    except Exception as error:
        status = _provider_error_status(error)
        raise RecommendationServiceError(
            _provider_error_message(status),
            status=status,
            diagnostics=[
                _diagnostic(
                    f"provider_{status}",
                    "recommendations",
                    _provider_error_message(status),
                    1,
                )
            ],
        ) from error

    diagnostics: list[RecommendationDiagnostic] = []
    feedback = ""
    last_report: DatasetRecommendationReport | None = None
    last_consistency_error: RecommendationConsistencyError | None = None
    last_parse_error: Exception | None = None

    for attempt in range(1, MAX_CORRECTION_ATTEMPTS + 2):
        try:
            result = await asyncio.wait_for(
                chain.ainvoke(
                    {
                        "problem_type": request.problem_type,
                        "summary_json": payload,
                        "validation_feedback": feedback,
                    }
                ),
                timeout=GEMINI_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as error:
            if attempt > 1:
                raise RecommendationServiceError(
                    "Gemini timed out while correcting an invalid recommendation. "
                    "Statistical analysis and readiness scoring are still available.",
                    status="correction_failed",
                    diagnostics=diagnostics + [
                        _diagnostic(
                            "correction_timeout",
                            "recommendations",
                            "Gemini timed out during a correction attempt.",
                            attempt,
                        )
                    ],
                ) from error
            raise RecommendationServiceError(
                _provider_error_message("timeout"),
                status="timeout",
                diagnostics=[
                    _diagnostic(
                        "provider_timeout",
                        "recommendations",
                        _provider_error_message("timeout"),
                        attempt,
                    )
                ],
            ) from error
        except (ValidationError, OutputParserException, json.JSONDecodeError) as error:
            last_parse_error = error
            issue = _structured_output_diagnostics(error, attempt)
            diagnostics.extend(issue)
            if attempt <= MAX_CORRECTION_ATTEMPTS:
                feedback = _format_validation_feedback(issue)
                continue
            raise InvalidRecommendationResponseError(
                "Gemini did not return a valid structured recommendation after "
                f"{MAX_CORRECTION_ATTEMPTS} correction attempts.",
                status="invalid_structured_output",
                diagnostics=diagnostics,
            ) from error
        except Exception as error:
            status = _provider_error_status(error)
            if attempt > 1:
                raise RecommendationServiceError(
                    "Gemini could not complete a recommendation correction. "
                    "Statistical analysis and readiness scoring are still available.",
                    status="correction_failed",
                    diagnostics=diagnostics + [
                        _diagnostic(
                            f"correction_{status}",
                            "recommendations",
                            _provider_error_message(status),
                            attempt,
                        )
                    ],
                ) from error
            raise RecommendationServiceError(
                _provider_error_message(status),
                status=status,
                diagnostics=[
                    _diagnostic(
                        f"provider_{status}",
                        "recommendations",
                        _provider_error_message(status),
                        attempt,
                    )
                ],
            ) from error

        try:
            report = (
                result
                if isinstance(result, DatasetRecommendationReport)
                else DatasetRecommendationReport.model_validate(result)
            )
        except (ValidationError, TypeError, ValueError, OutputParserException) as error:
            last_parse_error = error
            issue = _structured_output_diagnostics(error, attempt)
            diagnostics.extend(issue)
            if attempt <= MAX_CORRECTION_ATTEMPTS:
                feedback = _format_validation_feedback(issue)
                continue
            recovered = _recover_structured_sections(result, attempt)
            if recovered is not None:
                report, unavailable_sections, schema_diagnostics = recovered
                diagnostics.extend(schema_diagnostics)
                report, normalized = _canonicalize_leakage_metadata(report, request)
                diagnostics.extend(normalized)
                try:
                    _validate_recommendation_consistency(report, request)
                except RecommendationConsistencyError as consistency_error:
                    diagnostics.extend(
                        item.model_copy(update={"attempt": attempt})
                        for item in consistency_error.diagnostics
                    )
                    partial = _recover_valid_sections(
                        report, request, consistency_error.diagnostics
                    )
                    if partial is not None:
                        report, consistency_sections = partial
                        unavailable_sections = sorted(
                            set(unavailable_sections) | set(consistency_sections)
                        )
                    else:
                        recovered = None
                if recovered is not None:
                    return RecommendationGenerationResult(
                        report=report,
                        status="partial",
                        message=(
                            "Some structured recommendation items were invalid after "
                            "two correction attempts. Invalid sections were omitted; "
                            "the remaining content passed validation."
                        ),
                        diagnostics=diagnostics,
                        unavailable_sections=unavailable_sections,
                        attempts=attempt,
                    )
            raise InvalidRecommendationResponseError(
                "Gemini did not return a valid structured recommendation after "
                f"{MAX_CORRECTION_ATTEMPTS} correction attempts.",
                status="invalid_structured_output",
                diagnostics=diagnostics,
            ) from error

        report, normalized = _canonicalize_leakage_metadata(report, request)
        diagnostics.extend(normalized)
        try:
            _validate_recommendation_consistency(report, request)
        except RecommendationConsistencyError as error:
            last_report = report
            last_consistency_error = error
            attempt_diagnostics = [
                item.model_copy(update={"attempt": attempt})
                for item in error.diagnostics
            ]
            diagnostics.extend(attempt_diagnostics)
            if attempt <= MAX_CORRECTION_ATTEMPTS:
                feedback = _format_validation_feedback(attempt_diagnostics)
                continue

            partial = _recover_valid_sections(
                report, request, error.diagnostics
            )
            if partial is not None:
                partial_report, unavailable_sections = partial
                return RecommendationGenerationResult(
                    report=partial_report,
                    status="partial",
                    message=(
                        "Some recommendation sections remained invalid after two "
                        "correction attempts. The unavailable sections were omitted; "
                        "the remaining sections passed validation."
                    ),
                    diagnostics=diagnostics,
                    unavailable_sections=unavailable_sections,
                    attempts=attempt,
                )
            raise InvalidRecommendationResponseError(
                "Gemini recommendations remained statistically inconsistent after "
                f"{MAX_CORRECTION_ATTEMPTS} correction attempts.",
                status="statistical_consistency_violation",
                diagnostics=diagnostics,
            )

        return RecommendationGenerationResult(
            report=report,
            status="available",
            message=(
                "Structured Gemini recommendations are available."
                if attempt == 1
                else f"Recommendations passed validation after {attempt - 1} correction attempt(s)."
            ),
            diagnostics=diagnostics,
            unavailable_sections=[],
            attempts=attempt,
        )

    if last_parse_error is not None:
        raise InvalidRecommendationResponseError(
            "Gemini did not return a valid structured recommendation after correction.",
            status="invalid_structured_output",
            diagnostics=diagnostics,
        ) from last_parse_error
    if last_report is not None and last_consistency_error is not None:
        raise InvalidRecommendationResponseError(
            "Gemini recommendations remained statistically inconsistent after correction.",
            status="statistical_consistency_violation",
            diagnostics=diagnostics,
        )
    raise RecommendationServiceError(
        "Gemini recommendation generation ended without a validated response.",
        status="failed",
    )


async def generate_recommendations(
    request: RecommendationRequest,
) -> DatasetRecommendationReport:
    """Compatibility wrapper for callers that only need the validated report."""
    return (await generate_recommendations_detailed(request)).report


def _normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _resolve_algorithm(value: str, allowed: set[str]) -> str | None:
    normalized = _normalized_name(value)
    if normalized in allowed:
        return normalized
    modifiers = (
        "baseline",
        "candidate",
        "model",
        "l1",
        "l2",
        "l1regularized",
        "l2regularized",
        "regularized",
    )
    for modifier in modifiers:
        if normalized.endswith(modifier):
            candidate = normalized[: -len(modifier)]
            if candidate in allowed:
                return candidate
    return None


def _canonical_metric(value: str) -> str | None:
    text = value.lower()
    text = re.sub(
        r"\b(macro|micro|weighted|binary|multiclass)\s*[- ]?"
        r"(average|averaged|avg)?\b",
        " ",
        text,
    )
    normalized = _normalized_name(text)
    if normalized in _METRIC_ALIASES:
        return _METRIC_ALIASES[normalized]
    qualifiers = (
        "minorityclass",
        "positiveclass",
        "onevsrest",
        "ovr",
        "ovo",
        "score",
        "metric",
    )
    for alias, canonical in sorted(
        _METRIC_ALIASES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if normalized.startswith(alias) and normalized[len(alias) :] in qualifiers:
            return canonical
    return None


def _diagnostic(
    rule: str,
    field: str,
    reason: str,
    attempt: int | None = None,
) -> RecommendationDiagnostic:
    return RecommendationDiagnostic(
        rule=rule,
        field=field,
        reason=reason,
        attempt=attempt,
    )


def _collect_consistency_violations(
    report: DatasetRecommendationReport,
    request: RecommendationRequest,
) -> list[RecommendationDiagnostic]:
    violations: list[RecommendationDiagnostic] = []
    input_features = set(request.dataset.columns) - {request.target_column}
    for index, item in enumerate(report.feature_recommendations):
        if item.feature is not None and item.feature not in input_features:
            violations.append(
                _diagnostic(
                    "unknown_feature",
                    f"feature_recommendations[{index}].feature",
                    "The feature is not an input column in the statistical summary.",
                )
            )

    categorical = {
        name
        for name, info in request.dataset.semantic_feature_types.items()
        if info.get("semantic_type") in {"binary", "categorical", "ordinal"}
        or (
            info.get("semantic_type") == "discrete"
            and not info.get("is_quantitative", False)
        )
    }

    def validate_status(status: str, condition: str | None, field: str) -> None:
        if status == "conditional" and not (condition and condition.strip()):
            violations.append(
                _diagnostic(
                    "missing_condition",
                    f"{field}.condition",
                    "Conditional advice must state the condition that would make it appropriate.",
                )
            )

    for index, item in enumerate(report.preprocessing_recommendations):
        field = f"preprocessing_recommendations[{index}]"
        validate_status(item.status, item.condition, field)
        unknown = set(item.affected_features) - input_features
        if unknown:
            violations.append(
                _diagnostic(
                    "unknown_affected_feature",
                    f"{field}.affected_features",
                    "Affected features must be present in the supplied dataset summary.",
                )
            )
        if item.action == "class_rebalancing" and item.status == "required":
            violations.append(
                _diagnostic(
                    "mandatory_rebalancing",
                    f"{field}.status",
                    "Class rebalancing must be presented as optional or conditional, not as an automatic requirement.",
                )
            )
        if item.action in {"clipping", "winsorization"} and (
            categorical.intersection(item.affected_features)
        ):
            violations.append(
                _diagnostic(
                    "categorical_outlier_treatment",
                    f"{field}.affected_features",
                    "Clipping and winsorization are not appropriate for binary, categorical, ordinal, or ambiguous encoded features.",
                )
            )

    for index, item in enumerate(report.feature_recommendations):
        field = f"feature_recommendations[{index}]"
        validate_status(item.status, item.condition, field)
        if (
            item.feature in categorical
            and item.action in {"clipping", "winsorization"}
        ):
            violations.append(
                _diagnostic(
                    "categorical_outlier_treatment",
                    f"{field}.action",
                    "Clipping and winsorization are not appropriate for this inferred categorical feature.",
                )
            )

    supplied_warnings = {item.feature for item in request.potential_leakage}
    for index, item in enumerate(report.leakage_assessment):
        if item.feature not in supplied_warnings:
            violations.append(
                _diagnostic(
                    "ungrounded_leakage_finding",
                    f"leakage_assessment[{index}].feature",
                    "The feature has no corresponding heuristic warning in the statistical summary.",
                )
            )

    allowed_algorithms = (
        _CLASSIFICATION_ALGORITHMS
        if request.problem_type == "classification"
        else _REGRESSION_ALGORITHMS
    )
    model_names = [
        _resolve_algorithm(item.algorithm_name, allowed_algorithms)
        for item in report.model_recommendations
    ]
    for index, model_name in enumerate(model_names):
        if model_name is None:
            violations.append(
                _diagnostic(
                    "unsupported_algorithm",
                    f"model_recommendations[{index}].algorithm_name",
                    f"The candidate is not a supported {request.problem_type} estimator.",
                )
            )
    if len(report.model_recommendations) != 3:
        violations.append(
            _diagnostic(
                "candidate_count",
                "model_recommendations",
                "Exactly three distinct supported candidate algorithms are required.",
            )
        )
    resolved_names = [name for name in model_names if name is not None]
    if len(resolved_names) != len(set(resolved_names)):
        violations.append(
            _diagnostic(
                "duplicate_algorithm",
                "model_recommendations",
                "Candidate algorithms must be distinct.",
            )
        )

    baseline_names = (
        {"dummyclassifier", "logisticregression"}
        if request.problem_type == "classification"
        else {"dummyregressor", "linearregression"}
    )
    if not baseline_names.intersection(resolved_names):
        violations.append(
            _diagnostic(
                "missing_baseline",
                "model_recommendations",
                "Include a simple task-compatible baseline candidate.",
            )
        )

    allowed_metrics = (
        _CLASSIFICATION_METRICS
        if request.problem_type == "classification"
        else _REGRESSION_METRICS
    )
    canonical_metrics = [
        _canonical_metric(value) for value in report.evaluation_strategy.metrics
    ]
    for index, metric in enumerate(canonical_metrics):
        if metric is None or metric not in allowed_metrics:
            violations.append(
                _diagnostic(
                    "task_metric",
                    f"evaluation_strategy.metrics[{index}]",
                    f"The metric is not a recognized metric for {request.problem_type}.",
                )
            )
    if not report.evaluation_strategy.metrics:
        violations.append(
            _diagnostic(
                "missing_metrics",
                "evaluation_strategy.metrics",
                "At least one task-appropriate evaluation metric is required.",
            )
        )

    tree_algorithms = {
        "decisiontree",
        "decisiontreeclassifier",
        "decisiontreeregressor",
        "randomforest",
        "randomforestclassifier",
        "randomforestregressor",
        "extratrees",
        "extratreesclassifier",
        "extratreesregressor",
        "gradientboosting",
        "gradientboostingclassifier",
        "gradientboostingregressor",
        "histgradientboostingclassifier",
        "histgradientboostingregressor",
    }
    for index, (model, model_name) in enumerate(
        zip(report.model_recommendations, model_names, strict=True)
    ):
        if model_name in tree_algorithms and (
            "scaling" in model.required_preprocessing_actions
        ):
            violations.append(
                _diagnostic(
                    "tree_scaling_required",
                    f"model_recommendations[{index}].required_preprocessing",
                    "Tree-based estimators do not require numerical feature scaling.",
                )
            )
    return violations




def _canonicalize_leakage_metadata(
    report: DatasetRecommendationReport,
    request: RecommendationRequest,
) -> tuple[DatasetRecommendationReport, list[RecommendationDiagnostic]]:
    source = {item.feature: item for item in request.potential_leakage}
    diagnostics: list[RecommendationDiagnostic] = []
    canonical_warnings = []
    for index, item in enumerate(report.leakage_assessment):
        finding = source.get(item.feature)
        if finding is None:
            canonical_warnings.append(item)
            continue
        if (
            item.risk_level != finding.risk_level
            or item.finding_type != finding.finding_type
            or item.evidence != finding.evidence
            or item.uncertainty != finding.uncertainty
        ):
            diagnostics.append(
                _diagnostic(
                    "source_metadata_canonicalized",
                    f"leakage_assessment[{index}]",
                    "Risk, finding type, evidence, and uncertainty were taken from the deterministic heuristic; the AI interpretation was retained.",
                )
            )
        canonical_warnings.append(
            item.model_copy(
                update={
                    "risk_level": finding.risk_level,
                    "finding_type": finding.finding_type,
                    "evidence": finding.evidence,
                    "uncertainty": finding.uncertainty,
                    "verification_steps": finding.verification_steps
                    or item.verification_steps,
                }
            )
        )
    return (
        report.model_copy(update={"leakage_assessment": canonical_warnings}),
        diagnostics,
    )


def _recover_valid_sections(
    report: DatasetRecommendationReport,
    request: RecommendationRequest,
    violations: list[RecommendationDiagnostic],
) -> tuple[DatasetRecommendationReport, list[str]] | None:
    data = report.model_dump()
    unavailable: set[str] = set()
    removals: dict[str, set[int]] = {
        "preprocessing_recommendations": set(),
        "feature_recommendations": set(),
        "leakage_assessment": set(),
    }
    wipe_models = False
    wipe_metrics = False

    for issue in violations:
        path = issue.field
        match = re.match(r"^(preprocessing_recommendations|feature_recommendations|leakage_assessment)\[(\d+)\]", path)
        if match:
            section, index = match.group(1), int(match.group(2))
            removals[section].add(index)
            unavailable.add(section)
        elif path.startswith("model_recommendations"):
            wipe_models = True
            unavailable.add("model_recommendations")
        elif path.startswith("evaluation_strategy"):
            wipe_metrics = True
            unavailable.add("evaluation_strategy")
        else:
            return None

    for section, indexes in removals.items():
        data[section] = [
            item for index, item in enumerate(data[section]) if index not in indexes
        ]
    if wipe_models:
        data["model_recommendations"] = []
    if wipe_metrics:
        data["evaluation_strategy"]["metrics"] = []

    try:
        recovered = DatasetRecommendationReport.model_validate(data)
    except ValidationError:
        return None
    remaining = _collect_consistency_violations(recovered, request)
    if any(
        not any(issue.field.startswith(section) for section in unavailable)
        for issue in remaining
    ):
        return None
    return recovered, sorted(unavailable)


def _recover_structured_sections(
    result: Any,
    attempt: int,
) -> tuple[DatasetRecommendationReport, list[str], list[RecommendationDiagnostic]] | None:
    if not isinstance(result, dict):
        return None
    try:
        assessment = DatasetAssessment.model_validate(result.get("dataset_assessment"))
    except (ValidationError, TypeError, ValueError):
        return None

    raw_evaluation = result.get("evaluation_strategy")
    if not isinstance(raw_evaluation, dict):
        return None
    data = dict(result)
    unavailable: set[str] = set()
    diagnostics: list[RecommendationDiagnostic] = []
    metrics = raw_evaluation.get("metrics")
    if not isinstance(metrics, list) or not all(
        isinstance(item, str) for item in metrics
    ):
        raw_evaluation = {**raw_evaluation, "metrics": []}
        unavailable.add("evaluation_strategy")
        diagnostics.append(
            _diagnostic(
                "structured_output_schema",
                "evaluation_strategy.metrics",
                "The metrics list was invalid and has been omitted.",
                attempt,
            )
        )
    try:
        evaluation = EvaluationStrategy.model_validate(raw_evaluation)
    except (ValidationError, TypeError, ValueError):
        return None

    section_models = {
        "preprocessing_recommendations": PreprocessingRecommendation,
        "feature_recommendations": FeatureRecommendation,
        "leakage_assessment": LeakageWarning,
        "action_plan": ActionPlanStep,
    }
    for section, model_class in section_models.items():
        raw_items = result.get(section)
        if not isinstance(raw_items, list):
            data[section] = []
            unavailable.add(section)
            diagnostics.append(
                _diagnostic(
                    "structured_output_schema",
                    section,
                    "The section was not a list and has been omitted.",
                    attempt,
                )
            )
            continue
        valid_items = []
        for index, raw_item in enumerate(raw_items):
            try:
                valid_items.append(model_class.model_validate(raw_item).model_dump())
            except (ValidationError, TypeError, ValueError) as error:
                unavailable.add(section)
                item_diagnostics = _structured_output_diagnostics(error, attempt)
                diagnostics.extend(
                    item.model_copy(
                        update={"field": f"{section}[{index}].{item.field}"}
                    )
                    for item in item_diagnostics
                )
        data[section] = valid_items

    raw_models = result.get("model_recommendations")
    if not isinstance(raw_models, list) or len(raw_models) != 3:
        data["model_recommendations"] = []
        unavailable.add("model_recommendations")
        diagnostics.append(
            _diagnostic(
                "candidate_count",
                "model_recommendations",
                "Exactly three structured candidates are required; the invalid model section has been omitted.",
                attempt,
            )
        )
    else:
        valid_models = []
        for index, raw_model in enumerate(raw_models):
            try:
                valid_models.append(
                    ModelRecommendation.model_validate(raw_model).model_dump()
                )
            except (ValidationError, TypeError, ValueError) as error:
                unavailable.add("model_recommendations")
                item_diagnostics = _structured_output_diagnostics(error, attempt)
                diagnostics.extend(
                    item.model_copy(
                        update={
                            "field": f"model_recommendations[{index}].{item.field}"
                        }
                    )
                    for item in item_diagnostics
                )
        data["model_recommendations"] = (
            valid_models if len(valid_models) == 3 else []
        )
        if len(valid_models) != 3:
            unavailable.add("model_recommendations")

    data["dataset_assessment"] = assessment.model_dump()
    data["evaluation_strategy"] = evaluation.model_dump()
    try:
        report = DatasetRecommendationReport.model_validate(data)
    except (ValidationError, TypeError, ValueError):
        return None
    if not report.action_plan:
        unavailable.add("action_plan")
    return report, sorted(unavailable), diagnostics


def _structured_output_diagnostics(
    error: Exception, attempt: int
) -> list[RecommendationDiagnostic]:
    if isinstance(error, ValidationError):
        details = error.errors(include_input=False)[:8]
        if details:
            known_fields = {
                "dataset_assessment",
                "overall_quality",
                "major_strengths",
                "major_limitations",
                "critical_issues",
                "uncertainty",
                "preprocessing_recommendations",
                "area",
                "action",
                "status",
                "affected_features",
                "condition",
                "recommendation",
                "rationale",
                "feature_recommendations",
                "feature",
                "leakage_assessment",
                "risk_level",
                "finding_type",
                "evidence",
                "interpretation",
                "verification_steps",
                "model_recommendations",
                "algorithm_name",
                "reason",
                "advantages",
                "limitations",
                "required_preprocessing",
                "required_preprocessing_actions",
                "evaluation_strategy",
                "metrics",
                "data_split",
                "validation_strategy",
                "considerations",
                "action_plan",
                "priority",
            }
            return [
                _diagnostic(
                    "structured_output_schema",
                    _safe_validation_path(item.get("loc", ()), known_fields),
                    _safe_validation_reason(item.get("type", "")),
                    attempt,
                )
                for item in details
            ]
    return [
        _diagnostic(
            "structured_output_schema",
            "recommendations",
            "The provider response could not be parsed into the required structured schema.",
            attempt,
        )
    ]


def _safe_validation_reason(error_type: str) -> str:
    reasons = {
        "missing": "A required structured field was omitted.",
        "literal_error": "The value is not one of the supported structured options.",
        "list_type": "The field must be a list of structured items.",
        "string_type": "The field must be text.",
        "string_too_short": "The field must contain a non-empty value.",
        "string_too_long": "The field exceeds its allowed length.",
        "too_short": "The list contains fewer items than the schema allows.",
        "too_long": "The list contains more items than the schema allows.",
    }
    return reasons.get(
        error_type,
        "The generated field does not match the required structured schema.",
    )


def _safe_validation_path(location: tuple[Any, ...], known_fields: set[str]) -> str:
    parts: list[str] = []
    for part in location:
        if isinstance(part, int):
            parts.append(f"[{part}]")
        elif isinstance(part, str) and part in known_fields:
            if parts:
                parts.append(".")
            parts.append(part)
        else:
            return "recommendations"
    return "".join(parts) or "recommendations"


def _format_validation_feedback(
    diagnostics: list[RecommendationDiagnostic],
) -> str:
    return json.dumps(
        [
            {"rule": item.rule, "field": item.field, "reason": item.reason}
            for item in diagnostics[:12]
        ],
        ensure_ascii=True,
    )


def _provider_error_status(error: Exception) -> str:
    error_name = type(error).__name__.lower()
    response = getattr(error, "response", None)
    status_code = getattr(error, "status_code", None) or getattr(
        response, "status_code", None
    )
    if status_code == 429 or "ratelimit" in error_name or "resourceexhausted" in error_name:
        return "rate_limited"
    if (
        status_code in {408, 504}
        or isinstance(error, (asyncio.TimeoutError, TimeoutError))
        or "timeout" in error_name
        or "deadlineexceeded" in error_name
    ):
        return "timeout"
    if (
        status_code in {502, 503}
        or "connection" in error_name
        or "network" in error_name
        or "unavailable" in error_name
    ):
        return "connection_error"
    return "failed"


def _provider_error_message(status: str) -> str:
    messages = {
        "rate_limited": "Gemini rate limit or quota reached. Wait before retrying; statistical analysis and readiness scoring remain available.",
        "timeout": "Gemini recommendation request timed out. Retry later; statistical analysis and readiness scoring remain available.",
        "connection_error": "Could not connect to Gemini. Check network connectivity; statistical analysis and readiness scoring remain available.",
    }
    return messages.get(
        status,
        "Gemini recommendation generation failed. Check provider availability and model configuration; statistical analysis and readiness scoring remain available.",
    )


def _validate_recommendation_consistency(
    report: DatasetRecommendationReport,
    request: RecommendationRequest,
) -> None:
    violations = _collect_consistency_violations(report, request)
    if violations:
        raise RecommendationConsistencyError(violations)
