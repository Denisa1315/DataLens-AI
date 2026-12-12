import asyncio
import json
import math
from typing import Any

from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

from backend.ai.llm import MissingAPIKeyError, create_chat_model
from backend.ai.prompts import RECOMMENDATION_PROMPT
from backend.config import GEMINI_TIMEOUT_SECONDS
from backend.schemas.recommendations import (
    DatasetRecommendationReport,
    RecommendationRequest,
)

MAX_SUMMARY_COLUMNS = 40
MAX_SUMMARY_ITEMS = 30
MAX_SUMMARY_TEXT_LENGTH = 160
MAX_SUMMARY_BYTES = 16_000


class InvalidRecommendationResponseError(Exception):
    pass


class RecommendationServiceError(Exception):
    pass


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
                "role": (
                    "numerical"
                    if name in dataset.numerical_columns
                    else "categorical"
                    if name in dataset.categorical_columns
                    else "unknown"
                ),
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
        "potential_leakage_warnings": [
            {
                "feature": _short_text(item.feature),
                "reason": _short_text(item.reason, 300),
                "risk_level": item.risk_level,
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
        ("high_cardinality_features", summary["quality"]["high_cardinality_features"]),
        ("identifier_like_features", summary["quality"]["identifier_like_features"]),
        ("infinite_values", summary["quality"]["infinite_values"]),
        ("outliers_iqr", summary["quality"]["outliers_iqr"]),
        ("class_counts", summary["target_distribution"]["class_counts"]),
        ("target_warnings", summary["target_distribution"]["warnings"]),
        ("feature_relevance", summary["feature_relevance"]),
        ("highly_correlated_features", summary["highly_correlated_features"]),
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


async def generate_recommendations(
    request: RecommendationRequest,
) -> DatasetRecommendationReport:
    summary = prepare_statistical_summary(request)
    payload = json.dumps(summary, ensure_ascii=True, allow_nan=False)
    try:
        chain = create_recommendation_chain()
        result = await asyncio.wait_for(
            chain.ainvoke(
                {
                    "problem_type": request.problem_type,
                    "summary_json": payload,
                }
            ),
            timeout=GEMINI_TIMEOUT_SECONDS,
        )
    except MissingAPIKeyError:
        raise
    except (ValidationError, OutputParserException, json.JSONDecodeError) as error:
        raise InvalidRecommendationResponseError(
            "Gemini returned a response that did not match the recommendation schema."
        ) from error
    except asyncio.TimeoutError as error:
        raise RecommendationServiceError(
            "Gemini recommendation request timed out. Retry later."
        ) from error
    except Exception as error:
        raise RecommendationServiceError(
            "Gemini recommendation request failed. Check API availability, quota, "
            "network connectivity, model configuration, and retry."
        ) from error

    try:
        if isinstance(result, DatasetRecommendationReport):
            return result
        return DatasetRecommendationReport.model_validate(result)
    except (ValidationError, TypeError, ValueError) as error:
        raise InvalidRecommendationResponseError(
            "Gemini returned a response that did not match the recommendation schema."
        ) from error
