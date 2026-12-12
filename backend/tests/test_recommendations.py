import asyncio
import copy
import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.ai import recommendation_engine
from backend.ai.llm import MissingAPIKeyError
from backend.main import app
from backend.schemas.recommendations import (
    DatasetRecommendationReport,
    RecommendationRequest,
)
from backend.services.readiness_scoring import (
    _status_for_score,
    calculate_readiness_score,
)

client = TestClient(app)


@pytest.fixture
def classification_request_data() -> dict:
    return {
        "problem_type": "classification",
        "target_column": "outcome",
        "dataset": {
            "rows": 10,
            "columns_count": 3,
            "columns": ["signal", "constant", "outcome"],
            "column_types": {"signal": "float64", "constant": "int64", "outcome": "str"},
            "numerical_columns": ["signal", "constant"],
            "categorical_columns": ["outcome"],
            "unique_value_counts": {"signal": 10, "constant": 1, "outcome": 2},
            "preview": [{"signal": 1, "outcome": "do not send"}],
        },
        "quality": {
            "missing_values": {
                "signal": {"count": 0, "percentage": 0},
                "constant": {"count": 0, "percentage": 0},
                "outcome": {"count": 0, "percentage": 0},
            },
            "overall_missing_cell_percentage": 0,
            "duplicate_rows": 1,
            "duplicate_percentage": 10,
            "constant_columns": ["constant"],
            "entirely_missing_columns": [],
            "high_cardinality_categorical_columns": [
                {"column": "signal", "unique_count": 10, "unique_percentage": 100}
            ],
            "identifier_columns": [],
            "infinite_values": {},
            "potential_outliers_iqr": {
                "signal": {
                    "count": 0,
                    "percentage": 0,
                    "lower_bound": 0,
                    "upper_bound": 9,
                }
            },
        },
        "target_analysis": {
            "problem_type": "classification",
            "target_column": "outcome",
            "missing_target_values": 0,
            "class_counts": [
                {"class": "no", "count": 8, "percentage": 80},
                {"class": "yes", "count": 2, "percentage": 20},
            ],
            "majority_class": "no",
            "minority_class": "yes",
            "imbalance_ratio": 4,
            "warnings": [],
        },
        "feature_analysis": {
            "mutual_information": [{"feature": "signal", "score": 0.4}],
            "highly_correlated_feature_pairs": [],
            "usable_target_rows": 10,
            "excluded_target_rows": 0,
            "constant_or_unusable_features_excluded": ["constant"],
        },
        "potential_leakage": [
            {
                "feature": "signal",
                "reason": "Strong association heuristic.",
                "risk_level": "medium",
                "finding_type": "strong_class_association",
                "evidence": ["Observed class purity is high."],
                "uncertainty": "Association does not prove leakage.",
                "is_confirmed_leakage": False,
            }
        ],
    }


@pytest.fixture
def recommendation_report_data() -> dict:
    return {
        "dataset_assessment": {
            "overall_quality": "Usable after routine preprocessing.",
            "major_strengths": ["Numeric signal feature is available."],
            "major_limitations": ["Some missing cells need handling."],
            "critical_issues": [],
            "uncertainty": "No model has been trained or evaluated.",
        },
        "preprocessing_recommendations": [
            {
                "area": "missing values",
                "action": "missing_value_imputation",
                "status": "required",
                "affected_features": ["signal"],
                "condition": None,
                "recommendation": "Impute numeric features using a training-fold median.",
                "rationale": "Missing cells were reported.",
            }
        ],
        "feature_recommendations": [
            {
                "feature": "constant",
                "action": "feature_removal",
                "status": "conditional",
                "condition": "After confirming the feature remains constant in training data.",
                "recommendation": "Remove after confirming it is constant in training data.",
                "rationale": "The summary marks this column constant.",
            }
        ],
        "leakage_assessment": [
            {
                "feature": "signal",
                "risk_level": "medium",
                "finding_type": "strong_class_association",
                "evidence": ["Observed class purity is high."],
                "uncertainty": "Association does not prove leakage.",
                "interpretation": "Association alone does not establish leakage.",
                "verification_steps": ["Check when the feature becomes available."],
            }
        ],
        "model_recommendations": [
            {
                "algorithm_name": name,
                "reason": "A suitable candidate for this problem type.",
                "advantages": ["Provides a useful baseline."],
                "limitations": ["Requires experimentation."],
                "required_preprocessing": ["Fit transformations on training folds only."],
                "required_preprocessing_actions": [],
            }
            for name in ("Logistic Regression", "Random Forest", "Gradient Boosting")
        ],
        "evaluation_strategy": {
            "metrics": ["F1", "PR-AUC"],
            "data_split": "Use a stratified holdout split.",
            "validation_strategy": "Use stratified cross-validation when sample size allows.",
            "considerations": ["Avoid fitting preprocessing on validation folds."],
        },
        "action_plan": [
            {
                "priority": 1,
                "action": "Review missing-value and leakage findings.",
                "rationale": "These checks inform a safe preprocessing pipeline.",
            }
        ],
    }


def test_readiness_scoring_categories_and_weights(
    classification_request_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    result = calculate_readiness_score(request)

    assert result.category_scores["data_completeness"].score == 100
    assert result.category_scores["duplicate_records"].score == 90
    assert result.category_scores["feature_quality"].score == 80
    assert result.category_scores["leakage_risk_checks"].score == 80
    assert result.category_scores["data_completeness"].weight == 0.30
    assert result.score == 86.68
    assert result.status == "generally_ready_for_further_modelling"
    assert "not a scientifically validated" in result.methodology


def test_readiness_status_boundaries_and_critical_override(
    classification_request_data: dict,
) -> None:
    assert _status_for_score(85) == "generally_ready_for_further_modelling"
    assert _status_for_score(60) == "needs_preprocessing"
    assert _status_for_score(59.99) == "significant_issues_detected"
    assert _status_for_score(100, critical_override=True) == "significant_issues_detected"

    classification_request_data["critical_validation_failures"] = [
        "Target was invalidated upstream."
    ]
    result = calculate_readiness_score(
        RecommendationRequest.model_validate(classification_request_data)
    )
    assert result.score == 86.68
    assert result.critical_override_applied is True
    assert result.status == "significant_issues_detected"


def test_target_missingness_is_not_double_counted_in_completeness(
    classification_request_data: dict,
) -> None:
    data = copy.deepcopy(classification_request_data)
    data["quality"].update(
        {
            "overall_missing_cell_percentage": 100 * 5 / (10 * 3),
            "missing_values": {
                "signal": {"count": 0, "percentage": 0},
                "constant": {"count": 0, "percentage": 0},
                "outcome": {"count": 5, "percentage": 50},
            },
        }
    )
    data["target_analysis"]["missing_target_values"] = 5
    data["target_analysis"]["class_counts"] = [
        {"class": "no", "count": 4, "percentage": 80},
        {"class": "yes", "count": 1, "percentage": 20},
    ]
    data["feature_analysis"]["usable_target_rows"] = 5
    data["feature_analysis"]["excluded_target_rows"] = 5
    result = calculate_readiness_score(RecommendationRequest.model_validate(data))

    assert result.category_scores["data_completeness"].score == 100
    assert result.category_scores["target_quality"].score < 100
    assert "to avoid double counting" in result.methodology


def test_statistical_outliers_and_high_cardinality_do_not_reduce_feature_score(
    classification_request_data: dict,
) -> None:
    data = copy.deepcopy(classification_request_data)
    data["quality"].update(
        {
            "constant_columns": [],
            "high_cardinality_categorical_columns": [
                {"column": "signal", "unique_count": 10, "unique_percentage": 100}
            ],
            "potential_outliers_iqr": {
                "signal": {
                    "count": 5,
                    "percentage": 50,
                    "lower_bound": 0,
                    "upper_bound": 9,
                }
            },
        }
    )
    result = calculate_readiness_score(RecommendationRequest.model_validate(data))
    assert result.category_scores["feature_quality"].score == 100


def test_conflicting_duplicates_use_larger_rate_without_double_counting(
    classification_request_data: dict,
) -> None:
    data = copy.deepcopy(classification_request_data)
    data["quality"]["duplicate_percentage"] = 10
    data["quality"]["conflicting_duplicate_records"] = [
        {"column": "signal", "conflicting_groups": 1, "affected_rows": 2}
    ]
    result = calculate_readiness_score(RecommendationRequest.model_validate(data))
    assert result.category_scores["duplicate_records"].score == 80


def test_ai_consistency_rejects_wrong_algorithm_metrics_or_unknown_features(
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    report_data = copy.deepcopy(recommendation_report_data)
    report_data["model_recommendations"][1]["algorithm_name"] = "Random Forest Regressor"
    report = DatasetRecommendationReport.model_validate(report_data)
    with pytest.raises(ValueError, match="supported"):
        recommendation_engine._validate_recommendation_consistency(report, request)

    report_data = copy.deepcopy(recommendation_report_data)
    report_data["evaluation_strategy"]["metrics"] = ["MAE"]
    report = DatasetRecommendationReport.model_validate(report_data)
    with pytest.raises(ValueError, match="metrics"):
        recommendation_engine._validate_recommendation_consistency(report, request)

    report_data = copy.deepcopy(recommendation_report_data)
    report_data["feature_recommendations"][0]["feature"] = "not_in_dataset"
    report = DatasetRecommendationReport.model_validate(report_data)
    with pytest.raises(ValueError, match="unknown"):
        recommendation_engine._validate_recommendation_consistency(report, request)


def test_ai_consistency_rejects_unconditional_imbalance_and_tree_scaling(
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    report_data = copy.deepcopy(recommendation_report_data)
    report_data["preprocessing_recommendations"].append(
        {
            "area": "Class imbalance",
            "action": "class_rebalancing",
            "status": "required",
            "affected_features": [],
            "condition": None,
            "recommendation": "Apply SMOTE to the minority class.",
            "rationale": "The dataset has a minority class.",
        }
    )
    report = DatasetRecommendationReport.model_validate(report_data)
    with pytest.raises(ValueError, match="rebalancing"):
        recommendation_engine._validate_recommendation_consistency(report, request)

    report_data = copy.deepcopy(recommendation_report_data)
    report_data["model_recommendations"][1]["required_preprocessing"] = [
        "Scale all numeric features."
    ]
    report_data["model_recommendations"][1]["required_preprocessing_actions"] = [
        "scaling"
    ]
    report = DatasetRecommendationReport.model_validate(report_data)
    with pytest.raises(ValueError, match="scaling"):
        recommendation_engine._validate_recommendation_consistency(report, request)


def test_conditional_rebalancing_and_metric_wording_pass_validation(
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    report_data = copy.deepcopy(recommendation_report_data)
    report_data["preprocessing_recommendations"].append(
        {
            "area": "Class imbalance",
            "action": "class_rebalancing",
            "status": "conditional",
            "affected_features": [],
            "condition": "Only compare within training folds if minority-class recall remains inadequate.",
            "recommendation": "Compare class weights or resampling on training folds.",
            "rationale": "The minority class is smaller, but validation should determine whether intervention helps.",
        }
    )
    report_data["evaluation_strategy"]["metrics"] = [
        "Macro-averaged F1-score",
        "Area under the precision-recall curve",
    ]

    report = DatasetRecommendationReport.model_validate(report_data)
    recommendation_engine._validate_recommendation_consistency(report, request)


def test_safe_warning_wording_and_leakage_metadata_differences_are_not_false_positives(
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    report_data = copy.deepcopy(recommendation_report_data)
    report_data["feature_recommendations"][0].update(
        {
            "feature": "signal",
            "action": "feature_investigation",
            "status": "optional",
            "condition": None,
            "recommendation": (
                "Clipping is inappropriate for categorical variables; inspect "
                "the signal's domain meaning before considering any transformation."
            ),
        }
    )
    report_data["leakage_assessment"][0].update(
        {"risk_level": "high", "finding_type": "target_copy"}
    )
    report_data["evaluation_strategy"]["metrics"] = [
        "F1 (macro averaged)",
        "PR-AUC (minority class)",
    ]
    report = DatasetRecommendationReport.model_validate(report_data)

    canonical, diagnostics = recommendation_engine._canonicalize_leakage_metadata(
        report, request
    )
    recommendation_engine._validate_recommendation_consistency(canonical, request)

    assert canonical.leakage_assessment[0].risk_level == "medium"
    assert canonical.leakage_assessment[0].finding_type == "strong_class_association"
    assert diagnostics[0].rule == "source_metadata_canonicalized"
    assert diagnostics[0].field == "leakage_assessment[0]"


def test_corrected_response_retries_with_safe_field_level_feedback(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    invalid = copy.deepcopy(recommendation_report_data)
    invalid["feature_recommendations"][0]["feature"] = "not_in_summary"
    outputs = [invalid, copy.deepcopy(recommendation_report_data)]
    calls: list[dict] = []

    class SequenceChain:
        async def ainvoke(self, values: dict) -> dict:
            calls.append(values)
            return outputs.pop(0)

    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: SequenceChain()
    )
    generated = asyncio.run(
        recommendation_engine.generate_recommendations_detailed(request)
    )

    assert generated.status == "available"
    assert generated.attempts == 2
    assert len(calls) == 2
    assert calls[0]["summary_json"] == calls[1]["summary_json"]
    feedback = json.loads(calls[1]["validation_feedback"])
    assert feedback[0]["rule"] == "unknown_feature"
    assert feedback[0]["field"] == "feature_recommendations[0].feature"
    assert generated.report.feature_recommendations[0].feature == "constant"


def test_retry_limit_and_partial_recovery_preserve_valid_sections(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    invalid = copy.deepcopy(recommendation_report_data)
    invalid["feature_recommendations"][0]["feature"] = "not_in_summary"
    calls: list[dict] = []

    class RepeatedInvalidChain:
        async def ainvoke(self, values: dict) -> dict:
            calls.append(values)
            return copy.deepcopy(invalid)

    monkeypatch.setattr(
        recommendation_engine,
        "create_recommendation_chain",
        lambda: RepeatedInvalidChain(),
    )
    generated = asyncio.run(
        recommendation_engine.generate_recommendations_detailed(request)
    )

    assert len(calls) == recommendation_engine.MAX_CORRECTION_ATTEMPTS + 1
    assert generated.attempts == recommendation_engine.MAX_CORRECTION_ATTEMPTS + 1
    assert generated.status == "partial"
    assert generated.unavailable_sections == ["feature_recommendations"]
    assert generated.report.feature_recommendations == []
    assert len(generated.report.model_recommendations) == 3
    assert generated.report.dataset_assessment.overall_quality
    assert generated.diagnostics[-1].attempt == 3


def test_invalid_individual_schema_item_is_omitted_after_correction_attempts(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    invalid = copy.deepcopy(recommendation_report_data)
    invalid["feature_recommendations"][0]["action"] = "unsupported_action"

    class RepeatedInvalidItemChain:
        async def ainvoke(self, values: dict) -> dict:
            return copy.deepcopy(invalid)

    monkeypatch.setattr(
        recommendation_engine,
        "create_recommendation_chain",
        lambda: RepeatedInvalidItemChain(),
    )
    generated = asyncio.run(
        recommendation_engine.generate_recommendations_detailed(request)
    )

    assert generated.status == "partial"
    assert "feature_recommendations" in generated.unavailable_sections
    assert generated.report.feature_recommendations == []
    assert any(
        item.field == "feature_recommendations[0].action"
        and item.rule == "structured_output_schema"
        for item in generated.diagnostics
    )
    assert len(generated.report.model_recommendations) == 3


def test_failed_structured_correction_has_safe_diagnostics_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    calls = 0

    class InvalidChain:
        async def ainvoke(self, values: dict) -> dict:
            nonlocal calls
            calls += 1
            return {"unstructured": "response"}

    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: InvalidChain()
    )
    with pytest.raises(
        recommendation_engine.InvalidRecommendationResponseError
    ) as error:
        asyncio.run(recommendation_engine.generate_recommendations_detailed(request))

    assert calls == recommendation_engine.MAX_CORRECTION_ATTEMPTS + 1
    assert error.value.status == "invalid_structured_output"
    assert error.value.diagnostics
    assert error.value.diagnostics[0].rule == "structured_output_schema"
    assert error.value.diagnostics[0].field == "dataset_assessment"


def test_api_fallback_preserves_readiness_after_correction_failure(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
) -> None:
    calls = 0

    class InvalidChain:
        async def ainvoke(self, values: dict) -> dict:
            nonlocal calls
            calls += 1
            return {"unstructured": "response"}

    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: InvalidChain()
    )
    response = client.post(
        "/api/dataset/recommendations", json=classification_request_data
    )

    assert response.status_code == 200
    body = response.json()
    assert calls == recommendation_engine.MAX_CORRECTION_ATTEMPTS + 1
    assert body["ai_availability"]["status"] == "invalid_structured_output"
    assert body["ai_availability"]["diagnostics"][0]["rule"] == (
        "structured_output_schema"
    )
    assert body["recommendations"] is None
    assert body["readiness"]["score"] == 86.68


def test_api_returns_partial_report_with_unavailable_section_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    invalid = copy.deepcopy(recommendation_report_data)
    invalid["feature_recommendations"][0]["feature"] = "not_in_summary"

    class RepeatedInvalidChain:
        async def ainvoke(self, values: dict) -> dict:
            return copy.deepcopy(invalid)

    monkeypatch.setattr(
        recommendation_engine,
        "create_recommendation_chain",
        lambda: RepeatedInvalidChain(),
    )
    response = client.post(
        "/api/dataset/recommendations", json=classification_request_data
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ai_availability"]["status"] == "partial"
    assert body["unavailable_sections"] == ["feature_recommendations"]
    assert body["recommendations"]["feature_recommendations"] == []
    assert body["recommendations"]["model_recommendations"]
    assert body["ai_availability"]["diagnostics"][0]["rule"] == "unknown_feature"
    assert body["readiness"]["score"] == 86.68


def test_provider_failure_during_correction_reports_both_issues(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    invalid = copy.deepcopy(recommendation_report_data)
    invalid["feature_recommendations"][0]["feature"] = "not_in_summary"
    calls = 0

    class InterruptedCorrectionChain:
        async def ainvoke(self, values: dict) -> dict:
            nonlocal calls
            calls += 1
            if calls == 1:
                return copy.deepcopy(invalid)
            raise ConnectionError("network unavailable")

    monkeypatch.setattr(
        recommendation_engine,
        "create_recommendation_chain",
        lambda: InterruptedCorrectionChain(),
    )
    response = client.post(
        "/api/dataset/recommendations", json=classification_request_data
    )

    assert response.status_code == 200
    body = response.json()
    diagnostics = body["ai_availability"]["diagnostics"]
    assert body["ai_availability"]["status"] == "correction_failed"
    assert [item["rule"] for item in diagnostics] == [
        "unknown_feature",
        "correction_connection_error",
    ]
    assert body["recommendations"] is None
    assert body["readiness"]["score"] == 86.68


@pytest.mark.parametrize(
    ("provider_error", "expected_status"),
    [
        (ConnectionError("network unavailable"), "connection_error"),
        (TimeoutError("provider timed out"), "timeout"),
    ],
)
def test_provider_failures_are_distinguished_and_report_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    provider_error: Exception,
    expected_status: str,
) -> None:
    class FailingChain:
        async def ainvoke(self, values: dict) -> dict:
            raise provider_error

    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: FailingChain()
    )
    response = client.post(
        "/api/dataset/recommendations", json=classification_request_data
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ai_availability"]["status"] == expected_status
    assert body["ai_availability"]["diagnostics"][0]["field"] == "recommendations"
    assert body["readiness"]["score"] == 86.68


def test_provider_rate_limit_is_reported_without_losing_readiness(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
) -> None:
    class RateLimitError(Exception):
        status_code = 429

    class FailingChain:
        async def ainvoke(self, values: dict) -> dict:
            raise RateLimitError()

    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: FailingChain()
    )
    response = client.post(
        "/api/dataset/recommendations", json=classification_request_data
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ai_availability"]["status"] == "rate_limited"
    assert body["ai_availability"]["diagnostics"][0]["rule"] == "provider_rate_limited"
    assert body["recommendations"] is None
    assert body["readiness"]["score"] == 86.68


@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_engine_validates_classification_and_regression_workflows(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    recommendation_report_data: dict,
    problem_type: str,
) -> None:
    request_data = copy.deepcopy(classification_request_data)
    report_data = copy.deepcopy(recommendation_report_data)
    if problem_type == "regression":
        request_data["problem_type"] = "regression"
        request_data["target_analysis"].update(
            {
                "problem_type": "regression",
                "class_counts": [],
                "imbalance_ratio": None,
                "distribution": {
                    "count": 10,
                    "mean": 5.5,
                    "median": 5.5,
                    "standard_deviation": 3,
                    "minimum": 1,
                    "maximum": 10,
                },
            }
        )
        report_data["model_recommendations"] = [
            {
                **item,
                "algorithm_name": name,
            }
            for item, name in zip(
                report_data["model_recommendations"],
                (
                    "Linear Regression",
                    "Random Forest Regressor",
                    "Gradient Boosting Regressor",
                ),
                strict=True,
            )
        ]
        report_data["evaluation_strategy"]["metrics"] = ["MAE", "RMSE", "R-squared"]

    request = RecommendationRequest.model_validate(request_data)

    class ValidChain:
        async def ainvoke(self, values: dict) -> dict:
            return report_data

    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: ValidChain()
    )
    generated = asyncio.run(
        recommendation_engine.generate_recommendations_detailed(request)
    )

    assert generated.status == "available"
    assert len(generated.report.model_recommendations) == 3
    assert generated.report.evaluation_strategy.metrics


def test_structured_schema_requires_exactly_three_models(
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    report = DatasetRecommendationReport.model_validate(recommendation_report_data)
    assert len(report.model_dump()["model_recommendations"]) == 3

    recommendation_report_data["model_recommendations"].pop()
    partial = DatasetRecommendationReport.model_validate(recommendation_report_data)
    request = RecommendationRequest.model_validate(classification_request_data)
    with pytest.raises(ValueError, match="three"):
        recommendation_engine._validate_recommendation_consistency(partial, request)


@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_api_keeps_deterministic_score_and_returns_structured_recommendations(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    recommendation_report_data: dict,
    problem_type: str,
) -> None:
    request_data = classification_request_data
    request_data["problem_type"] = problem_type
    request_data["target_analysis"]["problem_type"] = problem_type
    if problem_type == "regression":
        request_data["target_analysis"].update(
            {
                "class_counts": [],
                "distribution": {
                    "count": 10,
                    "mean": 5.5,
                    "median": 5.5,
                    "standard_deviation": 3.0,
                    "skewness": 0.0,
                    "minimum": 1,
                    "maximum": 10,
                },
                "potential_outliers_iqr": {
                    "count": 1,
                    "lower_bound": 0,
                    "upper_bound": 9,
                },
            }
        )
        request_data["potential_leakage"][0].update(
            {
                "finding_type": "strong_regression_association",
                "evidence": ["Absolute Pearson correlation is high."],
            }
        )
        recommendation_report_data["model_recommendations"] = [
            {
                "algorithm_name": name,
                "reason": "A suitable candidate for this regression problem.",
                "advantages": ["Provides a useful baseline."],
                "limitations": ["Requires experimentation."],
                "required_preprocessing": [
                    "Fit transformations on training folds only."
                ],
                "required_preprocessing_actions": [],
            }
            for name in (
                "Linear Regression",
                "Random Forest Regressor",
                "Gradient Boosting Regressor",
            )
        ]
        recommendation_report_data["leakage_assessment"][0].update(
            {
                "finding_type": "strong_regression_association",
                "evidence": ["Absolute Pearson correlation is high."],
            }
        )
        recommendation_report_data["evaluation_strategy"]["metrics"] = [
            "MAE",
            "RMSE",
            "R-squared",
        ]
    monkeypatch.setattr(
        "backend.routes.recommendations.generate_recommendations_detailed",
        lambda _request: asyncio.sleep(
            0, result=recommendation_engine.RecommendationGenerationResult(
                report=DatasetRecommendationReport.model_validate(
                    recommendation_report_data
                ),
                status="available",
                message="Structured report is available.",
                diagnostics=[],
                unavailable_sections=[],
                attempts=1,
            )
        ),
    )
    response = client.post("/api/dataset/recommendations", json=request_data)

    assert response.status_code == 200
    body = response.json()
    assert body["ai_availability"]["status"] == "available"
    assert len(body["recommendations"]["model_recommendations"]) == 3
    assert "readiness" in body
    if problem_type == "regression":
        assert body["readiness"]["score"] == 91.5
    assert "preview" not in json.dumps(body["recommendations"])


def test_missing_api_key_preserves_readiness(
    monkeypatch: pytest.MonkeyPatch, classification_request_data: dict
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    response = client.post(
        "/api/dataset/recommendations", json=classification_request_data
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ai_availability"]["status"] == "missing_api_key"
    assert body["recommendations"] is None
    assert body["readiness"]["score"] == 86.68


def test_gemini_failure_preserves_readiness(
    monkeypatch: pytest.MonkeyPatch, classification_request_data: dict
) -> None:
    async def fail_generation(_request: RecommendationRequest) -> None:
        raise recommendation_engine.RecommendationServiceError(
            "Gemini request timed out."
        )

    monkeypatch.setattr(
        "backend.routes.recommendations.generate_recommendations_detailed",
        fail_generation,
    )
    response = client.post(
        "/api/dataset/recommendations", json=classification_request_data
    )
    assert response.status_code == 200
    assert response.json()["ai_availability"]["status"] == "failed"
    assert response.json()["readiness"]["score"] == 86.68


def test_missing_key_and_invalid_model_response_handling(
    monkeypatch: pytest.MonkeyPatch, classification_request_data: dict
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        asyncio.run(recommendation_engine.generate_recommendations(request))

    class InvalidChain:
        async def ainvoke(self, _values: dict) -> dict:
            return {"unstructured": "response"}

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: InvalidChain()
    )
    with pytest.raises(recommendation_engine.InvalidRecommendationResponseError):
        asyncio.run(recommendation_engine.generate_recommendations(request))


def test_engine_validates_mocked_structured_response_and_prompt_summary(
    monkeypatch: pytest.MonkeyPatch,
    classification_request_data: dict,
    recommendation_report_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    captured: dict = {}

    class MockChain:
        async def ainvoke(self, values: dict) -> dict:
            captured.update(values)
            return recommendation_report_data

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: MockChain()
    )
    report = asyncio.run(recommendation_engine.generate_recommendations(request))

    summary = json.loads(captured["summary_json"])
    assert isinstance(report, DatasetRecommendationReport)
    assert captured["problem_type"] == "classification"
    assert summary["target_column"] == "outcome"
    assert "do not send" not in captured["summary_json"]
    assert len(report.model_recommendations) == 3


def test_engine_api_failure_is_converted_to_service_error(
    monkeypatch: pytest.MonkeyPatch, classification_request_data: dict
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)

    class FailingChain:
        async def ainvoke(self, _values: dict) -> dict:
            raise RuntimeError("simulated quota or network failure")

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: FailingChain()
    )
    with pytest.raises(recommendation_engine.RecommendationServiceError):
        asyncio.run(recommendation_engine.generate_recommendations(request))


def test_engine_timeout_is_reported(
    monkeypatch: pytest.MonkeyPatch, classification_request_data: dict
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)

    class SlowChain:
        async def ainvoke(self, values: dict) -> dict:
            await asyncio.sleep(0.02)
            return {}

    monkeypatch.setattr(recommendation_engine, "GEMINI_TIMEOUT_SECONDS", 0.001)
    monkeypatch.setattr(
        recommendation_engine, "create_recommendation_chain", lambda: SlowChain()
    )
    with pytest.raises(
        recommendation_engine.RecommendationServiceError, match="timed out"
    ):
        asyncio.run(recommendation_engine.generate_recommendations(request))


def test_model_factory_uses_env_and_supported_constructor_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-neon")
    model = recommendation_engine.create_chat_model()
    assert model.model == "gemini-4-neon"
    assert model.temperature == 0.1
    assert recommendation_engine.create_recommendation_chain() is not None


def test_request_rejects_mismatched_target_metadata(
    classification_request_data: dict,
) -> None:
    classification_request_data["target_analysis"]["target_column"] = "other_target"
    with pytest.raises(ValidationError):
        RecommendationRequest.model_validate(classification_request_data)


def test_summary_is_bounded_and_excludes_preview(
    classification_request_data: dict,
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    summary = recommendation_engine.prepare_statistical_summary(request)
    serialized = json.dumps(summary)
    assert "preview" not in summary["dataset_dimensions"]
    assert "do not send" not in serialized
    assert len(serialized.encode("utf-8")) <= recommendation_engine.MAX_SUMMARY_BYTES


def test_large_statistical_summary_is_reduced_to_prompt_limit(
    classification_request_data: dict,
) -> None:
    names = [f"feature_{index}_" + ("x" * 100) for index in range(100)]
    data = classification_request_data
    data["dataset"].update(
        {
            "columns_count": len(names) + 1,
            "columns": names + ["outcome"],
            "column_types": {name: "float64" for name in names} | {"outcome": "str"},
            "numerical_columns": names,
            "unique_value_counts": {name: 10 for name in names} | {"outcome": 2},
            "semantic_feature_types": {
                name: {"semantic_type": "continuous"} for name in names
            }
            | {"outcome": {"semantic_type": "binary"}},
        }
    )
    data["quality"].update(
        {
            "missing_values": {
                name: {"count": 1, "percentage": 10} for name in names
            }
            | {"outcome": {"count": 0, "percentage": 0}},
            "overall_missing_cell_percentage": 100 * len(names) / (10 * (len(names) + 1)),
            "constant_columns": [],
            "entirely_missing_columns": [],
            "high_cardinality_categorical_columns": [
                {"column": name, "unique_count": 10, "unique_percentage": 100}
                for name in names
            ],
            "identifier_columns": [
                {"column": name, "unique_count": 10, "unique_ratio": 1}
                for name in names
            ],
            "infinite_values": {name: 1 for name in names},
            "potential_outliers_iqr": {
                name: {
                    "count": 1,
                    "percentage": 10,
                    "lower_bound": 0,
                    "upper_bound": 10,
                }
                for name in names
            },
        }
    )
    data["feature_analysis"].update(
        {
            "mutual_information": [
                {"feature": name, "score": 0.5} for name in names
            ],
            "highly_correlated_feature_pairs": [
                {
                    "feature_1": names[index],
                    "feature_2": names[index + 1],
                    "correlation": 0.95,
                }
                for index in range(len(names) - 1)
            ],
            "constant_or_unusable_features_excluded": [],
        }
    )
    data["potential_leakage"] = [
        {
            "feature": name,
            "reason": "Potential feature requires investigation.",
            "risk_level": "low",
        }
        for name in names
    ]

    summary = recommendation_engine.prepare_statistical_summary(
        RecommendationRequest.model_validate(data)
    )
    encoded = json.dumps(summary, ensure_ascii=True).encode("utf-8")
    assert len(encoded) <= recommendation_engine.MAX_SUMMARY_BYTES
    assert summary["truncated_items"]


def test_phase1_analysis_response_can_be_passed_to_recommendations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    analysis = client.post(
        "/api/dataset/analyze",
        files={
            "file": (
                "sample.csv",
                b"age,visits,outcome\n20,1,no\n25,2,no\n30,3,yes\n"
                b"35,4,yes\n40,5,yes\n45,6,no\n",
                "text/csv",
            )
        },
        data={"problem_type": "classification", "target_column": "outcome"},
    )
    assert analysis.status_code == 200
    request_data = analysis.json()
    request_data.update(
        {"problem_type": "classification", "target_column": "outcome"}
    )

    recommendations = client.post(
        "/api/dataset/recommendations", json=request_data
    )
    assert recommendations.status_code == 200
    assert recommendations.json()["ai_availability"]["status"] == "missing_api_key"
    assert recommendations.json()["readiness"]["score"] >= 0
