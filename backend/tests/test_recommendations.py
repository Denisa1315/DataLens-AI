import asyncio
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
            "missing_values": {},
            "overall_missing_cell_percentage": 10,
            "duplicate_rows": 0,
            "duplicate_percentage": 5,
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
                "recommendation": "Impute numeric features using a training-fold median.",
                "rationale": "Missing cells were reported.",
            }
        ],
        "feature_recommendations": [
            {
                "feature": "constant",
                "recommendation": "Remove after confirming it is constant in training data.",
                "rationale": "The summary marks this column constant.",
            }
        ],
        "leakage_assessment": [
            {
                "feature": "signal",
                "risk_level": "medium",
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

    assert result.category_scores["data_completeness"].score == 90
    assert result.category_scores["duplicate_records"].score == 95
    assert result.category_scores["feature_quality"].score == 67.5
    assert result.category_scores["leakage_risk_checks"].score == 80
    assert result.category_scores["data_completeness"].weight == 0.30
    assert result.score == 81.93
    assert result.status == "needs_preprocessing"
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
    assert result.score == 81.93
    assert result.critical_override_applied is True
    assert result.status == "significant_issues_detected"


def test_structured_schema_requires_exactly_three_models(
    recommendation_report_data: dict,
) -> None:
    report = DatasetRecommendationReport.model_validate(recommendation_report_data)
    assert len(report.model_dump()["model_recommendations"]) == 3

    recommendation_report_data["model_recommendations"].pop()
    with pytest.raises(ValidationError):
        DatasetRecommendationReport.model_validate(recommendation_report_data)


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
    monkeypatch.setattr(
        "backend.routes.recommendations.generate_recommendations",
        lambda request: asyncio.sleep(
            0, result=DatasetRecommendationReport.model_validate(
                recommendation_report_data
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
        assert body["readiness"]["score"] == 85.95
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
    assert body["readiness"]["score"] == 81.93


def test_gemini_failure_preserves_readiness(
    monkeypatch: pytest.MonkeyPatch, classification_request_data: dict
) -> None:
    async def fail_generation(request: RecommendationRequest) -> None:
        raise recommendation_engine.RecommendationServiceError(
            "Gemini request timed out."
        )

    monkeypatch.setattr(
        "backend.routes.recommendations.generate_recommendations", fail_generation
    )
    response = client.post(
        "/api/dataset/recommendations", json=classification_request_data
    )
    assert response.status_code == 200
    assert response.json()["ai_availability"]["status"] == "failed"
    assert response.json()["readiness"]["score"] == 81.93


def test_missing_key_and_invalid_model_response_handling(
    monkeypatch: pytest.MonkeyPatch, classification_request_data: dict
) -> None:
    request = RecommendationRequest.model_validate(classification_request_data)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        asyncio.run(recommendation_engine.generate_recommendations(request))

    class InvalidChain:
        async def ainvoke(self, values: dict) -> dict:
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
        async def ainvoke(self, values: dict) -> dict:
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
            "unique_value_counts": {name: 10 for name in names},
        }
    )
    data["quality"].update(
        {
            "missing_values": {
                name: {"count": 1, "percentage": 10} for name in names
            },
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
            "constant_or_unusable_features_excluded": names,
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
