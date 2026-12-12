from frontend.components import build_recommendation_markdown


def test_partial_recommendation_export_includes_validation_diagnostics() -> None:
    response = {
        "readiness": {
            "score": 72,
            "status": "needs_preprocessing",
            "category_scores": {},
        },
        "ai_availability": {
            "status": "partial",
            "message": "One section was omitted after correction attempts.",
            "diagnostics": [
                {
                    "rule": "unknown_feature",
                    "field": "feature_recommendations[1].feature",
                    "reason": "Feature is not in the supplied summary.",
                }
            ],
        },
        "unavailable_sections": ["feature_recommendations"],
        "recommendations": {
            "dataset_assessment": {"overall_quality": "Needs review."},
            "preprocessing_recommendations": [],
            "feature_recommendations": [],
            "leakage_assessment": [],
            "model_recommendations": [],
            "evaluation_strategy": {"metrics": []},
            "action_plan": [],
        },
    }

    markdown = build_recommendation_markdown(
        response, "sample.csv", "classification", "target"
    )

    assert "feature_recommendations" in markdown
    assert "unknown_feature" in markdown
    assert "feature_recommendations[1].feature" in markdown
