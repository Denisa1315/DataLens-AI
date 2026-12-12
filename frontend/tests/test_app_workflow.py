from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import DataLensAPIClient


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _inspection(problem_type: str) -> dict[str, Any]:
    is_regression = problem_type == "regression"
    target_column = "monthly_energy_kwh" if is_regression else "response"
    columns = (
        ["floor_area", "occupants", "insulation_score", target_column]
        if is_regression
        else ["age", "visits", "annual_spend", "region", target_column]
    )
    feature_column = "floor_area" if is_regression else "age"
    numeric_columns = columns if is_regression else ["age", "visits", "annual_spend"]
    categorical_columns = [] if is_regression else ["region", target_column]
    return {
        "rows": 6,
        "columns_count": len(columns),
        "columns": columns,
        "column_types": {column: "float64" for column in numeric_columns}
        | {column: "object" for column in categorical_columns},
        "semantic_feature_types": {
            feature_column: {
                "semantic_type": "continuous",
                "inference_confidence": "medium",
                "inference_evidence": ["numeric values"],
            },
            target_column: {
                "semantic_type": "continuous" if is_regression else "binary",
                "inference_confidence": "medium",
                "inference_evidence": ["observed values"],
            },
            **(
                {}
                if is_regression
                else {
                    "region": {
                        "semantic_type": "categorical",
                        "inference_confidence": "medium",
                        "inference_evidence": ["text values"],
                    }
                }
            ),
            **(
                {
                    column: {
                        "semantic_type": "discrete",
                        "inference_confidence": "medium",
                        "inference_evidence": ["integer values"],
                    }
                    for column in columns[1:-1]
                }
                if is_regression
                else {}
            ),
        },
        "semantic_type_counts": {
            "continuous": 1,
            "categorical": len(categorical_columns),
            "binary": 0 if is_regression else 1,
        },
        "numerical_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "unique_value_counts": {column: 6 for column in columns},
        "descriptive_statistics": {
            feature_column: {
                "count": 6,
                "mean": 3.5,
                "median": 3.5,
                "std": 1.87,
                "min": 1,
                "max": 6,
            }
        },
        "numerical_distributions": {
            feature_column: {"counts": [2, 2, 2], "bin_edges": [1, 3, 5, 6]}
        },
        "numerical_boxplot_statistics": {},
        "preview": [
            {
                feature_column: 1.0,
                target_column: "no" if not is_regression else 1.0,
            }
        ],
    }


def _analysis(problem_type: str, target_column: str) -> dict[str, Any]:
    is_regression = problem_type == "regression"
    dataset = _inspection(problem_type)
    feature_column = "floor_area" if is_regression else "age"
    dataset["numerical_distributions"][target_column] = {
        "counts": [3, 3],
        "bin_edges": [1, 4, 7],
    }
    dataset["numerical_boxplot_statistics"] = {
        feature_column: {
            "count": 6,
            "q1": 2,
            "median": 3.5,
            "q3": 5,
            "lower_whisker": 1,
            "upper_whisker": 6,
            "outlier_count": 0,
        }
    }
    quality = {
        "missing_values": {
            column: {"count": 0, "percentage": 0} for column in dataset["columns"]
        },
        "overall_missing_cell_percentage": 0,
        "duplicate_rows": 0,
        "duplicate_percentage": 0,
        "constant_columns": [],
        "entirely_missing_columns": [],
        "near_constant_columns": [],
        "conflicting_duplicate_records": [],
        "high_cardinality_categorical_columns": [],
        "identifier_columns": [],
        "infinite_values": {},
        "potential_outliers_iqr": {
            feature_column: {
                "count": 0,
                "percentage": 0,
                "lower_bound": -2.5,
                "upper_bound": 8.5,
                "reason": "No potential outliers.",
            }
        },
    }
    target_analysis = (
        {
            "problem_type": "regression",
            "target_column": target_column,
            "missing_target_values": 0,
            "non_finite_target_values": 0,
            "distribution": {
                "count": 6,
                "mean": 3.5,
                "median": 3.5,
                "standard_deviation": 1.87,
                "skewness": 0,
                "minimum": 1,
                "maximum": 6,
            },
            "potential_outliers_iqr": {"count": 0},
            "warnings": [],
        }
        if is_regression
        else {
            "problem_type": "classification",
            "target_column": target_column,
            "missing_target_values": 0,
            "non_finite_target_values": 0,
            "class_counts": [
                {"class": "no", "count": 3, "percentage": 50},
                {"class": "yes", "count": 3, "percentage": 50},
            ],
            "majority_class": "no",
            "minority_class": "yes",
            "imbalance_ratio": 1,
            "warnings": [],
        }
    )
    return {
        "dataset": dataset,
        "quality": quality,
        "target_analysis": target_analysis,
        "feature_analysis": {
            "numerical_correlation_matrix": {
                feature_column: {feature_column: 1.0}
            },
            "highly_correlated_feature_pairs": [],
            "mutual_information": [{"feature": feature_column, "score": 0.2}],
            "mutual_information_note": "Statistical association, not proof of value.",
            "mutual_information_skipped_reason": None,
            "usable_target_rows": 6,
            "excluded_target_rows": 0,
            "constant_or_unusable_features_excluded": [],
        },
        "potential_leakage": [],
    }


def _recommendations() -> dict[str, Any]:
    categories = {
        name: {"score": 90, "weight": weight, "deductions": []}
        for name, weight in {
            "data_completeness": 0.3,
            "duplicate_records": 0.15,
            "feature_quality": 0.2,
            "target_quality": 0.2,
            "leakage_risk_checks": 0.15,
        }.items()
    }
    return {
        "readiness": {
            "score": 90,
            "status": "generally_ready_for_further_modelling",
            "category_scores": categories,
            "critical_validation_failures": [],
            "critical_override_applied": False,
            "methodology": "Custom heuristic.",
        },
        "ai_availability": {"status": "available", "message": "Mocked report."},
        "recommendations": {
            "dataset_assessment": {
                "overall_quality": "Usable after routine checks.",
                "major_strengths": [],
                "major_limitations": [],
                "critical_issues": [],
                "uncertainty": "No models trained.",
            },
            "preprocessing_recommendations": [],
            "feature_recommendations": [],
            "leakage_assessment": [],
            "model_recommendations": [
                {
                    "algorithm_name": name,
                    "reason": "Candidate only.",
                    "advantages": [],
                    "limitations": [],
                    "required_preprocessing": [],
                    "required_preprocessing_actions": [],
                }
                for name in (
                    "Logistic Regression",
                    "Decision Tree Classifier",
                    "Random Forest Classifier",
                )
            ],
            "evaluation_strategy": {
                "metrics": ["F1"],
                "data_split": "Use a held-out split.",
                "validation_strategy": "Stratify when appropriate.",
                "considerations": [],
            },
            "action_plan": [
                {
                    "priority": 1,
                    "action": "Review data quality.",
                    "rationale": "Before fitting a model.",
                }
            ],
        },
    }


@pytest.mark.parametrize(
    ("source", "problem_type"),
    [
        ("Classification: customer response", "classification"),
        ("Regression: energy demand", "regression"),
    ],
)
def test_streamlit_end_to_end_state_and_request_caching(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    problem_type: str,
) -> None:
    calls = {"inspect": 0, "analyze": 0, "recommendations": 0}

    def inspect(self: DataLensAPIClient, content: bytes, filename: str) -> dict:
        calls["inspect"] += 1
        current_type = "regression" if filename == "regression.csv" else "classification"
        return _inspection(current_type)

    def analyze(
        self: DataLensAPIClient,
        content: bytes,
        filename: str,
        selected_problem_type: str,
        target_column: str,
    ) -> dict:
        calls["analyze"] += 1
        return _analysis(selected_problem_type, target_column)

    def recommendations(
        self: DataLensAPIClient, statistical_analysis: dict[str, Any]
    ) -> dict:
        calls["recommendations"] += 1
        result = _recommendations()
        if statistical_analysis["problem_type"] == "regression":
            result["recommendations"]["model_recommendations"] = [
                {
                    "algorithm_name": name,
                    "reason": "Candidate only.",
                    "advantages": [],
                    "limitations": [],
                    "required_preprocessing": [],
                    "required_preprocessing_actions": [],
                }
                for name in (
                    "Linear Regression",
                    "Decision Tree Regressor",
                    "Random Forest Regressor",
                )
            ]
            result["recommendations"]["evaluation_strategy"]["metrics"] = ["MAE"]
        return result

    monkeypatch.setattr(DataLensAPIClient, "inspect_dataset", inspect)
    monkeypatch.setattr(DataLensAPIClient, "analyze_dataset", analyze)
    monkeypatch.setattr(DataLensAPIClient, "get_recommendations", recommendations)

    app = AppTest.from_file(str(APP_PATH)).run()
    assert not app.exception
    app.selectbox(key="dataset_source").select(source).run()
    assert not app.exception
    assert calls["inspect"] == 1
    app.selectbox(key="problem_type").select(problem_type).run()
    target = "response" if problem_type == "classification" else "monthly_energy_kwh"
    app.selectbox(key="target_column").select(target).run()
    assert app.session_state["analysis"] is None

    app.button(key="analyze_dataset_button").click().run()
    assert not app.exception
    assert app.session_state["analysis"] is not None
    assert calls["analyze"] == 1
    app.run()
    assert calls["inspect"] == 1
    assert calls["analyze"] == 1

    app.button(key="generate_recommendations_button").click().run()
    assert not app.exception
    assert app.session_state["recommendation_response"] is not None
    assert calls["recommendations"] == 1
    assert len(app.get("download_button")) == 3
    app.run()
    assert calls["recommendations"] == 1

    alternate_target = "age" if problem_type == "classification" else "floor_area"
    app.selectbox(key="target_column").select(alternate_target).run()
    assert app.session_state["analysis"] is None
    assert app.session_state["recommendation_response"] is None
    app.button(key="analyze_dataset_button").click().run()
    assert calls["analyze"] == 2
    app.button(key="generate_recommendations_button").click().run()
    assert calls["recommendations"] == 2
    alternate_problem = (
        "regression" if problem_type == "classification" else "classification"
    )
    app.selectbox(key="problem_type").select(alternate_problem).run()
    assert app.session_state["analysis"] is None
    assert app.session_state["recommendation_response"] is None

    new_source = (
        "Regression: energy demand"
        if problem_type == "classification"
        else "Classification: customer response"
    )
    app.selectbox(key="dataset_source").select(new_source).run()
    assert not app.exception
    assert calls["inspect"] == 2
    assert app.session_state["analysis"] is None
    assert app.session_state["recommendation_response"] is None
