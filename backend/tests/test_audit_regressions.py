import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.data_analyzer import analyze_dataset
from backend.services.feature_analyzer import (
    MAX_CORRELATION_FEATURES,
    MAX_MUTUAL_INFORMATION_ROWS,
    analyze_features,
)
from backend.services.feature_typing import infer_feature_types
from backend.services.leakage_detector import detect_potential_leakage
from backend.services.quality_analyzer import analyze_quality
from backend.services.target_analyzer import analyze_target

client = TestClient(app)


def _upload(contents: str, filename: str = "sample.csv") -> dict:
    return {"file": (filename, io.BytesIO(contents.encode("utf-8")), "text/csv")}


def test_semantic_types_separate_dtype_from_inferred_role() -> None:
    rows = 30
    dataframe = pd.DataFrame(
        {
            "measurement": np.linspace(0.13, 8.0, rows),
            "sequential_values": np.arange(rows),
            "high_cardinality_category": [f"token-{index}" for index in range(rows)],
            "binary_flag": np.tile([0, 1], rows // 2),
            "encoded_category": np.tile([1, 2, 3], 10),
            "date_recorded": pd.date_range("2025-01-01", periods=rows).astype(str),
            "ordered_level": pd.Categorical(
                np.tile(["low", "medium", "high"], 10),
                categories=["low", "medium", "high"],
                ordered=True,
            ),
            "constant": ["same"] * rows,
            "near_constant": [0] * (rows - 1) + [1],
            "empty": [None] * rows,
        }
    )

    feature_types = infer_feature_types(dataframe)
    assert feature_types["measurement"]["semantic_type"] == "continuous"
    assert feature_types["sequential_values"]["semantic_type"] == "identifier"
    assert feature_types["high_cardinality_category"]["semantic_type"] == "categorical"
    assert feature_types["binary_flag"]["semantic_type"] == "binary"
    assert feature_types["encoded_category"]["semantic_type"] == "discrete"
    assert feature_types["encoded_category"]["is_quantitative"] is False
    assert feature_types["date_recorded"]["semantic_type"] == "datetime"
    assert feature_types["ordered_level"]["semantic_type"] == "ordinal"
    assert feature_types["constant"]["semantic_type"] == "constant"
    assert feature_types["empty"]["semantic_type"] == "entirely_missing"
    assert feature_types["measurement"]["is_numeric_dtype"] is True
    assert feature_types["date_recorded"]["is_numeric_dtype"] is False

    quality = analyze_quality(dataframe, feature_types)
    assert "high_cardinality_category" in {
        item["column"] for item in quality["high_cardinality_categorical_columns"]
    }
    assert "measurement" not in {
        item["column"] for item in quality["identifier_columns"]
    }
    assert quality["near_constant_columns"][0]["column"] == "near_constant"


def test_outlier_analysis_excludes_binary_identifier_and_categorical_features() -> None:
    dataframe = pd.DataFrame(
        {
            "continuous": [0.0] * 19 + [100.5],
            "binary": [0, 1] * 10,
            "record_id": list(range(20)),
            "category": [f"c{index % 3}" for index in range(20)],
            "encoded_category": [1, 2, 3] * 6 + [1, 2],
            "constant": [1] * 20,
            "target": ["a", "b"] * 10,
        }
    )
    feature_types = infer_feature_types(dataframe)
    quality = analyze_quality(dataframe, feature_types)

    outliers = quality["potential_outliers_iqr"]
    assert set(outliers) == {"continuous"}
    assert outliers["continuous"]["count"] is None
    assert "IQR is zero" in outliers["continuous"]["reason"]
    assert "binary" not in outliers
    assert "record_id" not in outliers
    assert "encoded_category" not in outliers


def test_mixed_numeric_strings_and_datetime_are_not_mislabeled_as_raw_numeric() -> None:
    dataframe = pd.DataFrame(
        {
            "mixed": ["1", "unknown", "2", "3"],
            "date": ["2025-04-01", "2025-04-02", "2025-04-03", "2025-04-04"],
        }
    )
    types = infer_feature_types(dataframe)
    inspection = analyze_dataset(dataframe, include_preview=False, feature_types=types)

    assert types["mixed"]["semantic_type"] == "categorical"
    assert types["date"]["semantic_type"] == "datetime"
    assert inspection["numerical_columns"] == []
    assert inspection["analysis_numerical_columns"] == []


def test_conflicting_identifier_records_are_reported_without_exposing_values() -> None:
    dataframe = pd.DataFrame(
        {
            "record_id": ["r1", "r2", "r2", "r3"],
            "value": [10, 20, 21, 30],
            "target": [0, 0, 1, 1],
        }
    )
    feature_types = infer_feature_types(dataframe)
    quality = analyze_quality(dataframe, feature_types)

    assert quality["duplicate_rows"] == 0
    assert quality["conflicting_duplicate_records"] == [
        {
            "column": "record_id",
            "conflicting_groups": 1,
            "affected_rows": 2,
        }
    ]
    assert "r2" not in str(quality["conflicting_duplicate_records"])


def test_leakage_findings_distinguish_id_overfit_from_target_leakage() -> None:
    rows = 20
    target = np.tile(["no", "yes"], rows // 2)
    dataframe = pd.DataFrame(
        {
            "continuous_measure": np.linspace(0.123, 19.876, rows),
            "record_id": np.arange(rows),
            "target_copy": target,
            "future_payment": np.arange(rows, dtype=float),
            "target": target,
        }
    )
    quality = analyze_quality(dataframe)
    findings = detect_potential_leakage(
        dataframe,
        "target",
        "classification",
        quality["identifier_columns"],
    )
    by_feature = {item["feature"]: item for item in findings}

    assert "continuous_measure" not in by_feature
    assert by_feature["record_id"]["finding_type"] == "identifier_overfitting"
    assert by_feature["record_id"]["risk_level"] == "low"
    assert by_feature["target_copy"]["finding_type"] == "exact_target_copy"
    assert by_feature["target_copy"]["risk_level"] == "high"
    assert by_feature["future_payment"]["risk_level"] == "medium"
    assert by_feature["future_payment"]["uncertainty"]
    assert by_feature["future_payment"]["verification_steps"]
    assert all(item["is_confirmed_leakage"] is False for item in findings)


def test_regression_target_excludes_infinities_and_reports_undefined_iqr() -> None:
    dataframe = pd.DataFrame(
        {"target": [0.0, 0.0, 0.0, 0.0, 1.0, np.inf, np.nan]}
    )
    result = analyze_target(dataframe, "target", "regression")

    assert result["missing_target_values"] == 1
    assert result["non_finite_target_values"] == 1
    assert result["distribution"]["count"] == 5
    assert result["distribution"]["skewness"] is None
    assert result["potential_outliers_iqr"]["count"] is None


def test_extreme_finite_values_report_unavailable_histograms_and_iqr_bounds() -> None:
    dataframe = pd.DataFrame(
        {"extreme": [-1.7e308, 1.7e308], "target": ["a", "b"]}
    )
    feature_types = infer_feature_types(dataframe)
    inspection = analyze_dataset(dataframe, False, feature_types)
    quality = analyze_quality(dataframe, feature_types)

    assert inspection["numerical_distributions"]["extreme"]["counts"] == []
    assert "range exceeds" in inspection["numerical_distributions"]["extreme"][
        "unavailable_reason"
    ]
    assert "extreme" in inspection["descriptive_statistics_warnings"]
    assert quality["potential_outliers_iqr"]["extreme"]["count"] is None
    assert "finite numeric range" in quality["potential_outliers_iqr"]["extreme"][
        "reason"
    ]
    target_summary = analyze_target(
        dataframe.assign(target=[-1.7e308, 1.7e308]), "target", "regression"
    )
    assert target_summary["distribution"]["mean"] == 0.0
    assert target_summary["potential_outliers_iqr"]["count"] is None


def test_csv_rejects_duplicate_and_blank_headers() -> None:
    duplicate = client.post(
        "/api/dataset/inspect",
        files=_upload("value,value\n1,2\n"),
    )
    blank = client.post(
        "/api/dataset/inspect",
        files=_upload(",value\n1,2\n"),
    )
    assert duplicate.status_code == 400
    assert "unique" in duplicate.json()["detail"]
    assert blank.status_code == 400
    assert "cannot be empty" in blank.json()["detail"]


def test_classification_rejects_continuous_many_label_target() -> None:
    rows = 25
    contents = "feature,target\n" + "".join(
        f"{index},{index / 10}\n" for index in range(rows)
    )
    response = client.post(
        "/api/dataset/analyze",
        files=_upload(contents),
        data={"problem_type": "classification", "target_column": "target"},
    )
    assert response.status_code == 422
    assert "appears continuous" in response.json()["detail"]


def test_small_target_reports_skipped_mutual_information_without_crashing() -> None:
    response = client.post(
        "/api/dataset/analyze",
        files=_upload("feature,target\n1,no\n2,yes\n3,no\n"),
        data={"problem_type": "classification", "target_column": "target"},
    )
    assert response.status_code == 200
    features = response.json()["feature_analysis"]
    assert features["usable_target_rows"] == 3
    assert features["mutual_information"] == []
    assert "four usable target rows" in features["mutual_information_skipped_reason"]


def test_high_dimensional_correlation_is_bounded_and_omissions_are_reported() -> None:
    rows = 20
    dataframe = pd.DataFrame(
        {
            f"feature_{column}": np.arange(rows, dtype=float) * 2 + column / 10
            for column in range(MAX_CORRELATION_FEATURES + 5)
        }
    )
    dataframe["target"] = np.tile(["a", "b"], rows // 2)

    result = analyze_features(dataframe, "target", "classification")
    assert len(result["numerical_correlation_matrix"]) == MAX_CORRELATION_FEATURES
    assert len(result["correlation_features_omitted"]) == 5
    assert len(result["mutual_information"]) == MAX_CORRELATION_FEATURES + 5


def test_mutual_information_uses_reproducible_bounded_row_sample() -> None:
    rows = MAX_MUTUAL_INFORMATION_ROWS + 10
    dataframe = pd.DataFrame(
        {
            "feature": np.arange(rows, dtype=float),
            "target": np.tile(["no", "yes"], rows // 2),
        }
    )
    first = analyze_features(dataframe, "target", "classification")
    second = analyze_features(dataframe, "target", "classification")

    assert first["mutual_information_rows_sampled"] is True
    assert first["mutual_information_sampled_rows"] == MAX_MUTUAL_INFORMATION_ROWS
    assert first["mutual_information"] == second["mutual_information"]
