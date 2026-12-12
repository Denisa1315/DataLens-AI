import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def upload_csv(contents: str, filename: str = "data.csv") -> dict:
    return {"file": (filename, io.BytesIO(contents.encode("utf-8")), "text/csv")}


def test_health_and_inspect_valid_csv() -> None:
    assert client.get("/health").json() == {"status": "ok"}

    response = client.post(
        "/api/dataset/inspect",
        files=upload_csv("age,city\n25,Oslo\n30,Rome\n"),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["rows"] == 2
    assert body["columns_count"] == 2
    assert body["column_types"]["age"] == "int64"
    assert body["column_types"]["city"] in {"object", "str"}
    assert "city" in body["categorical_columns"]
    assert body["preview"][0] == {"age": 25, "city": "Oslo"}
    assert body["numerical_boxplot_statistics"]["age"]["q1"] == 26.25
    assert body["numerical_boxplot_statistics"]["age"]["q3"] == 28.75


@pytest.mark.parametrize(
    ("contents", "expected_detail"),
    [
        ("", "empty"),
        ("a,b\n", "no data rows"),
        ('a,b\n1,"unfinished\n', "parse CSV"),
    ],
)
def test_rejects_empty_and_malformed_csv(contents: str, expected_detail: str) -> None:
    response = client.post("/api/dataset/inspect", files=upload_csv(contents))
    assert response.status_code == 400
    assert expected_detail in response.json()["detail"]


def test_rejects_non_csv_upload() -> None:
    response = client.post(
        "/api/dataset/inspect", files=upload_csv("a\n1\n", filename="data.txt")
    )
    assert response.status_code == 415


def test_missing_values_duplicates_and_json_safe_infinity() -> None:
    response = client.post(
        "/api/dataset/analyze",
        files=upload_csv("feature,target\n1,yes\n1,yes\ninf,no\n,no\n"),
        data={"problem_type": "classification", "target_column": "target"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["quality"]["missing_values"]["feature"]["count"] == 1
    assert body["quality"]["duplicate_rows"] == 1
    assert body["quality"]["infinite_values"]["feature"] == 1
    assert body["target_analysis"]["missing_target_values"] == 0

    infinite_frame = pd.DataFrame({"value": [1.0, float("inf")]})
    serialized = client.post(
        "/api/dataset/inspect",
        files=upload_csv(infinite_frame.to_csv(index=False)),
    )
    assert serialized.status_code == 200
    assert serialized.json()["preview"][1]["value"] is None


def test_classification_imbalance_and_missing_targets() -> None:
    response = client.post(
        "/api/dataset/analyze",
        files=upload_csv(
            "feature,target\n1,yes\n2,yes\n3,yes\n4,no\n5,\n"
        ),
        data={"problem_type": "classification", "target_column": "target"},
    )
    assert response.status_code == 200
    body = response.json()
    target = body["target_analysis"]
    assert target["missing_target_values"] == 1
    assert target["majority_class"] == "yes"
    assert target["minority_class"] == "no"
    assert target["imbalance_ratio"] == 3.0
    assert body["feature_analysis"]["usable_target_rows"] == 4
    assert target["warnings"]


def test_regression_analysis_reports_distribution_and_features() -> None:
    response = client.post(
        "/api/dataset/analyze",
        files=upload_csv("x,target\n1,2\n2,4\n3,6\n4,8\n5,10\n"),
        data={"problem_type": "regression", "target_column": "target"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["target_analysis"]["distribution"]["mean"] == 6.0
    assert body["target_analysis"]["distribution"]["minimum"] == 2.0
    assert body["feature_analysis"]["usable_target_rows"] == 5
    assert body["feature_analysis"]["mutual_information"]


def test_constant_features_are_excluded_from_mutual_information() -> None:
    response = client.post(
        "/api/dataset/analyze",
        files=upload_csv(
            "constant,signal,target\n1,1,a\n1,2,a\n1,3,b\n1,4,b\n1,5,b\n"
        ),
        data={"problem_type": "classification", "target_column": "target"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "constant" in body["quality"]["constant_columns"]
    assert (
        "constant"
        in body["feature_analysis"]["constant_or_unusable_features_excluded"]
    )
    assert "constant" not in [
        item["feature"] for item in body["feature_analysis"]["mutual_information"]
    ]


@pytest.mark.parametrize(
    ("contents", "problem_type", "target", "detail"),
    [
        ("x,y\n1,a\n2,b\n", "classification", "missing", "not found"),
        ("x,y\n1,a\n2,a\n", "classification", "y", "constant"),
        ("x,y\n1,a\n2,b\n", "regression", "y", "numeric target"),
        ("x,y\n1,\n2,\n", "classification", "y", "no non-missing values"),
    ],
)
def test_invalid_targets_are_rejected(
    contents: str, problem_type: str, target: str, detail: str
) -> None:
    response = client.post(
        "/api/dataset/analyze",
        files=upload_csv(contents),
        data={"problem_type": problem_type, "target_column": target},
    )
    assert response.status_code == 422
    assert detail in response.json()["detail"]


def test_identical_target_feature_is_flagged_as_potential_leakage() -> None:
    response = client.post(
        "/api/dataset/analyze",
        files=upload_csv(
            "signal,target,target_copy\n1,low,low\n2,low,low\n3,high,high\n"
            "4,high,high\n5,high,high\n6,low,low\n"
        ),
        data={"problem_type": "classification", "target_column": "target"},
    )
    assert response.status_code == 200
    findings = response.json()["potential_leakage"]
    finding = next(item for item in findings if item["feature"] == "target_copy")
    assert "identical to the target" in finding["reason"]
    assert finding["risk_level"] == "high"
    assert finding["is_confirmed_leakage"] is False
