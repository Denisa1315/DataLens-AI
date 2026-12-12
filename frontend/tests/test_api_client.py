import json

import pytest
import requests

from frontend.api_client import APIClientError, DataLensAPIClient


class FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self.ok = status_code < 400
        self._content = json.dumps(payload).encode("utf-8")

    def json(self) -> object:
        return json.loads(self._content)

    def raise_for_status(self) -> None:
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, response: FakeResponse | None = None) -> None:
        self.response = response or FakeResponse(200, {"ok": True})
        self.request: dict | None = None

    def post(self, url: str, **kwargs: object) -> FakeResponse:
        self.request = {"url": url, **kwargs}
        return self.response

def test_inspect_sends_multipart_csv_to_backend() -> None:
    session = FakeSession(FakeResponse(200, {"rows": 3}))
    client = DataLensAPIClient("http://api.example/", session=session)

    result = client.inspect_dataset(b"a,b\n1,2\n", "sample.csv")

    assert result == {"rows": 3}
    assert session.request is not None
    assert session.request["url"] == "http://api.example/api/dataset/inspect"
    assert session.request["files"]["file"] == (
        "sample.csv",
        b"a,b\n1,2\n",
        "text/csv",
    )


def test_analysis_sends_problem_type_and_target() -> None:
    session = FakeSession(FakeResponse(200, {"analysis": True}))
    client = DataLensAPIClient("http://api.example", session=session)

    client.analyze_dataset(b"x,y\n1,no\n", "sample.csv", "classification", "y")

    assert session.request["url"].endswith("/api/dataset/analyze")
    assert session.request["data"] == {
        "problem_type": "classification",
        "target_column": "y",
    }


def test_recommendations_sends_json_payload() -> None:
    session = FakeSession(FakeResponse(200, {"ai_availability": {"status": "available"}}))
    client = DataLensAPIClient("http://api.example", session=session)

    response = client.get_recommendations({"problem_type": "regression"})

    assert response["ai_availability"]["status"] == "available"
    assert session.request["url"].endswith("/api/dataset/recommendations")
    assert session.request["json"] == {"problem_type": "regression"}


def test_backend_validation_error_is_presented_as_readable_message() -> None:
    session = FakeSession(
        FakeResponse(422, {"detail": [{"msg": "Target is invalid."}]})
    )
    client = DataLensAPIClient("http://api.example", session=session)

    with pytest.raises(APIClientError, match="Target is invalid"):
        client.inspect_dataset(b"x\n", "sample.csv")


def test_backend_timeout_is_translated_to_user_facing_error() -> None:
    class TimeoutSession(FakeSession):
        def post(self, url: str, **kwargs: object) -> FakeResponse:
            raise requests.Timeout("slow")

    client = DataLensAPIClient("http://api.example", session=TimeoutSession())

    with pytest.raises(APIClientError, match="timed out"):
        client.inspect_dataset(b"x\n", "sample.csv")
