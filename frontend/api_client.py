import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")


class APIClientError(Exception):
    """Readable error returned when a DataLens backend request cannot complete."""


class DataLensAPIClient:
    def __init__(
        self,
        backend_url: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = (backend_url or os.getenv("BACKEND_URL", "http://localhost:8000")).rstrip("/")
        self.session = session or requests.Session()

    def inspect_dataset(self, content: bytes, filename: str) -> dict[str, Any]:
        return self._post_file("/api/dataset/inspect", content, filename, timeout=(5, 60))

    def analyze_dataset(
        self,
        content: bytes,
        filename: str,
        problem_type: str,
        target_column: str,
    ) -> dict[str, Any]:
        return self._post_file(
            "/api/dataset/analyze",
            content,
            filename,
            data={"problem_type": problem_type, "target_column": target_column},
            timeout=(5, 120),
        )

    def get_recommendations(self, statistical_analysis: dict[str, Any]) -> dict[str, Any]:
        return self._post_json(
            "/api/dataset/recommendations",
            statistical_analysis,
            timeout=(5, 45),
        )

    def _post_file(
        self,
        path: str,
        content: bytes,
        filename: str,
        *,
        data: dict[str, str] | None = None,
        timeout: tuple[int, int],
    ) -> dict[str, Any]:
        try:
            response = self.session.post(
                f"{self.base_url}{path}",
                files={"file": (filename, content, "text/csv")},
                data=data,
                timeout=timeout,
            )
            return self._parse_response(response)
        except requests.Timeout as error:
            raise APIClientError("The DataLens backend request timed out.") from error
        except requests.ConnectionError as error:
            raise APIClientError(
                f"Cannot connect to the DataLens backend at {self.base_url}."
            ) from error
        except requests.RequestException as error:
            raise APIClientError(f"Backend request failed: {error}") from error

    def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: tuple[int, int],
    ) -> dict[str, Any]:
        try:
            response = self.session.post(
                f"{self.base_url}{path}", json=payload, timeout=timeout
            )
            return self._parse_response(response)
        except requests.Timeout as error:
            raise APIClientError("The DataLens backend request timed out.") from error
        except requests.ConnectionError as error:
            raise APIClientError(
                f"Cannot connect to the DataLens backend at {self.base_url}."
            ) from error
        except requests.RequestException as error:
            raise APIClientError(f"Backend request failed: {error}") from error

    @staticmethod
    def _parse_response(response: requests.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except requests.JSONDecodeError as error:
            response.raise_for_status()
            raise APIClientError("The backend returned a non-JSON response.") from error

        if not response.ok:
            detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
            if isinstance(detail, list):
                message = "; ".join(
                    str(item.get("msg", item)) if isinstance(item, dict) else str(item)
                    for item in detail
                )
            else:
                message = str(detail)
            raise APIClientError(message)
        if not isinstance(payload, dict):
            raise APIClientError("The backend returned an unexpected response shape.")
        return payload
