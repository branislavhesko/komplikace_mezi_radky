"""HTTP client for `src.inference.server` with the same `predict` / `predict_batch` interface as `Inferencer`.

Uses only the standard library and does not import torch, so a UI can run without the model stack:

    from src.inference.remote import RemoteInferencer

    inferencer = RemoteInferencer("http://localhost:8000")
    inferencer.health()
    result = inferencer.predict("...patient text...")   # -> InferenceResult
"""

from __future__ import annotations

import json
from typing import Any, Sequence
from urllib import error, request

from src.inference.schema import InferenceResult


class RemoteInferenceError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RemoteInferencer:
    def __init__(self, base_url: str, *, timeout: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> Any:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with request.urlopen(req, timeout=self.timeout if timeout is None else timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RemoteInferenceError(
                f"{method} {path} failed with HTTP {exc.code}: {detail}", status_code=exc.code
            ) from exc
        except (error.URLError, TimeoutError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            raise RemoteInferenceError(f"Cannot reach inference server at {self.base_url}: {reason}") from exc

    def health(self, *, timeout: float | None = None) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=timeout)

    def is_available(self, *, timeout: float | None = None) -> bool:
        """True if the server answers /health and reports a loaded model."""
        try:
            return bool(self.health(timeout=timeout).get("model_loaded"))
        except RemoteInferenceError:
            return False

    def predict(self, text: str, *, threshold: float | None = None) -> InferenceResult:
        data = self._request("POST", "/predict", {"text": text, "threshold": threshold})
        return InferenceResult.from_dict(data)

    def predict_batch(self, texts: Sequence[str], *, threshold: float | None = None) -> list[InferenceResult]:
        if not texts:
            return []
        try:
            data = self._request("POST", "/predict_batch", {"texts": list(texts), "threshold": threshold})
        except RemoteInferenceError as exc:
            if exc.status_code != 413 or len(texts) == 1:
                raise
            midpoint = len(texts) // 2
            first = self.predict_batch(texts[:midpoint], threshold=threshold)
            return first + self.predict_batch(texts[midpoint:], threshold=threshold)
        results = [InferenceResult.from_dict(item) for item in data["results"]]
        if len(results) != len(texts):
            raise RemoteInferenceError(f"Expected {len(texts)} results, got {len(results)}")
        return results
