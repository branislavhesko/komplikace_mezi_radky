"""FastAPI inference server: loads the SpanNER checkpoint once and serves predictions over HTTP.

Run:
    uv run python -m src.inference.server --checkpoint models/gemma2_spanner.pth --host 0.0.0.0 --port 8000

or with uvicorn directly (configure via env vars):
    INFERENCE_CHECKPOINT=models/gemma2_spanner.pth uv run uvicorn src.inference.server:app --port 8000

Endpoints:
    GET  /health         -> {"status": "ok", "model_loaded": true, ...}
    POST /predict        {"text": "...", "threshold": 0.3?}      -> InferenceResult
    POST /predict_batch  {"texts": ["...", ...], "threshold": ?} -> {"results": [InferenceResult, ...]}

Point the NiceGUI app at it with `INFERENCE_URL=http://host:8000`.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference.inferencer import Inferencer

LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]

MAX_BATCH_TEXTS = int(os.environ.get("INFERENCE_MAX_BATCH_TEXTS", "256"))


class SpanOut(BaseModel):
    start: int
    end: int
    text: str
    label: str
    score: float


class PredictionOut(BaseModel):
    spans: list[SpanOut]
    class_probs: dict[str, float]
    predicted_class: str | None
    confidence: float
    n_windows: int
    predicted_improvement: str | None = None


class PredictRequest(BaseModel):
    text: str
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class PredictBatchRequest(BaseModel):
    texts: list[str]
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class PredictBatchResponse(BaseModel):
    results: list[PredictionOut]


def _settings() -> dict[str, Any]:
    return {
        "checkpoint": os.environ.get("INFERENCE_CHECKPOINT", str(REPO_ROOT / "models" / "gemma2_spanner.pth")),
        "device": os.environ.get("INFERENCE_DEVICE", "auto"),
        "dtype": os.environ.get("INFERENCE_DTYPE") or None,
        "threshold": float(os.environ["INFERENCE_THRESHOLD"]) if os.environ.get("INFERENCE_THRESHOLD") else None,
        "batch_size": int(os.environ.get("INFERENCE_BATCH_SIZE", "1")),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = _settings()
    LOGGER.info("Loading checkpoint %s on device=%s", settings["checkpoint"], settings["device"])
    app.state.inferencer = Inferencer.from_checkpoint(
        settings["checkpoint"],
        device=settings["device"],
        dtype=settings["dtype"],
        threshold=settings["threshold"],
        batch_size=settings["batch_size"],
    )
    app.state.checkpoint = settings["checkpoint"]
    LOGGER.info("Model loaded")
    yield
    app.state.inferencer = None


app = FastAPI(title="Komplikace mezi řádky · inference", lifespan=lifespan)


def _inferencer() -> Inferencer:
    inferencer = getattr(app.state, "inferencer", None)
    if inferencer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return inferencer


@app.get("/health")
def health() -> dict[str, Any]:
    inferencer = getattr(app.state, "inferencer", None)
    return {
        "status": "ok",
        "model_loaded": inferencer is not None,
        "checkpoint": getattr(app.state, "checkpoint", None),
        "device": str(inferencer.device) if inferencer else None,
        "threshold": inferencer.threshold if inferencer else None,
    }


# Plain `def` endpoints run in FastAPI's threadpool, so the event loop stays responsive during a forward
# pass; `Inferencer` serialises GPU access with its own lock.
@app.post("/predict", response_model=PredictionOut)
def predict(request: PredictRequest) -> dict[str, Any]:
    return _inferencer().predict(request.text, threshold=request.threshold).to_dict()


@app.post("/predict_batch", response_model=PredictBatchResponse)
def predict_batch(request: PredictBatchRequest) -> dict[str, Any]:
    if len(request.texts) > MAX_BATCH_TEXTS:
        raise HTTPException(status_code=413, detail=f"At most {MAX_BATCH_TEXTS} texts per request")
    results = _inferencer().predict_batch(request.texts, threshold=request.threshold)
    return {"results": [result.to_dict() for result in results]}


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Serve SpanNER inference over HTTP.")
    parser.add_argument("--checkpoint", default=None, help="defaults to $INFERENCE_CHECKPOINT or models/gemma2_spanner.pth")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    for flag, env in [
        ("checkpoint", "INFERENCE_CHECKPOINT"), ("device", "INFERENCE_DEVICE"), ("dtype", "INFERENCE_DTYPE"),
        ("threshold", "INFERENCE_THRESHOLD"), ("batch_size", "INFERENCE_BATCH_SIZE"),
    ]:
        if getattr(args, flag) is not None:
            os.environ[env] = str(getattr(args, flag))

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=args.host, port=args.port)
