"""Local API. POST a JPEG or PNG body to /predict."""
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .serving import MAX_BYTES, Predictor


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = Predictor(Path(os.getenv("EARTHWORM_BUNDLE", "models/deployment")))
    yield


app = FastAPI(title="Earthworm", version="1.0", lifespan=lifespan)


class ClassScore(BaseModel):
    label: str
    score: float


class Prediction(BaseModel):
    model_sha256: str
    predictions: list[ClassScore]


@app.get("/health")
def health(request: Request):
    return {"status": "ready", "model_sha256": request.app.state.predictor.version}


@app.post("/predict", response_model=Prediction, openapi_extra={"requestBody": {"required": True, "content": {
    t: {"schema": {"type": "string", "format": "binary"}} for t in ("image/jpeg", "image/png")
}}})
async def predict(request: Request):
    start = perf_counter()
    media = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media not in {"image/jpeg", "image/png"}:
        raise HTTPException(415, "Use image/jpeg or image/png")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Maximum request size is 8 MiB")
        data.extend(chunk)
    try:
        result = await run_in_threadpool(request.app.state.predictor.predict, bytes(data))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    top = result["predictions"][0]
    logging.getLogger("uvicorn.error").info(json.dumps({
        "event": "prediction", "model": result["model_sha256"], "label": top["label"],
        "score": top["score"], "elapsed_ms": round((perf_counter() - start) * 1000, 2),
    }))
    return result
