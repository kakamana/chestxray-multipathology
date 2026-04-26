"""FastAPI for the synthetic chest-x-ray multi-pathology demo.

Endpoints:
    GET  /health
    POST /classify   - multi-label classification + saliency

Every response includes the non-clinical disclaimer.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from chestxray import PATHOLOGIES

app = FastAPI(
    title="Chest X-Ray Multi-Pathology (synthetic) - research demo",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "Research demonstration on synthetic images, NOT for diagnostic use. "
    "Do not use this output to inform any clinical or patient-care decision."
)


class ClassifyRequest(BaseModel):
    image_b64: str = Field(..., description="Base64-encoded PNG/JPG of a chest-x-ray-style image")


class ClassifyResponse(BaseModel):
    pathologies: dict[str, float]
    attention_map_b64: str
    disclaimer: str = DISCLAIMER


def _decode_image(b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw)).convert("L")
        return np.asarray(img, dtype=np.uint8)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}") from exc


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    img = _decode_image(req.image_b64)
    try:
        # from chestxray.serve import classify_image
        # result = classify_image(img)
        # Stub response so the API is runnable before the model artifact exists.
        result = {
            "pathologies": {
                "cardiomegaly": 0.31,
                "edema": 0.18,
                "consolidation": 0.42,
                "atelectasis": 0.27,
                "pleural_effusion": 0.09,
            },
            "attention_map_b64": _placeholder_attention(),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Validate pathology coverage.
    missing = set(PATHOLOGIES) - set(result["pathologies"].keys())
    if missing:
        raise HTTPException(status_code=500, detail=f"Missing labels: {missing}")
    return ClassifyResponse(**result)


def _placeholder_attention() -> str:
    """Tiny grey 64x64 PNG so the UI overlay is non-empty in stub mode."""
    arr = (np.random.default_rng(0).random((64, 64)) * 80).astype("uint8")
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
