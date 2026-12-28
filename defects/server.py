"""HTTP API and demo page."""

import base64
import io
import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps

from defects.runtime import Inspection, Inspector

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 50_000_000
PAGE = Path(__file__).with_name("page.html")


def decode(body: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(body), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "image has too many pixels")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "body is not a readable JPEG or PNG") from error


def overlay(result: Inspection) -> str:
    """Red PNG whose opacity shows how far each pixel is above what good parts produce."""
    excess = np.clip((result.heat - result.map_limit) / (0.5 * result.map_limit), 0, 1)
    pixels = np.zeros((*excess.shape, 4), dtype=np.uint8)
    pixels[..., :3] = (255, 32, 0)
    pixels[..., 3] = np.where(excess > 0, 60 + 160 * excess, 0)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def create_app(inspector: Inspector) -> FastAPI:
    app = FastAPI(title="Visual defect detection")

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "category": inspector.category}

    def inspect(body: bytes) -> dict:
        start = time.perf_counter()
        image = decode(body)
        result = inspector.inspect(image)
        return {
            "defective": result.defective,
            "score": result.score,
            "threshold": result.threshold,
            "box": result.box,
            "imageSize": image.size,
            "milliseconds": 1000 * (time.perf_counter() - start),
            "heatmapPng": overlay(result),
        }

    @app.post("/inspect")
    async def inspect_photo(request: Request) -> dict:
        """Inspect a JPEG or PNG sent as the raw request body."""
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BYTES:
                raise HTTPException(413, "image is larger than 20 MB")
        return await run_in_threadpool(inspect, bytes(body))

    return app


def from_environment() -> FastAPI:
    """Application factory for uvicorn, configured by MODEL_DIR, MODEL_FILE and ENGINE."""
    return create_app(
        Inspector(
            Path(os.environ.get("MODEL_DIR", "/model")),
            os.environ.get("MODEL_FILE", "model.onnx"),
            os.environ.get("ENGINE", "onnxruntime"),
        )
    )
