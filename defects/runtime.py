"""Run an exported model with ONNX Runtime or OpenVINO. Needs neither torch nor the training code."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from defects.crop import Box, crop_box
from defects.image import model_input

Engine = Callable[[np.ndarray], tuple[float, np.ndarray]]


@dataclass(frozen=True)
class Inspection:
    score: float
    threshold: float
    box: Box  # the inspected window, in photo pixels
    heat: np.ndarray  # anomaly map of that window
    map_limit: float  # heat above this is rare on good parts

    @property
    def defective(self) -> bool:
        return self.score > self.threshold


class Inspector:
    def __init__(self, folder: Path, file: str = "model.onnx", engine: str = "onnxruntime", threads: int = 0):
        card = json.loads((folder / "card.json").read_text(encoding="utf-8"))
        entry = card["files"][file]
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"{file} does not match its card: {folder}")
        self.category: str = card["category"]
        self.size: int = card["config"]["image_size"]
        self.window = tuple(card["config"]["window"]) if card["config"]["window"] else None
        self.threshold: float = entry["threshold"]
        self.map_limit: float = entry["mapLimit"]
        self.run = self.engine(folder / file, engine, threads)

    @staticmethod
    def engine(path: Path, name: str, threads: int = 0) -> Engine:
        """Return a function from a (3, H, W) input to its score and heatmap; 0 threads means automatic."""
        if name == "onnxruntime":
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = threads
            session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            return lambda image: _result(session.run(["score", "map"], {"image": image[None]}))
        if name == "openvino":
            import openvino

            # CPUs with bf16 support would otherwise round distances and shift scores off their threshold.
            settings = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"} | (
                {"INFERENCE_NUM_THREADS": threads} if threads else {}
            )
            compiled = openvino.Core().compile_model(str(path), "CPU", settings)

            def run(image: np.ndarray) -> tuple[float, np.ndarray]:
                # A request per call keeps concurrent callers from sharing buffers.
                outputs = compiled.create_infer_request().infer([image[None]])
                return _result([outputs["score"], outputs["map"]])

            return run
        raise ValueError(f"unknown engine: {name}")

    def inspect(self, image: Image.Image) -> Inspection:
        box = crop_box(image, self.window)
        score, heat = self.run(model_input(image, self.size, box))
        return Inspection(score, self.threshold, box, heat, self.map_limit)


def _result(outputs: list[np.ndarray]) -> tuple[float, np.ndarray]:
    return float(outputs[0]), np.array(outputs[1])
