"""Compare engines on the same machine: latency, agreement with torch, and test accuracy."""

import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from defects import metrics
from defects.crop import crop_box
from defects.data import load_mask, load_split
from defects.image import model_input
from defects.patchcore import PatchCore
from defects.pipeline import photos
from defects.runtime import Inspector

WARMUP, RUNS, BLOCKS = 5, 20, 3
VARIANTS = [("model.onnx", "onnxruntime"), ("model.onnx", "openvino"), ("model-int8.onnx", "onnxruntime")]
VARIANTS += [("model-int8.onnx", "openvino")]


def _load(folder: Path, file: str, engine: str) -> tuple:
    inspector = Inspector(folder, file, engine)
    return inspector.run, inspector.threshold


def benchmark(data: Path, folder: Path, output: Path) -> dict:
    model, card = PatchCore.load(folder)
    samples = load_split(data, card["category"], seed=model.config.seed).test
    size, window = model.config.image_size, model.config.window
    images, boxes, preprocessing = [], [], []
    for photo in photos(samples):
        start = time.perf_counter()
        boxes.append(crop_box(photo, window))
        images.append(model_input(photo, size, boxes[-1]))
        preprocessing.append(time.perf_counter() - start)

    def reference(image: np.ndarray) -> tuple[float, np.ndarray]:
        scores, maps = model.predict(torch.from_numpy(image[None]))
        return float(scores[0]), maps[0]

    engines = {"torch": lambda: (reference, card["threshold"])}
    for file, engine in VARIANTS:
        engines[f"{engine} {'int8' if 'int8' in file else 'fp32'}"] = partial(_load, folder, file, engine)

    # Only one engine exists at a time, because idle thread pools can spin and slow down the next one.
    # Repeating the whole round spreads slow moments on the machine across all of them.
    times = {name: [] for name in engines}
    for _ in range(BLOCKS):
        for name, load in engines.items():
            run, _ = load()
            for turn in range(WARMUP + RUNS):
                start = time.perf_counter()
                run(images[turn])
                if turn >= WARMUP:
                    times[name].append(1000 * (time.perf_counter() - start))
            del run
            time.sleep(0.5)

    defective = np.array([sample.defective for sample in samples])
    masks = np.stack([load_mask(sample, size, box) for sample, box in zip(samples, boxes, strict=True)])
    report = {"category": card["category"], "preprocessMs": 1000 * float(np.median(preprocessing)), "engines": {}}
    baseline = None
    for name, load in engines.items():
        run, threshold = load()
        results = [run(image) for image in images]
        scores = np.array([score for score, _ in results])
        baseline = scores if baseline is None else baseline
        decisions = metrics.decisions(defective, scores, threshold)
        report["engines"][name] = {
            "p50Ms": float(np.quantile(times[name], 0.5)),
            "p95Ms": float(np.quantile(times[name], 0.95)),
            "maxScoreDifference": float(np.abs(scores - baseline).max()),
            "auroc": metrics.ranking(defective, scores)["auroc"],
            "aupro": metrics.aupro(masks, np.stack([heat for _, heat in results])),
            "escapes": decisions["escapes"],
            "falseRejects": decisions["falseRejects"],
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
