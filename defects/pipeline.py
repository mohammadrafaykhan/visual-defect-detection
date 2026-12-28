"""Train a model on good parts and evaluate it on the untouched test set."""

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from defects import metrics
from defects.crop import Box, crop_box, fit_window, locate
from defects.data import Sample, load_image, load_mask, load_split
from defects.image import prepare
from defects.patchcore import Config, PatchCore, PatchFeatures
from defects.synthetic import add_defect

BATCH = 16


def photos(samples: list[Sample]) -> Iterator[Image.Image]:
    for sample in samples:
        with Image.open(sample.image) as image:
            yield image.convert("RGB")


def batches(samples: list[Sample], config: Config) -> Iterator[torch.Tensor]:
    for start in range(0, len(samples), BATCH):
        yield torch.stack(
            [load_image(sample.image, config.image_size, config.window) for sample in samples[start : start + BATCH]]
        )


def score(model: PatchCore, samples: list[Sample]) -> tuple[np.ndarray, np.ndarray]:
    results = [model.predict(batch) for batch in batches(samples, model.config)]
    return np.concatenate([scores for scores, _ in results]), np.concatenate([maps for _, maps in results])


def score_damaged(model: PatchCore, samples: list[Sample]) -> np.ndarray:
    """Score held-out good parts after adding a synthetic defect to each."""
    rng = np.random.default_rng(model.config.seed)
    scores = []
    for start in range(0, len(samples), BATCH):
        images = [
            prepare(add_defect(photo, locate(photo), rng), model.config.image_size, model.config.window)
            for photo in photos(samples[start : start + BATCH])
        ]
        scores.append(model.predict(torch.from_numpy(np.stack(images)))[0])
    return np.concatenate(scores)


def train(
    data: Path,
    category: str,
    output: Path,
    config: Config,
    false_reject_rate: float = 0.02,
    crop: bool = False,
    pretrained: bool = True,
) -> dict:
    split = load_split(data, category, seed=config.seed)
    if crop:
        config = replace(config, window=fit_window(photos(split.train)))
    features = PatchFeatures(config.backbone, pretrained)
    model = PatchCore.fit(batches(split.train, config), len(split.train), config, features)
    good_scores, _ = score(model, split.calibration)
    damaged_scores = score_damaged(model, split.calibration)
    labels = np.repeat([False, True], len(split.calibration))
    details = {
        "syntheticAuroc": metrics.ranking(labels, np.concatenate([good_scores, damaged_scores]))["auroc"],
        "category": category,
        "trainImages": len(split.train),
        "calibrationImages": len(split.calibration),
        "targetFalseRejectRate": false_reject_rate,
    }
    return model.save(output, metrics.threshold_for(good_scores, false_reject_rate), details)


def evaluate(data: Path, model_folder: Path, output: Path, examples: int = 6, pretrained: bool = True) -> dict:
    model, card = PatchCore.load(model_folder, pretrained)
    samples = load_split(data, card["category"], seed=model.config.seed).test
    scores, maps = score(model, samples)
    defective = np.array([sample.defective for sample in samples])
    boxes = [crop_box(photo, model.config.window) for photo in photos(samples)]
    masks = np.stack(
        [load_mask(sample, model.config.image_size, box) for sample, box in zip(samples, boxes, strict=True)]
    )
    report = {
        "category": card["category"],
        "bankSha256": card["bankSha256"],
        "threshold": card["threshold"],
        "image": metrics.ranking(defective, scores),
        "pixel": {**metrics.ranking(masks.ravel(), maps.ravel()), "aupro": metrics.aupro(masks, maps)},
        "decisions": metrics.decisions(defective, scores, card["threshold"]),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # The lowest-scoring defects are the most useful pictures: they are the escapes.
    hardest = [index for index in np.argsort(scores) if defective[index]][:examples]
    limits = (float(np.median(maps)), float(maps.max()))
    for rank, index in enumerate(hardest, 1):
        panel(samples[index], boxes[index], maps[index], masks[index], limits).save(output / f"hardest-{rank:02d}.png")
    return report


def panel(sample: Sample, box: Box, scores: np.ndarray, mask: np.ndarray, limits: tuple[float, float]) -> Image.Image:
    """Photo, labelled defect and model heatmap side by side."""
    with Image.open(sample.image) as image:
        photo = np.asarray(image.convert("RGB").crop(box).resize(mask.shape[::-1]), dtype=np.float32)
    low, high = limits
    heat = np.clip((scores - low) / max(high - low, 1e-6), 0, 1)[..., None]
    red = np.array([255, 32, 0], dtype=np.float32)
    labelled = np.where(mask[..., None], 0.4 * photo + 0.6 * red, photo)
    heated = photo * (1 - 0.8 * heat) + red * 0.8 * heat
    return Image.fromarray(np.concatenate([photo, labelled, heated], axis=1).astype(np.uint8))
