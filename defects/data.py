"""VisA samples, splits and image loading."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from defects.crop import Box
from defects.image import prepare


@dataclass(frozen=True)
class Sample:
    image: Path
    defective: bool
    mask: Path | None = None


@dataclass(frozen=True)
class Split:
    train: list[Sample]  # good parts the model learns from
    calibration: list[Sample]  # good parts held out to set the threshold
    test: list[Sample]  # the official VisA test set, never used for a decision


def load_split(root: Path, category: str, calibration_fraction: float = 0.2, seed: int = 0) -> Split:
    """Read the official one-class split and hold out part of its training set for calibration."""
    good: list[Sample] = []
    test: list[Sample] = []
    with open(root / "1cls.csv", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["object"] != category:
                continue
            defective = row["label"] != "normal"
            mask = root / row["mask"] if row["mask"] else None
            sample = Sample(root / row["image"], defective, mask)
            if row["split"] == "test":
                test.append(sample)
            elif defective:
                raise ValueError(f"defective image in the training split: {sample.image}")
            else:
                good.append(sample)
    if not good or not test:
        raise ValueError(f"category {category!r} is not in {root / '1cls.csv'}")

    good.sort(key=lambda sample: sample.image.as_posix())
    random.Random(seed).shuffle(good)
    held_out = max(1, round(len(good) * calibration_fraction))
    if held_out >= len(good):
        raise ValueError("calibration_fraction leaves no training images")
    return Split(train=good[held_out:], calibration=good[:held_out], test=test)


def load_image(path: Path, size: int, window: tuple[int, int] | None = None) -> torch.Tensor:
    """Load an image as a normalised (3, size, size) tensor."""
    with Image.open(path) as image:
        return torch.from_numpy(prepare(image.convert("RGB"), size, window))


def load_mask(sample: Sample, size: int, box: Box | None = None) -> np.ndarray:
    """Load a boolean defect mask; a pixel is defective if any source pixel under it is."""
    if sample.mask is None:
        if sample.defective:
            raise ValueError(f"defective sample without a mask: {sample.image}")
        return np.zeros((size, size), dtype=bool)
    with Image.open(sample.mask) as image:
        source = (np.asarray(image) > 0).astype(np.float32)
    if source.ndim == 3:
        source = source.max(axis=2)
    # Box averaging keeps hairline defects that nearest-neighbour resizing would drop.
    return np.asarray(Image.fromarray(source).resize((size, size), Image.Resampling.BOX, box=box)) > 0
