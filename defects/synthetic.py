"""Synthetic defects on good parts, so settings can be chosen without real defects or the test set.

A small patch is copied from elsewhere on the same part, rotated and re-lit, as in CutPaste
(Li et al., CVPR 2021).
"""

import math

import numpy as np
from PIL import Image, ImageEnhance

from defects.crop import Box

AREA = (0.0005, 0.01)  # share of the photo, sampled log-uniformly


def add_defect(image: Image.Image, product: Box, rng: np.random.Generator) -> Image.Image:
    width, height = image.size
    area = math.exp(rng.uniform(math.log(AREA[0]), math.log(AREA[1]))) * width * height
    aspect = math.exp(rng.uniform(-1, 1))
    w = min(max(2, round(math.sqrt(area * aspect))), width // 2)
    h = min(max(2, round(math.sqrt(area / aspect))), height // 2)

    def position() -> tuple[int, int]:  # a point on the product
        return (
            int(rng.uniform(product[0], product[2])) - w // 2,
            int(rng.uniform(product[1], product[3])) - h // 2,
        )

    x, y = position()
    patch = ImageEnhance.Brightness(image.crop((x, y, x + w, y + h))).enhance(rng.uniform(0.6, 1.4))
    angle = rng.uniform(-45, 45)
    shape = Image.new("L", patch.size, 255).rotate(angle, expand=True)
    damaged = image.copy()
    damaged.paste(patch.rotate(angle, expand=True), position(), shape)
    return damaged
