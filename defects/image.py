"""Photo to model input, shared by training and serving, without a torch dependency."""

import numpy as np
from PIL import Image

from defects.crop import Box, crop_box

MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


def model_input(image: Image.Image, size: int, box: Box) -> np.ndarray:
    """Crop, resize and normalise an RGB photo to (3, size, size)."""
    pixels = np.asarray(image.crop(box).resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    return np.ascontiguousarray(((pixels / 255 - MEAN) / STD).transpose(2, 0, 1))


def prepare(image: Image.Image, size: int, window: tuple[int, int] | None = None) -> np.ndarray:
    return model_input(image, size, crop_box(image, window))
