"""Find the product on a plain background and cut a fixed-size window around it.

The window size is learned from good training photos and then stays constant, so every
product reaches the model at the same scale.
"""

from collections.abc import Iterable

import numpy as np
from PIL import Image
from scipy import ndimage

Box = tuple[int, int, int, int]  # left, top, right, bottom
SCALE = 8  # locate on a reduced photo; the margin absorbs the rounding
MARGIN = 0.1


def locate(image: Image.Image) -> Box:
    """Return the bounding box of the largest object that differs from the photo's border."""
    width, height = image.size
    small = image.convert("RGB").resize((max(1, width // SCALE), max(1, height // SCALE)), Image.Resampling.BOX)
    pixels = np.asarray(small, dtype=np.float32)
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    background = np.median(border, axis=0)
    distance = np.linalg.norm(pixels - background, axis=2)
    # The upper quartile ignores a product that touches up to a quarter of the border.
    limit = max(30.0, 2 * float(np.quantile(np.linalg.norm(border - background, axis=1), 0.75)))
    # Padding keeps the closing from eroding a product at the edge of the photo.
    closed = ndimage.binary_closing(np.pad(distance > limit, 2, mode="edge"), iterations=2)[2:-2, 2:-2]
    labels, count = ndimage.label(closed, structure=np.ones((3, 3)))
    if count == 0:
        return 0, 0, width, height
    largest = int(np.argmax(np.bincount(labels.ravel())[1:]))
    rows, columns = ndimage.find_objects(labels)[largest]
    x, y = width / small.width, height / small.height
    return round(columns.start * x), round(rows.start * y), round(columns.stop * x), round(rows.stop * y)


def fit_window(images: Iterable[Image.Image]) -> tuple[int, int]:
    """Window (width, height) that holds nearly every training product plus a margin."""
    boxes = np.array([locate(image) for image in images])
    extent = np.quantile(boxes[:, 2:] - boxes[:, :2], 0.99, axis=0) * (1 + MARGIN)
    return int(extent[0]), int(extent[1])


def crop_box(image: Image.Image, window: tuple[int, int] | None) -> Box:
    """Place the window on the product, shifted where needed to stay inside the photo."""
    if window is None:
        return 0, 0, *image.size
    left, top, right, bottom = locate(image)
    width, height = min(window[0], image.width), min(window[1], image.height)
    x = min(max((left + right - width) // 2, 0), image.width - width)
    y = min(max((top + bottom - height) // 2, 0), image.height - height)
    return x, y, x + width, y + height
