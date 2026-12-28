import numpy as np
import pytest
from PIL import Image

from defects.crop import crop_box, fit_window, locate
from defects.data import Sample, load_mask


def photo(left: int, top: int, width: int = 200, height: int = 120) -> Image.Image:
    pixels = np.random.default_rng(0).normal((30, 120, 60), 5, (480, 800, 3)).clip(0, 255).astype(np.uint8)
    pixels[top : top + height, left : left + width] = (40, 60, 160)
    pixels[10:20, 10:20] = 255  # a speck of dust must not be mistaken for the product
    return Image.fromarray(pixels)


def test_locate_finds_the_product_within_one_reduced_pixel():
    assert locate(photo(304, 160)) == pytest.approx((304, 160, 504, 280), abs=16)


def test_blank_photo_falls_back_to_the_whole_frame():
    assert locate(Image.new("RGB", (800, 480), (30, 120, 60))) == (0, 0, 800, 480)


def test_window_has_constant_size_and_contains_the_product():
    window = fit_window(photo(left, 160) for left in (200, 300, 400))
    for left, top in ((304, 160), (0, 0), (600, 360)):
        x0, y0, x1, y1 = crop_box(photo(left, top), window)
        assert (x1 - x0, y1 - y0) == window
        assert x0 <= left and y0 <= top and x1 >= left + 200 and y1 >= top + 120
        assert x0 >= 0 and y0 >= 0 and x1 <= 800 and y1 <= 480


def test_mask_is_cropped_with_the_photo(tmp_path):
    mask = np.zeros((480, 800), dtype=np.uint8)
    mask[200:220, 400:420] = 1
    Image.fromarray(mask).save(tmp_path / "mask.png")
    sample = Sample(tmp_path / "x.jpg", True, tmp_path / "mask.png")
    cropped = load_mask(sample, 100, (400, 200, 500, 300))
    assert cropped[:20, :20].all() and cropped.sum() == 400
