import numpy as np
from PIL import Image

from defects.synthetic import add_defect


def test_defect_is_small_reproducible_and_leaves_the_original_alone():
    pixels = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    for seed in range(20):
        first, second = (
            np.asarray(add_defect(image, (100, 80, 300, 220), np.random.default_rng(seed))) for _ in range(2)
        )
        changed = (first != pixels).any(axis=2).mean()
        assert np.array_equal(first, second)
        assert 0 < changed < 0.02
    assert np.array_equal(np.asarray(image), pixels)
