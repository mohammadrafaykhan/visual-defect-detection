import numpy as np
import pytest
from PIL import Image

from defects.data import Sample, load_image, load_mask, load_split


def test_split_keeps_calibration_out_of_training_and_test(visa):
    split = load_split(visa, "pcb1")
    train, calibration, test = ({s.image for s in part} for part in (split.train, split.calibration, split.test))
    assert (len(train), len(calibration), len(test)) == (16, 4, 20)
    assert not train & calibration and not (train | calibration) & test
    assert not any(s.defective for s in split.train + split.calibration)


def test_split_is_reproducible_and_depends_on_seed(visa):
    assert load_split(visa, "pcb1", seed=1) == load_split(visa, "pcb1", seed=1)
    assert load_split(visa, "pcb1", seed=1).train != load_split(visa, "pcb1", seed=2).train


def test_unknown_category_is_an_error(visa):
    with pytest.raises(ValueError, match="candle"):
        load_split(visa, "candle")


def test_defective_training_image_is_an_error(tmp_path):
    (tmp_path / "1cls.csv").write_text("object,split,label,image,mask\npcb1,train,anomaly,a.png,m.png\n")
    with pytest.raises(ValueError, match="training split"):
        load_split(tmp_path, "pcb1")


def test_image_is_normalised(visa):
    image = load_image(load_split(visa, "pcb1").train[0].image, 64)
    assert image.shape == (3, 64, 64)
    assert abs(float(image.mean())) < 1


def test_single_pixel_defect_survives_resizing(tmp_path):
    mask = np.zeros((1000, 1500), dtype=np.uint8)
    mask[501, 733] = 1
    Image.fromarray(mask).save(tmp_path / "mask.png")
    assert load_mask(Sample(tmp_path / "x.jpg", True, tmp_path / "mask.png"), 224).any()


def test_defective_sample_needs_a_mask(tmp_path):
    with pytest.raises(ValueError, match="without a mask"):
        load_mask(Sample(tmp_path / "x.jpg", True), 32)
