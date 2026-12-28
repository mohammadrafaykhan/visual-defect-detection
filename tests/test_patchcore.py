import json

import numpy as np
import pytest
import torch

from defects.patchcore import Config, PatchCore, PatchFeatures, coreset
from defects.pipeline import evaluate, train

CONFIG = Config(image_size=96, bank_size=200)


def seeded_train(visa, output):
    torch.manual_seed(0)  # random backbone weights: tests never download any
    return train(visa, "pcb1", output, CONFIG, pretrained=False)


def test_coreset_covers_every_cluster():
    centres = torch.eye(5) * 100
    patches = centres.repeat_interleave(200, dim=0) + torch.randn(1000, 5, generator=torch.Generator().manual_seed(0))
    chosen = coreset(patches, 5, 128, torch.Generator().manual_seed(0))
    assert sorted(int(index) // 200 for index in chosen) == [0, 1, 2, 3, 4]


def test_coreset_has_no_duplicates_even_for_identical_patches():
    chosen = coreset(torch.ones(50, 4), 20, 128, torch.Generator().manual_seed(0))
    assert len(set(chosen.tolist())) == 20


def test_train_and_evaluate_find_and_localise_defects(visa, tmp_path):
    card = seeded_train(visa, tmp_path / "model")
    assert (card["trainImages"], card["calibrationImages"]) == (16, 4)
    torch.manual_seed(0)
    report = evaluate(visa, tmp_path / "model", tmp_path / "report", examples=2, pretrained=False)
    assert report["image"]["auroc"] > 0.95
    assert report["pixel"]["aupro"] > 0.8
    assert report["decisions"]["escapes"] == 0
    assert json.loads((tmp_path / "report/metrics.json").read_text()) == report
    assert len(list((tmp_path / "report").glob("hardest-*.png"))) == 2


def test_training_is_reproducible(visa, tmp_path):
    first, second = (seeded_train(visa, tmp_path / name) for name in ("a", "b"))
    assert first["bankSha256"] == second["bankSha256"]
    assert first["threshold"] == second["threshold"]


def test_tampered_bank_is_rejected(tmp_path):
    PatchCore(CONFIG, PatchFeatures("resnet18", pretrained=False), torch.zeros(4, 384)).save(tmp_path, 1.0, {})
    np.save(tmp_path / "bank.npy", np.ones((4, 384), dtype=np.float32))
    with pytest.raises(ValueError, match="does not match"):
        PatchCore.load(tmp_path, pretrained=False)


def test_cropped_model_learns_its_window_and_evaluates_in_it(visa, tmp_path):
    torch.manual_seed(0)
    card = train(visa, "pcb1", tmp_path / "model", CONFIG, crop=True, pretrained=False)
    assert card["config"]["window"] is not None
    torch.manual_seed(0)
    report = evaluate(visa, tmp_path / "model", tmp_path / "report", examples=1, pretrained=False)
    assert report["decisions"]["defects"] == 10
