import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from defects.data import load_split
from defects.patchcore import PatchCore
from defects.pipeline import score
from defects.runtime import Inspector


@pytest.mark.parametrize("engine", ["onnxruntime", "openvino"])
def test_exported_model_agrees_with_torch(visa, exported, engine):
    torch.manual_seed(0)
    model, _ = PatchCore.load(exported, pretrained=False)
    samples = load_split(visa, "pcb1").test
    scores, maps = score(model, samples)
    inspector = Inspector(exported, engine=engine)
    for sample, expected, heat in zip(samples, scores, maps, strict=True):
        result = inspector.inspect(Image.open(sample.image).convert("RGB"))
        assert result.score == pytest.approx(expected, rel=1e-3)
        assert np.allclose(result.heat, heat, rtol=1e-2, atol=1e-2)


def test_int8_is_quantised_and_has_its_own_threshold(visa, exported):
    files = json.loads((exported / "card.json").read_text())["files"]
    assert files["model.onnx"]["threshold"] != files["model-int8.onnx"]["threshold"]
    assert (exported / "model-int8.onnx").stat().st_size < 0.5 * (exported / "model.onnx").stat().st_size
    inspector = Inspector(exported, "model-int8.onnx")
    for sample in load_split(visa, "pcb1").test:
        if sample.defective:
            assert inspector.inspect(Image.open(sample.image).convert("RGB")).defective


def test_tampered_model_is_rejected(exported, tmp_path):
    folder = shutil.copytree(exported, tmp_path / "copy")
    with open(folder / "model.onnx", "ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="does not match"):
        Inspector(folder)


def test_serving_code_does_not_import_torch():
    code = "import sys, defects.server; sys.exit(any(m in sys.modules for m in ('torch', 'timm', 'sklearn')))"
    assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 0
