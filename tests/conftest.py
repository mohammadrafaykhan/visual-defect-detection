import pytest
import torch
from synthetic_visa import make_visa

from defects.export import export
from defects.patchcore import Config
from defects.pipeline import train


@pytest.fixture(scope="session")
def visa(tmp_path_factory):
    return make_visa(tmp_path_factory.mktemp("visa"))


@pytest.fixture(scope="session")
def exported(visa, tmp_path_factory):
    """A cropped model with random backbone weights, exported to ONNX and INT8."""
    folder = tmp_path_factory.mktemp("exported")
    for step in (
        lambda: train(visa, "pcb1", folder, Config(image_size=96, bank_size=200), crop=True, pretrained=False),
        lambda: export(visa, folder, pretrained=False),
    ):
        torch.manual_seed(0)
        step()
    return folder
