"""Export a trained model to ONNX, and to INT8, with a threshold calibrated for each file."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from defects import metrics
from defects.data import load_image, load_split
from defects.patchcore import BLUR_KERNEL, BLUR_SIGMA, PatchCore
from defects.runtime import Inspector

CALIBRATION_IMAGES = 64  # good parts used to measure INT8 activation ranges
MAP_QUANTILE = 0.999  # pixels hotter than this on good parts are highlighted


class Graph(torch.nn.Module):
    """The whole of PatchCore for one image: backbone, nearest-patch search and heatmap."""

    def __init__(self, model: PatchCore):
        super().__init__()
        self.features = model.features
        self.size = model.config.image_size
        self.register_buffer("bank", model.bank.T.clone())
        self.register_buffer("bank_squares", model.bank.square().sum(dim=1))
        offsets = torch.arange(BLUR_KERNEL, dtype=torch.float32) - BLUR_KERNEL // 2
        kernel = torch.exp(-0.5 * (offsets / BLUR_SIGMA).square())
        self.register_buffer("kernel", (kernel / kernel.sum()).view(1, 1, 1, -1))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(image)
        patches = features.flatten(2).squeeze(0).T
        squares = patches.square().sum(dim=1, keepdim=True) + self.bank_squares
        nearest = (squares - 2 * patches @ self.bank).amin(dim=1).clamp(min=0).sqrt()
        grid = nearest.view(1, 1, *features.shape[-2:])
        heat = F.interpolate(grid, size=(self.size, self.size), mode="bilinear", align_corners=False)
        pad = BLUR_KERNEL // 2
        heat = F.conv2d(F.pad(heat, (pad, pad, pad, pad), mode="reflect"), self.kernel)
        return nearest.amax(), F.conv2d(heat, self.kernel.transpose(2, 3))[0, 0]


class GoodParts(CalibrationDataReader):
    def __init__(self, images: list[np.ndarray]):
        self.images = iter(images)

    def get_next(self) -> dict[str, np.ndarray] | None:
        image = next(self.images, None)
        return None if image is None else {"image": image[None]}


def export(data: Path, folder: Path, pretrained: bool = True) -> dict:
    """Write model.onnx and model-int8.onnx next to the memory bank and record both in the card."""
    model, card = PatchCore.load(folder, pretrained)
    config = model.config
    example = torch.zeros(1, 3, config.image_size, config.image_size)
    torch.onnx.export(
        Graph(model).eval(),
        (example,),
        str(folder / "model.onnx"),
        input_names=["image"],
        output_names=["score", "map"],
        opset_version=17,
        dynamo=False,
    )
    calibration = load_split(data, card["category"], seed=config.seed).calibration
    images = [load_image(sample.image, config.image_size, config.window).numpy() for sample in calibration]
    # Only the backbone goes to INT8: the distance search decides the score and stays in float.
    graph = onnx.load(folder / "model.onnx").graph
    backbone = [node.name for node in graph.node if node.op_type == "Conv" and "/features/" in node.name]
    if not backbone:
        raise RuntimeError("no backbone convolutions found in the exported graph")
    quantize_static(
        folder / "model.onnx",
        folder / "model-int8.onnx",
        GoodParts(images[:CALIBRATION_IMAGES]),
        quant_format=QuantFormat.QDQ,
        nodes_to_quantize=backbone,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        # CPUs without VNNI add INT8 products in 16 bits; 7-bit weights keep those sums from saturating.
        reduce_range=True,
    )
    card["files"] = {}
    for name in ("model.onnx", "model-int8.onnx"):
        card["files"][name] = {"sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest()}
        run = Inspector.engine(folder / name, "onnxruntime")
        results = [run(image) for image in images]
        card["files"][name] |= {
            "threshold": metrics.threshold_for(
                np.array([score for score, _ in results]), card["targetFalseRejectRate"]
            ),
            "mapLimit": float(np.quantile(np.stack([heat for _, heat in results]), MAP_QUANTILE)),
        }
    (folder / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card
