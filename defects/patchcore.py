"""PatchCore: score each image patch by its distance to patches seen on good parts.

Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.
"""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

BLUR_KERNEL, BLUR_SIGMA = 33, 4.0


@dataclass(frozen=True)
class Config:
    backbone: str = "resnet18"
    image_size: int = 448
    window: tuple[int, int] | None = None  # crop around the product, in photo pixels
    bank_size: int = 2000
    max_candidates: int = 200_000  # patches sampled before the coreset search
    projection: int = 128
    seed: int = 0


class PatchFeatures(torch.nn.Module):
    """Mid-level backbone features, one vector per patch."""

    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(2, 3))
        self.eval().requires_grad_(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        fine, coarse = (F.avg_pool2d(level, 3, stride=1, padding=1) for level in self.backbone(images))
        coarse = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([fine, coarse], dim=1)


def coreset(patches: torch.Tensor, size: int, projection: int, generator: torch.Generator) -> torch.Tensor:
    """Greedy k-centre selection: indices of patches that cover the whole set."""
    if size >= len(patches):
        return torch.arange(len(patches))
    if projection < patches.shape[1]:
        patches = patches @ (torch.randn(patches.shape[1], projection, generator=generator) / projection**0.5)
    squares = patches.square().sum(dim=1)
    chosen = torch.empty(size, dtype=torch.long)
    index = int(torch.randint(len(patches), (1,), generator=generator))
    nearest = torch.full((len(patches),), torch.inf)
    for position in range(size):
        chosen[position] = index
        distance = squares + squares[index] - 2 * (patches @ patches[index])
        nearest = torch.minimum(nearest, distance)
        nearest[index] = -torch.inf
        index = int(nearest.argmax())
    return chosen


class PatchCore:
    def __init__(self, config: Config, features: PatchFeatures, bank: torch.Tensor):
        self.config = config
        self.features = features
        self.bank = bank

    @classmethod
    def fit(cls, batches: Iterable[torch.Tensor], images: int, config: Config, features: PatchFeatures) -> "PatchCore":
        """Build the bank from `images` good images, sampling patches per batch to bound memory."""
        generator = torch.Generator().manual_seed(config.seed)
        with torch.inference_mode():
            kept = []
            for batch in batches:
                found = features(batch).permute(0, 2, 3, 1).flatten(0, 2)
                quota = config.max_candidates * len(batch) // images
                kept.append(found[torch.randperm(len(found), generator=generator)[:quota]])
            patches = torch.cat(kept)
            bank = patches[coreset(patches, config.bank_size, config.projection, generator)].clone()
        return cls(config, features, bank)

    @torch.inference_mode()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return image scores (N,) and pixel score maps (N, H, W); higher is more anomalous."""
        features = self.features(images)
        count, _, height, width = features.shape
        patches = features.permute(0, 2, 3, 1).flatten(0, 2)
        distances = torch.cat([torch.cdist(part, self.bank).amin(dim=1) for part in patches.split(4096)])
        grid = distances.view(count, 1, height, width)
        maps = F.interpolate(grid, size=images.shape[-2:], mode="bilinear", align_corners=False)
        maps = gaussian_blur(maps, kernel_size=[BLUR_KERNEL] * 2, sigma=[BLUR_SIGMA] * 2)
        return grid.flatten(1).amax(dim=1).numpy(), maps[:, 0].numpy()

    def save(self, folder: Path, threshold: float, details: dict) -> dict:
        """Write the memory bank and a card that pins its hash, threshold and training details."""
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "bank.npy", self.bank.numpy())
        card = {
            "config": asdict(self.config),
            "threshold": threshold,
            "bankSha256": hashlib.sha256((folder / "bank.npy").read_bytes()).hexdigest(),
            **details,
        }
        (folder / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        return card

    @classmethod
    def load(cls, folder: Path, pretrained: bool = True) -> tuple["PatchCore", dict]:
        card = json.loads((folder / "card.json").read_text(encoding="utf-8"))
        if hashlib.sha256((folder / "bank.npy").read_bytes()).hexdigest() != card["bankSha256"]:
            raise ValueError(f"memory bank does not match its card: {folder}")
        config = Config(**card["config"])
        bank = torch.from_numpy(np.load(folder / "bank.npy"))
        return cls(config, PatchFeatures(config.backbone, pretrained), bank), card
