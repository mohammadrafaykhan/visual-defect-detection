"""A tiny synthetic dataset in the VisA layout, so tests need no download."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 96


def _part(rng: np.random.Generator) -> np.ndarray:
    ramp = np.linspace(90, 150, SIDE)[None, :, None]
    return np.clip(ramp + rng.normal(0, 4, (SIDE, SIDE, 3)), 0, 255).astype(np.uint8)


def make_visa(root: Path) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for folder in ("Images/Normal", "Images/Anomaly", "Masks/Anomaly"):
        (root / "pcb1/Data" / folder).mkdir(parents=True)
    for number in range(30):
        name = f"pcb1/Data/Images/Normal/{number:04d}.png"
        Image.fromarray(_part(rng)).save(root / name)
        rows.append(["pcb1", "train" if number < 20 else "test", "normal", name, ""])
    for number in range(10):
        name, mask_name = (f"pcb1/Data/{kind}/Anomaly/{number:03d}.png" for kind in ("Images", "Masks"))
        pixels, mask = _part(rng), np.zeros((SIDE, SIDE), dtype=np.uint8)
        y, x = rng.integers(16, SIDE - 32, 2)
        pixels[y : y + 16, x : x + 16] = [230, 20, 20]
        mask[y : y + 16, x : x + 16] = 3  # VisA masks hold class ids, not 255
        Image.fromarray(pixels).save(root / name)
        Image.fromarray(mask).save(root / mask_name)
        rows.append(["pcb1", "test", "anomaly", name, mask_name])
    with open(root / "1cls.csv", "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([["object", "split", "label", "image", "mask"], *rows])
    return root
