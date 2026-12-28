"""Train and export a model on synthetic parts: python tests/smoke_model.py OUTPUT."""

import shutil
import sys
import tempfile
from pathlib import Path

from synthetic_visa import make_visa

from defects.export import export
from defects.patchcore import Config
from defects.pipeline import train

output = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as folder:
    data = make_visa(Path(folder))
    train(data, "pcb1", output, Config(image_size=96, bank_size=200), crop=True)
    export(data, output)
    shutil.copy(data / "pcb1/Data/Images/Anomaly/000.png", output / "defect.png")
