# Visual Defect Detection

> Find product defects with a model that has only ever seen good parts:
> - It rejects a defective part and shows where the defect is.
> - Settings and thresholds are chosen on good parts only, never on the test set.
> - It inspects a photo on a laptop CPU, with no GPU and no PyTorch in the serving image.

![Detections](docs/images/detections.jpg)

*Circuit boards from the VisA test set. The last row is a defect the model missed.*

Factories have thousands of photos of good parts and very few of each defect. This project learns
what good looks like from 724 photos of a circuit board, then flags anything that does not match.

## Results

Measured on the official VisA test set for `pcb3`: 100 defective and 101 good boards.

| Measure | Result |
|---|---|
| Image AUROC | **0.982** |
| Localisation (AUPRO, up to 30% false positive rate) | **0.905** |
| Defects missed | 19 of 100 (95% interval 13–28%) |
| Good boards rejected | 2 of 101 (95% interval 0.5–7%) |

Missed defects are small ones. All 25 of the largest defects are caught; 8 of the 25 smallest, each
under 0.2% of the photo, are missed.

| Defect type | Caught |
|---|---|
| Bent | 20 of 20 |
| Scratch | 22 of 25 |
| Melt | 35 of 43 |
| Missing part | 11 of 20 |

*Some boards have more than one defect type, so the rows add up to more than 100.*

### Speed on a laptop CPU

Intel Core i7-10850H, one photo at a time, 60 runs per engine. Reading and cropping the photo adds
about 19 ms.

| Engine | Median | 95th percentile | Missed | Good rejected | AUPRO |
|---|---|---|---|---|---|
| PyTorch | 145 ms | 163 ms | 19 | 2 | 0.905 |
| ONNX Runtime | 84 ms | 93 ms | 19 | 2 | 0.905 |
| OpenVINO | 59 ms | 70 ms | 19 | 2 | 0.905 |
| ONNX Runtime, INT8 | 62 ms | 73 ms | 19 | 4 | 0.882 |
| **OpenVINO, INT8** | **44 ms** | **57 ms** | 18 | 3 | 0.885 |

## How it works

![Architecture](docs/architecture.svg)

- **Crop:** the board is located against its background and cut out with a window of constant size.
- **Features:** a pretrained ResNet-18 describes each small patch of the photo.
- **Memory bank:** training keeps the 2,000 patches that best cover everything seen on good boards.
- **Score:** a new patch is scored by its distance to the closest patch in the bank. The highest
  score decides the board; all the scores together form the heatmap.

The method is [PatchCore](https://arxiv.org/abs/2106.08265), implemented here from the paper.

## What it demonstrates

| Capability | How |
|---|---|
| **Anomaly detection** | PatchCore with greedy coreset selection, trained without a single defect ([ADR 0001](docs/adr/0001-learn-from-good-parts.md)) |
| **Honest evaluation** | Settings chosen with synthetic defects, threshold set on held-out good parts, confidence intervals, equal weight for small and large defects ([ADR 0002](docs/adr/0002-choices-without-the-test-set.md)) |
| **Error analysis** | Misses broken down by size and type, which led to a higher resolution and a product crop: 56 misses became 19 ([ADR 0003](docs/adr/0003-resolution-and-crop.md)) |
| **Optimisation** | One ONNX graph for the whole method, OpenVINO, and INT8 quantisation that keeps its accuracy on older CPUs ([ADR 0004](docs/adr/0004-export-and-int8.md)) |
| **Serving** | FastAPI, a browser demo, input limits, and a non-root container without PyTorch |
| **Reproducibility** | Seeded training, and SHA-256 checks that tie every model file to its card |

## Demo

![Demo](docs/images/demo.jpg)

## Quickstart

**Prerequisites:** Python 3.12+. No GPU is needed; training takes about three minutes on a laptop.

```powershell
# 1. Python environment
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements-dev.txt

# 2. One VisA category: 155 MB, read out of the 1.9 GB archive with range requests
python -m defects fetch pcb3

# 3. Train on good boards, then evaluate on the test set
python -m defects train pcb3 --crop
python -m defects evaluate pcb3 --crop

# 4. Export to ONNX and INT8, and compare the engines
python -m defects export pcb3 --crop
python -m defects benchmark pcb3 --crop

# 5. Demo at http://127.0.0.1:8000
python -m defects serve pcb3 --crop --engine openvino --file model-int8.onnx
```

Or serve the exported model from a container:

```powershell
docker build --tag defects .
docker run --publish 8000:8000 --volume "${PWD}/models/pcb3-448-crop:/model:ro" defects
```

### API

`POST /inspect` takes a JPEG or PNG as the request body, up to 20 MB:

```powershell
curl.exe --data-binary "@board.jpg" http://127.0.0.1:8000/inspect
```

| Field | Meaning |
|---|---|
| `defective` | Whether the score is above the threshold |
| `score`, `threshold` | The highest patch distance, and the limit set on good parts |
| `box` | The inspected window in photo pixels: left, top, right, bottom |
| `heatmapPng` | Base64 PNG overlay for that window |
| `imageSize`, `milliseconds` | Photo size, and total processing time |

## Tests and CI

```powershell
ruff check . ; ruff format --check . ; pytest
```

The suite needs no download: it draws its own small dataset and uses random backbone weights. It covers:
- the data split, masks, crop, and archive reader;
- the metrics, including that a missed small defect counts as much as a large one;
- training: reproducibility, detection, and localisation;
- both engines against PyTorch, INT8, and rejection of tampered model files;
- the API: bad uploads, size limits, and rotated phone photos.

GitHub Actions runs lint, format, and tests on Python 3.12 and 3.13. It also builds the container
and sends it a defective photo.

## Project layout

```
defects/       crop, data, PatchCore, metrics, export, runtime, benchmark, API and demo page
tests/         unit and end-to-end tests on a synthetic dataset
docs/          architecture diagram, ADRs, images
```

## Design decisions

- [ADR 0001](docs/adr/0001-learn-from-good-parts.md): learn from good parts with PatchCore
- [ADR 0002](docs/adr/0002-choices-without-the-test-set.md): make every choice without the test set
- [ADR 0003](docs/adr/0003-resolution-and-crop.md): higher resolution and a product crop
- [ADR 0004](docs/adr/0004-export-and-int8.md): one ONNX graph, and INT8 for CPUs without VNNI

## Credits

- **Photos:** [VisA dataset](https://github.com/amazon-science/spot-diff) by Zou et al., Amazon,
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photos in this
  README are cropped and overlaid with labels and heatmaps.
- **Method:** Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265), CVPR 2022.
- **Backbone:** ResNet-18 weights from [timm](https://huggingface.co/timm/resnet18.a1_in1k), Apache 2.0.
- **Code:** [MIT](LICENSE).
