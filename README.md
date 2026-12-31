# WasteVision

WasteVision detects **plastic bottles, metal cans, and paper or cardboard** in photographs. Its local web interface draws a box around each detection, shows the confidence score, and simulates routing the item to a material bin. Users can also import labeled data, train a detector, and evaluate a model from the same interface.

This repository contains the team project's Python source, browser interface, and recorded evaluation results. The source runs separately from the original Windows bundle. **You can explore the interface and run the tests without model weights.** Predictions require a compatible checkpoint.

## What the model learned

The retained model is a YOLO11m detector. On the same 139 regression images, with both models evaluated at 960 pixels, V5 scored **39.8% mAP@50** compared with 39.2% for V4. The set was used during development, so this score describes a regression check, not performance on unseen waste streams.

| Category | Precision | Recall | AP@50 |
| --- | ---: | ---: | ---: |
| Plastic bottle | 55.6% | 45.8% | 42.7% |
| Metal can | 80.1% | 47.3% | 57.6% |
| Paper and cardboard | 25.5% | 23.5% | 19.0% |

Metal cans were the strongest category. Paper and cardboard had the lowest recall, so the detector missed many of those objects. The reported mAP averages detection precision across classes. It does not measure the percentage of photos correctly classified.

[Precision–recall curve](docs/BoxPR_curve.png) · [Confusion matrix](docs/confusion_matrix.png) · [Metrics and settings](docs/metrics.json)

### CPU and GPU comparison

The team ran the same 10 validation images once per device after a warm-up. Median time for the full prediction call was 639.6 ms on CPU and 75.2 ms on an NVIDIA GeForce RTX 5090 in FP32, an **8.5× speedup** on that machine. All 24 matched detections had identical boxes and labels. The timing includes image processing and rendering but excludes disk access and warm-up. This small benchmark does not establish parity on other devices or datasets.

## Try the source

From the repository root with Python 3.12, run the geometry and configuration tests using only the standard library.

```sh
python -m unittest discover -s tests -v
```

For the local interface, create an isolated environment on Windows using PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app/server.py
```

The server opens a browser on the loopback address, starting at port 8765. Use `--no-browser` to print the URL instead. The source uses the current interpreter. The portable launcher and the archived dependency lock describe the original Windows package, which included a private runtime.

### Run detection or train

1. For the original V5 model, place a trusted copy of `waste-v5-blend-medium.pt` in `models/`. Check its SHA-256 against [the registry](models/registry.json) before loading. The public repository excludes the checkpoint, runtime binaries, and raw photographs.
2. Alternatively, place an official [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics) checkpoint at `models/yolo11n.pt`. Import a labeled dataset in the Dataset tab, then train a model. Class IDs must be 0 for plastic bottles, 1 for metal cans and 2 for paper or cardboard. Review the [dataset importer](app/dataset.py) before preparing your archive.
3. Open **Detect & sort** and choose a local image. The command-line interface also exports a JSON file and an annotated JPEG.

```sh
python app/cli.py detect path/to/photo.jpg --output reports/prediction.json
```

The detector supports three narrow categories. It can miss objects or route an unsupported material incorrectly. The simulated bins do not define local recycling rules.

## Code guide

| Area | Entry points |
| --- | --- |
| Web interface and local API | [Browser UI](app/static/index.html), [HTTP server](app/server.py) |
| Predictions and sorting | [Detector](app/engine.py), [inference routines](app/inference_core.py) |
| Data and training | [Dataset preparation](app/dataset.py), [job management](app/jobs.py), [training and evaluation](app/worker.py) |
| Experiments | [Tiling geometry](app/tile_geometry.py), [model notes](MODEL_CARD.md) |

## License and credits

The application includes its original [GNU AGPL v3 license](LICENSE.txt) and [third-party notices](THIRD_PARTY_NOTICES.md). The notices document the full portable distribution and dataset provenance. Data and external dependencies retain their own terms.

