# WasteVision V5 model card

The retained detector blends two YOLO11m checkpoints with an interpolation coefficient of 0.25. No new gradient steps were applied to the blend. The V6 application kept V5 after the later training runs did not meet the project's selection criteria. Experimental tiling and resolution strategies in the source are separate from this deployment.

The app uses whole-image prediction at 960 pixels with a default confidence threshold of 0.25, an IoU threshold of 0.7 and at most 100 detections. The precision–recall evaluation uses a lower confidence floor of 0.001 and at most 300 detections. See [the recorded settings](docs/metrics.json).

The 139-image evaluation uses the same historical subset for V4 and V5. The full 286-image test split was not scored as a single set in this release. Results may depend on object size, lighting, occlusion and capture conditions. The model is intended for demonstrations of detection and sorting.

The registry keeps the original model hash and inference settings and omits local training paths. The weights are separate. Only load checkpoints from trusted sources.
