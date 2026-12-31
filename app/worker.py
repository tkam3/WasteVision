"""Training, evaluation and dataset jobs in an isolated local process."""
import csv
import hashlib
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from config import ROOT, DATA, MODELS, REPORTS, CLASSES, STATE, setup, read_json, write_json, registry, deployment_image_size, deployment_variant, native_deployment_profile
from runtime_device import execution_device

def emit(message, progress=None, **extra):
    event = {"message": message, **extra}
    if progress is not None:
        event["progress"] = progress
    print("@@WV@@" + json.dumps(event, ensure_ascii=True), flush=True)

def fingerprint():
    digest = hashlib.sha256()
    for path in sorted(DATA.rglob("*.txt")):
        digest.update(str(path.relative_to(DATA)).encode())
        digest.update(path.read_bytes())
    manifest = read_json(DATA / "manifest.json", {})
    digest.update(json.dumps(manifest, sort_keys=True).encode())
    return digest.hexdigest()

def prepare_ml():
    setup()
    import torch
    import matplotlib
    from ultralytics import settings
    from ultralytics.utils import USER_CONFIG_DIR
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # No telemetry, cloud logging, online integrations or automatic installs.
    switches = {key: False for key in ("sync", "hub", "mlflow", "wandb", "comet", "clearml",
                                       "dvc", "neptune", "raytune", "tensorboard") if key in settings}
    settings.update(switches)
    # Ultralytics looks for Arial.ttf. Bundle a locally installed redistributable font.
    font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    font_dir = USER_CONFIG_DIR
    font_dir.mkdir(parents=True, exist_ok=True)
    for name in ("Arial.ttf", "Arial.Unicode.ttf"):
        target = font_dir / name
        if not target.exists():
            shutil.copy2(font, target)
    from ultralytics import YOLO
    return YOLO

def dataset_config(folder):
    """Generate absolute paths for this process; stored dataset remains relocatable."""
    import yaml
    source = DATA / "dataset.yaml"
    if not source.exists():
        raise ValueError("Prepare or import a valid dataset before training.")
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["path"] = str(DATA.resolve())
    config.pop("download", None)
    target = folder / "dataset.local.yaml"
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return str(target)

def model_metrics(metrics):
    box = metrics.box
    per_class = []
    indices = list(getattr(box, "ap_class_index", []))
    for position, index in enumerate(indices):
        index = int(index)
        p, r, ap50, ap = box.class_result(position)
        per_class.append({"class_name": metrics.names[index], "precision": float(p), "recall": float(r),
                          "map50": float(ap50), "map50_95": float(ap)})
    return {"precision": float(box.mp), "recall": float(box.mr),
            "map50": float(box.map50), "map50_95": float(box.map), "per_class": per_class}

def training(spec, folder):
    args = spec["arguments"]
    YOLO = prepare_ml()
    configuration = dataset_config(folder)
    current = registry()
    start_name = current.get("active") or "yolo11n.pt"
    deployed_pixels = deployment_image_size(next((m for m in current.get("models", []) if m.get("name") == start_name), None))
    start = MODELS / start_name
    if not start.is_file():
        raise ValueError("The bundled pretrained checkpoint is missing: models/yolo11n.pt")
    epochs = int(args.get("epochs", 20))
    stop = folder / "stop"
    model = YOLO(str(start))
    partial_policy = read_json(DATA / "manifest.json", {}).get("partial_class_annotations", {})
    partial_rules = partial_policy.get("rules", [])
    partial_receipt = {}
    if partial_rules:
        if partial_policy.get("schema") != "wastevision-partial-classes-v1":
            raise ValueError("Unsupported partial-class annotation policy.")
        from partial_labels import install_partial_label_loss
        def install_scoped_loss(trainer):
            partial_receipt.update(install_partial_label_loss(trainer, partial_rules))
        model.add_callback("on_pretrain_routine_end", install_scoped_loss)
    def batch_end(trainer):
        if stop.exists():
            trainer.stop = True
    def epoch_end(trainer):
        epoch = trainer.epoch + 1
        values = {k: float(v) for k, v in trainer.metrics.items() if isinstance(v, (int, float))}
        emit(f"Epoch {epoch} of {epochs} complete. Validation uses the validation split only.",
             round(epoch / epochs * 95, 1), epoch=epoch, epochs=epochs, metrics=values)
        if stop.exists():
            trainer.stop = True
    model.add_callback("on_train_batch_end", batch_end)
    model.add_callback("on_fit_epoch_end", epoch_end)
    device = "cpu" if os.environ.get("WV_FORCE_CPU") == "1" else (os.environ.get("WV_TRAIN_DEVICE") or execution_device())
    emit(f"Training on {device}; all images, checkpoints and calculations stay local.", 1)
    run = REPORTS / "training" / spec["id"]
    model.train(data=configuration, epochs=epochs, imgsz=int(args.get("imgsz", 416)),
                batch=int(args.get("batch", 4)), lr0=float(args.get("lr0", 0.001)),
                device=device, workers=0, seed=42, deterministic=True,
                project=str(run.parent), name=run.name, exist_ok=True,
                pretrained=True, optimizer="AdamW", warmup_bias_lr=0.0, cos_lr=True, amp=False, cache=False,
                patience=max(10, min(30, epochs)), save=True, save_period=-1,
                plots=True, verbose=False, close_mosaic=min(10, max(1, epochs // 4)),
                degrees=10.0, translate=0.1, scale=0.4, fliplr=0.5,
                mosaic=0.0 if partial_rules else 0.7, mixup=0.0, copy_paste=0.0, cutmix=0.0)
    if stop.exists():
        return {"cancelled": True, "message": "Training stopped. The previous active model was preserved.",
                "checkpoint": str((run / "weights" / "last.pt").relative_to(ROOT))}
    best = run / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError("Training did not produce a checkpoint.")
    if partial_rules:
        criterion = getattr(model.trainer.model, "criterion", None)
        partial_receipt.update(scoped_batches=getattr(criterion, "scoped_batches", 0),
                               scoped_images=getattr(criterion, "scoped_images", 0))
        if not partial_receipt["scoped_images"]:
            raise RuntimeError("Partial-class photos were not processed with the required loss mask.")
    name = "waste-" + spec["id"] + ".pt"
    shutil.copy2(best, MODELS / name)
    completed_epochs = 0
    if (run / "results.csv").exists():
        with (run / "results.csv").open(encoding="utf-8") as handle:
            completed_epochs = len(list(csv.DictReader(handle)))
    architecture = "YOLO11" + str(getattr(model.model, "yaml", {}).get("scale", "n"))
    item = {"name": name, "architecture": architecture, "classes": CLASSES,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "dataset_fingerprint": fingerprint(), "epochs": completed_epochs,
            "requested_epochs": epochs, "image_size": int(args.get("imgsz", 416)),
            "deployment_image_size": deployed_pixels,
            "source_checkpoint": start_name, "training_device": device,
            "report_directory": str(run.relative_to(ROOT)).replace("\\", "/"),
            "sha256": hashlib.sha256((MODELS / name).read_bytes()).hexdigest()}
    if partial_rules:
        item["partial_class_training"] = partial_receipt
    current["models"].append(item)
    current["active"] = name
    write_json(MODELS / "registry.json", current)
    write_json(run / "training-summary.json", item)
    return {"message": "Training completed. The best validation checkpoint is now active.", "model": item}

def evaluation(spec, folder):
    YOLO = prepare_ml()
    reg = registry()
    name = reg.get("active")
    if not name:
        raise ValueError("Train or select a waste model first.")
    details = next((m for m in reg.get("models", []) if m.get("name") == name), None)
    pixels = deployment_image_size(details)
    profile = native_deployment_profile(details)
    variant = deployment_variant(details)
    split = spec["arguments"].get("split", "test")
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be val or test.")
    run = REPORTS / "evaluation" / spec["id"]
    device = execution_device()
    emit(f"Evaluating the {split} split on {device}. No training or tuning is performed.", 5)
    if (folder / "stop").exists():
        return {"cancelled": True, "message": "Evaluation cancelled."}
    protocol = dict(imgsz=pixels, batch=4, device='0' if device == 'cuda:0' else 'cpu',
                    workers=0, half=False, conf=0.001, iou=0.7, max_det=300)
    validator_options = {}
    if profile:
        from resolution_core import verify_portable_sources
        verify_portable_sources(profile, ROOT / 'app')
        validator_options['augment'] = profile['augment']
    elif variant:
        from validator_adapter import portable_variant, make_validator_class
        runtime_variant = portable_variant(details['inference_variant'], ROOT / 'app', protocol)
        validator_options['validator'] = make_validator_class(runtime_variant)
    detector = YOLO(str(MODELS / name))
    if profile and profile['augment']:
        native = getattr(detector, 'model', None)
        if native is None or native.__class__.__name__ != 'DetectionModel' or getattr(native, 'end2end', False):
            raise ValueError('Native TTA is unsupported; refusing silent single-scale evaluation.')
    metrics = detector.val(data=dataset_config(folder), split=split,
                                          **protocol, **validator_options, rect=True,
                                          project=str(run.parent), name=run.name,
                                          exist_ok=True, plots=True, verbose=False)
    if (folder / "stop").exists():
        return {"cancelled": True, "message": "Evaluation cancelled. Previous report preserved."}
    report = {**model_metrics(metrics), "split": split, "model": name,
              "dataset_fingerprint": fingerprint(), "evaluated_at": datetime.now(timezone.utc).isoformat(),
              "image_size": pixels, "batch_size": 4, "device": device,
              "half": False, "confidence_floor": 0.001, "nms_iou": 0.7, "max_detections": 300,
              "inference_variant": None if profile else (details or {}).get('inference_variant', {'id':'legacy_whole_predictor'}),
              "native_inference_profile": profile,
              "metric_note": "Precision and recall use Ultralytics' best-F1 operating point; mAP integrates thresholds.",
              "artifacts": {p.name: "/reports/" + str(p.relative_to(REPORTS)).replace("\\", "/")
                            for p in run.glob("*.png")},
              "limitations": ["Research prototype; training sources and annotation coverage are documented in the dataset card.",
                              "Only plastic bottles, metal cans, and selected paper/cardboard categories are labeled.",
                              "Other waste types and unknown objects are not identified.",
                              "Scores describe the selected dataset split and do not guarantee accuracy on new scenes.",
                              "Analyze lighting, clutter, occlusion and class confusion using the saved plots."]}
    write_json(run / "metrics.json", report)
    write_json(REPORTS / "latest.json", report)
    return {"message": f"Evaluation completed on the {split} split.", "metrics": report}

def execute(spec):
    setup()
    folder = Path(spec["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    kind = spec["kind"]
    def progress(message, pct):
        if (folder / "stop").exists():
            raise InterruptedError("Dataset operation cancelled.")
        emit(message, pct)
    if kind == "train":
        return training(spec, folder)
    if kind == "evaluate":
        return evaluation(spec, folder)
    from dataset import prepare_taco, import_dataset
    if kind == "prepare":
        manifest = prepare_taco(DATA, limit=int(spec["arguments"].get("limit", 240)),
                                seed=int(spec["arguments"].get("seed", 42)), progress=progress)
        return {"message": "TACO dataset prepared with separate train, validation and test splits.", "dataset": manifest}
    if kind == "import":
        archive = Path(spec["arguments"]["archive"])
        try:
            manifest = import_dataset(archive, DATA, seed=42, progress=progress)
            return {"message": "Dataset imported and validated.", "dataset": manifest}
        finally:
            archive.unlink(missing_ok=True)
    raise ValueError("Unknown job type.")

def main(spec_path):
    spec = read_json(spec_path)
    if not spec:
        raise ValueError("Invalid job specification.")
    try:
        from locking import mutation_lock
        with mutation_lock():
            result = execute(spec)
        write_json(Path(spec["folder"]) / "result.json", result)
        emit(result["message"], 100)
        return 0
    except InterruptedError as exc:
        write_json(Path(spec["folder"]) / "result.json", {"cancelled": True, "message": str(exc)})
        return 0
    except Exception as exc:
        traceback.print_exc()
        write_json(Path(spec["folder"]) / "result.json", {"message": str(exc), "error": type(exc).__name__})
        return 1

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if len(sys.argv) != 2:
        raise SystemExit("Usage: runtime\\python.exe app\\worker.py state\\jobs\\<id>\\spec.json")
    raise SystemExit(main(sys.argv[1]))
