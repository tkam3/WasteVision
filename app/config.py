"""All mutable application state stays beside the portable application."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dataset"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
STATE = ROOT / "state"
CLASSES = ["Plastic bottle", "Metal can", "Paper and cardboard"]
BINS = {CLASSES[0]: "Plastic", CLASSES[1]: "Metal", CLASSES[2]: "Paper"}
COLORS = {"Plastic": "#218a74", "Metal": "#4b7bca", "Paper": "#b58227", "Other": "#687480"}

def setup():
    for directory in (MODELS, REPORTS, STATE, STATE / "jobs", STATE / "tmp", STATE / "ultralytics", STATE / "matplotlib"):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(STATE / "ultralytics")
    os.environ["TORCH_HOME"] = str(STATE / "torch")
    os.environ["MPLCONFIGDIR"] = str(STATE / "matplotlib")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_VERBOSE"] = "false"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["COMET_MODE"] = "DISABLED"
    os.environ["MLFLOW_TRACKING_URI"] = ""

def read_json(path, default=None):
    import json
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default

def write_json(path, value):
    import json
    import time
    import uuid
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
        for attempt in range(40):
            try:
                temporary.replace(target)
                break
            except PermissionError:
                # Windows readers may briefly deny replacement while a status
                # file is open. Keep the old complete JSON until they release it.
                if attempt == 39:
                    raise
                time.sleep(0.05)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass

def registry():
    items = read_json(MODELS / "registry.json", {"active": None, "models": []})
    items["models"] = [m for m in items["models"] if (MODELS / m["name"]).is_file()]
    return items

def model_summary():
    reg = registry()
    selected = next((m for m in reg["models"] if m["name"] == reg.get("active")), None)
    return {"ready": bool(selected), "trained": bool(selected), "base_ready": (MODELS / "yolo11n.pt").is_file(), "name": selected["name"] if selected else None,
            "classes": CLASSES, "details": selected}

def deployment_image_size(details=None):
    """Use the model's measured deployment resolution; legacy records use 640."""
    pixels = (details or {}).get("deployment_image_size", 640)
    if isinstance(pixels, bool) or not isinstance(pixels, int) or not 128 <= pixels <= 1280 or pixels % 32:
        raise ValueError("The selected model has an invalid inference image size.")
    return pixels

def deployment_variant(details=None):
    """Read a registered V6 strategy; older entries keep their original predictor."""
    variant = (details or {}).get('inference_variant')
    if variant is None:
        return None
    if (not isinstance(variant, dict) or variant.get('id') not in
            ('whole960', 'whole_plus_tiles960_overlap020') or deployment_image_size(details) != 960):
        raise ValueError('The selected model has an invalid inference strategy.')
    return variant['id']

def native_deployment_profile(details=None):
    """Explicit new native profile; old and newly trained records stay legacy."""
    details = details or {}
    profile = details.get('native_inference_profile')
    if profile is None:
        return None
    if details.get('inference_variant') is not None:
        raise ValueError('A model cannot declare two inference strategies.')
    from resolution_core import validate_profile
    validate_profile(profile)
    if deployment_image_size(details) != profile['imgsz']:
        raise ValueError('Native profile and deployed resolution differ.')
    return profile
