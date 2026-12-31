"""Native whole-image profiles; imports are metadata-only until an explicit call."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from inference_core import (WholeMeta, as_bgr, configure_fp32, create_backend,
                            native_postprocess, _original)

SCHEMA = 'wastevision-native-whole-profile-v1'
PORTABLE_FILES = ('resolution_core.py', 'inference_core.py', 'tile_geometry.py',
                  'validator_adapter.py', 'METHOD_PLAN.json')
PREPROCESSING = 'pinned_native_val_rectTrue_pad0.5'


def require(value, message):
    if not value:
        raise ValueError(message)


def make_profile(imgsz=1280, augment=False):
    require(type(imgsz) is int and imgsz in (960, 1280) and type(augment) is bool
            and (imgsz == 1280 or not augment), 'Use only the fixed native whole profiles.')
    identity = 'native_whole' + str(imgsz) + ('_tta' if augment else '')
    return {'schema': SCHEMA, 'id': identity, 'imgsz': imgsz, 'augment': augment,
            'backend': 'pinned_native_DetectionModel', 'whole_preprocessing': PREPROCESSING,
            'multi_label': True, 'precision': 'FP32', 'allow_tf32': False,
            'cudnn_allow_tf32': False,
            'tta': {'scales': [1, .83, .67], 'flips': [None, 3, None]} if augment else None}


def validate_profile(profile):
    require(isinstance(profile, dict), 'A registered native whole profile is required.')
    expected = make_profile(profile.get('imgsz'), profile.get('augment'))
    require(set(profile) in (set(expected), set(expected) | {'portable_inference_code'})
            and json.dumps({key: profile[key] for key in expected}, sort_keys=True, allow_nan=False)
                == json.dumps(expected, sort_keys=True, allow_nan=False),
            'Invalid native whole resolution/TTA profile.')
    return deepcopy(expected)


def verify_portable_sources(profile, app_root):
    """No ML imports, WORK paths or model loads; every dependency is app-local."""
    validate_profile(profile)
    proof = profile.get('portable_inference_code')
    require(isinstance(proof, dict) and set(proof) == set(PORTABLE_FILES),
            'The native whole profile requires its exact local source proof.')
    app_root = Path(app_root).resolve(strict=True)
    for name, expected in proof.items():
        path = (app_root / name).resolve(strict=True)
        require(path.parent == app_root and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                'Registered native whole source changed: ' + name)
    require(Path(__file__).resolve().parent == app_root,
            'Native whole inference must use the registered app-local implementation.')
    return validate_profile(profile)


def prepare_single_native_whole(frame, backend, imgsz=1280):
    """Exact pinned native validation batch1 rectTrue/pad.5 pixel preparation."""
    import math
    import cv2
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    require(type(imgsz) is int and imgsz in (960, 1280), 'Unsupported native image size.')
    height, width = frame.shape[:2]
    ratio = imgsz / max(height, width)
    resized_width = min(math.ceil(width * ratio), imgsz)
    resized_height = min(math.ceil(height * ratio), imgsz)
    resized = frame if ratio == 1 else cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    aspect = height / width
    shape_h, shape_w = (aspect, 1.) if aspect < 1 else (1., 1. / aspect)
    canvas_h = math.ceil(shape_h * imgsz / 32 + .5) * 32
    canvas_w = math.ceil(shape_w * imgsz / 32 + .5) * 32
    arranged = LetterBox(new_shape=(canvas_h, canvas_w), auto=False, scaleup=False,
                        center=True, stride=32, padding_value=114)(image=resized)
    left = round((canvas_w - resized_width) / 2 - .1)
    top = round((canvas_h - resized_height) / 2 - .1)
    meta = WholeMeta(width, height, canvas_h, canvas_w, resized_width / width,
                     resized_height / height, left, top)
    array = np.ascontiguousarray(arranged[..., ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(array).to(backend.device).float().unsqueeze(0) / 255
    return tensor, meta


def infer_original_image(backend, image, profile, conf=.25, iou=.7, array_color='BGR'):
    """One native whole backend call, with an explicit ordinary native TTA flag."""
    import torch
    parameters = validate_profile(profile)
    require(0 < conf <= 1 and 0 <= iou <= 1 and len(backend.names) == 3
            and not getattr(backend, 'fp16', False) and not getattr(backend, 'end2end', False),
            'Native whole inference requires three-class FP32 detection.')
    if parameters['augment']:
        native = getattr(backend, 'model', None)
        require((getattr(backend, 'pt', False) or getattr(backend, 'nn_module', False))
                and native is not None and native.__class__.__name__ == 'DetectionModel'
                and not getattr(native, 'end2end', False),
                'Native TTA is unsupported; refusing silent single-scale fallback.')
    configure_fp32()
    frame = as_bgr(image, array_color)
    inputs, meta = prepare_single_native_whole(frame, backend, parameters['imgsz'])
    with torch.inference_mode():
        raw = backend(inputs, augment=parameters['augment'])
        rows = native_postprocess(raw, conf=conf, iou=iou)[0]
        output = _original(rows, meta)
    return {'detections': output, 'view_metadata': {'tiles': 0, 'whole': True,
                'native_augment': parameters['augment'], 'native_tta_requested_views': 3 if parameters['augment'] else 1,
                'tta': parameters['tta']},
            'imgsz': parameters['imgsz'], 'augment': parameters['augment'],
            'inference_image_size': parameters['imgsz'], 'native_inference_profile': deepcopy(profile),
            'original_size': [meta.width, meta.height], 'whole_canvas': [meta.canvas_width, meta.canvas_height],
            'whole_preprocessing': PREPROCESSING + '_batch1', 'confidence': conf, 'iou': iou,
            'max_det': 300, 'multi_label': True, 'half': False, 'device': str(backend.device)}
