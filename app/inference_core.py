"""Shared whole/tile inference core. Import is ML-free; calls are explicit.

Validator supplies native whole logits/transform; app uses infer_prepared_batch.
No GT is used. All views share one native backend and native NMS implementation.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_geometry import WHOLE, TILED, require, plan_tiles, letterbox


@dataclass(frozen=True)
class WholeMeta:
    width: int
    height: int
    canvas_height: int
    canvas_width: int
    gain_x: float
    gain_y: float
    pad_x: float
    pad_y: float


def configure_fp32():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def create_backend(checkpoint, device='cpu'):
    """Explicit application load; never called by metadata/geometry utilities."""
    checkpoint = Path(checkpoint).resolve(strict=True)
    require(checkpoint.is_file(), 'A registered local checkpoint is required; never download a missing model.')
    import torch
    from ultralytics.nn.autobackend import AutoBackend
    if device == 'auto':
        device = '0' if torch.cuda.is_available() else 'cpu'
    require(device in ('cpu', '0'), 'Only CPU or one local CUDA device is supported.')
    selected = torch.device('cuda:0' if device == '0' else 'cpu')
    configure_fp32()
    backend = AutoBackend(weights=str(checkpoint), device=selected, fp16=False, fuse=True, verbose=False)
    backend.eval()
    return backend


def native_whole_metadata(batch):
    result = []
    for index, shape in enumerate(batch['ori_shape']):
        ratio_pad = batch['ratio_pad'][index]
        require(ratio_pad is not None, 'Native whole ratio_pad is mandatory; do not assume a square canvas.')
        height, width = map(int, shape)
        result.append(WholeMeta(width, height, int(batch['img'].shape[-2]), int(batch['img'].shape[-1]),
            float(ratio_pad[0][1]), float(ratio_pad[0][0]), float(ratio_pad[1][0]), float(ratio_pad[1][1])))
    return result


def native_postprocess(raw, conf=.001, iou=.7):
    import torch
    import ultralytics
    from ultralytics.utils import nms
    require(ultralytics.__version__ == '8.3.221', 'The shared core requires pinned Ultralytics8.3.221.')
    prediction = raw[0] if isinstance(raw, (tuple, list)) else raw
    require(isinstance(prediction, torch.Tensor) and prediction.ndim == 3 and prediction.shape[1] == 7,
            'Expected ordinary three-class YOLO detection logits, not end-to-end/segmentation output.')
    require(prediction.dtype == torch.float32 and bool(torch.isfinite(prediction).all()), 'AP inference requires finite FP32 logits.')
    # Native NMS mutates its working tensor; never mutate caller logits.
    return nms.non_max_suppression(prediction.clone(), conf_thres=conf, iou_thres=iou,
        multi_label=True, agnostic=False, nc=3, max_det=300, end2end=False, rotated=False)


def _dict(rows):
    return {'bboxes': rows[:, :4], 'conf': rows[:, 4], 'cls': rows[:, 5], 'extra': rows[:, 6:]}


def _valid(rows):
    import torch
    if not len(rows):
        return rows
    require(bool(torch.isfinite(rows).all()) and bool(((rows[:, 5] >= 0) & (rows[:, 5] <= 2) & (rows[:, 5] == rows[:, 5].round())).all()),
            'Invalid finite/canonical detection rows.')
    return rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]


def _original(rows, meta):
    from ultralytics.utils import ops
    output = rows.clone()
    # Native BaseDataset ceil-resizes the two axes independently. The vendor
    # original-export helper uses only the Y gain; native GT matching does not.
    output[:, [0, 2]] = (output[:, [0, 2]] - meta.pad_x) / meta.gain_x
    output[:, [1, 3]] = (output[:, [1, 3]] - meta.pad_y) / meta.gain_y
    ops.clip_boxes(output[:, :4], (meta.height, meta.width))
    return output


def _native_canvas(rows, meta):
    output = rows.clone()
    output[:, [0, 2]] = output[:, [0, 2]] * meta.gain_x + meta.pad_x
    output[:, [1, 3]] = output[:, [1, 3]] * meta.gain_y + meta.pad_y
    return output


def _tile_original(rows, tile, mapping):
    import torch
    from ultralytics.utils import ops
    transform = letterbox(tile.width, tile.height)
    output = rows.clone()
    ops.scale_boxes((960, 960), output[:, :4], (tile.height, tile.width),
                    ratio_pad=((transform.gain, transform.gain), (transform.left, transform.top)))
    output = _valid(output)
    keep = torch.ones(len(output), dtype=torch.bool, device=output.device)
    if tile.internal_left: keep &= output[:, 0] > 2
    if tile.internal_top: keep &= output[:, 1] > 2
    if tile.internal_right: keep &= output[:, 2] < tile.width - 2
    if tile.internal_bottom: keep &= output[:, 3] < tile.height - 2
    dropped = int((~keep).sum().item())
    output = output[keep]
    output[:, [0, 2]] = (output[:, [0, 2]] + tile.x0) / mapping.sx
    output[:, [1, 3]] = (output[:, [1, 3]] + tile.y0) / mapping.sy
    ops.clip_boxes(output[:, :4], (mapping.original_height, mapping.original_width))
    return _valid(output), dropped


def _tile_inputs(images, backend):
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    transform = LetterBox(new_shape=(960, 960), auto=False, scale_fill=False, scaleup=True,
                          center=True, stride=32, padding_value=114)
    arranged = np.stack([transform(image=im) for im in images])
    arranged = np.ascontiguousarray(arranged[..., ::-1].transpose(0, 3, 1, 2))
    return torch.from_numpy(arranged).to(backend.device).float() / 255


def global_native_merge(rows, iou=.7):
    from ultralytics.utils.nms import TorchNMS
    output = _valid(rows)
    if not len(output):
        return output
    keep = TorchNMS.batched_nms(output[:, :4], output[:, 4], output[:, 5], iou, use_fast_nms=False)
    return output[keep[:300]]


def enhance_precomputed_batch(backend, raw_whole, frames, metadata, method_id, tile_microbatch=4, conf=.001, iou=.7):
    """Return native-canvas predictions plus original-space application boxes.

    Frames are original BGR arrays. Validator supplies its unchanged whole logits.
    Both validator and app share all tile/NMS/map/edge/merge operations here.
    """
    import cv2
    import torch
    configure_fp32()
    require(method_id in (WHOLE, TILED) and type(tile_microbatch) is int and 1 <= tile_microbatch <= 4,
            'Use only the fixed methods and bounded tile microbatch.')
    require(0 < conf <= 1 and 0 <= iou <= 1 and len(frames) == len(metadata), 'Invalid confidence/IoU or batch metadata.')
    require(not getattr(backend, 'end2end', False) and len(backend.names) == 3 and not getattr(backend, 'fp16', False),
            'Expected a native three-class FP32 backend.')
    with torch.inference_mode():
        whole = native_postprocess(raw_whole, conf, iou)
        require(len(whole) == len(frames), 'Whole prediction/source batch count differs.')
        native_predictions, original_predictions, diagnostics = [], [], []
        for rows, frame, meta in zip(whole, frames, metadata):
            require(frame is not None and frame.ndim == 3 and frame.shape[2] == 3
                and tuple(frame.shape[:2]) == (meta.height, meta.width), 'Decoded original orientation/shape differs from native metadata.')
            mapping, tiles = plan_tiles(meta.width, meta.height)
            if method_id == WHOLE or not tiles:
                # Exact native whole rows: no map/clip/extra-NMS roundtrip for AP.
                native_predictions.append(_dict(rows))
                original_predictions.append(_original(rows, meta))
                diagnostics.append({'tiles': 0, 'fallback_whole': True, 'cut_boxes_discarded': 0})
                continue
            working = frame if (mapping.working_height, mapping.working_width) == tuple(frame.shape[:2]) else cv2.resize(
                frame, (mapping.working_width, mapping.working_height), interpolation=cv2.INTER_AREA)
            merged, dropped = [_valid(_original(rows, meta))], 0
            for offset in range(0, len(tiles), tile_microbatch):
                batch_tiles = tiles[offset:offset + tile_microbatch]
                crops = [working[t.y0:t.y1, t.x0:t.x1] for t in batch_tiles]
                raw_tiles = backend(_tile_inputs(crops, backend), augment=False)
                tile_predictions = native_postprocess(raw_tiles, conf, iou)
                require(len(tile_predictions) == len(batch_tiles), 'Tile backend omitted a planned view.')
                for prediction, tile in zip(tile_predictions, batch_tiles):
                    restored, rejected = _tile_original(prediction, tile, mapping)
                    merged.append(restored); dropped += rejected
            joined = torch.cat(merged, dim=0)
            output = global_native_merge(joined, iou)
            original_predictions.append(output)
            native_predictions.append(_dict(_native_canvas(output, meta)))
            diagnostics.append({'tiles': len(tiles), 'fallback_whole': False, 'cut_boxes_discarded': dropped,
                'source_size': [meta.width, meta.height], 'working_size': [mapping.working_width, mapping.working_height],
                'before_global_nms': len(joined), 'after_global_nms': len(output)})
        return {'native_predictions': native_predictions, 'original_predictions': original_predictions, 'diagnostics': diagnostics}


def infer_prepared_batch(backend, whole_inputs, frames, metadata, method_id, tile_microbatch=4, conf=.001, iou=.7):
    """Application entry using an explicit matching native prepared input."""
    import torch
    configure_fp32()
    with torch.inference_mode():
        raw = backend(whole_inputs, augment=False)
        return enhance_precomputed_batch(backend, raw, frames, metadata, method_id, tile_microbatch, conf, iou)


def as_bgr(image, array_color='BGR'):
    """PIL input is EXIF-transposed RGB; ndarray color is always explicit."""
    import numpy as np
    if hasattr(image, 'convert') and hasattr(image, 'getexif'):
        from PIL import ImageOps
        return np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(image).convert('RGB'))[..., ::-1])
    require(isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3,
            'Expected a PIL image or uint8 three-channel ndarray.')
    require(array_color in ('BGR', 'RGB'), 'Specify ndarray channel order explicitly.')
    return np.ascontiguousarray(image[..., ::-1] if array_color == 'RGB' else image).copy()


def prepare_single_native_whole(frame, backend):
    """Pinned validation batch1 rectTrue/pad.5 preparation; no2400 whole cap."""
    import math
    import cv2
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    height, width = frame.shape[:2]
    ratio = 960 / max(height, width)
    resized_width = min(math.ceil(width * ratio), 960)
    resized_height = min(math.ceil(height * ratio), 960)
    resized = frame if ratio == 1 else cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    aspect = height / width
    shape_h, shape_w = (aspect, 1.) if aspect < 1 else (1., 1. / aspect)
    canvas_h, canvas_w = math.ceil(shape_h * 960 / 32 + .5) * 32, math.ceil(shape_w * 960 / 32 + .5) * 32
    arranged = LetterBox(new_shape=(canvas_h, canvas_w), auto=False, scaleup=False, center=True,
                        stride=32, padding_value=114)(image=resized)
    # LetterBox cannot upscale here; BaseDataset.load_image supplied the gain.
    left, top = round((canvas_w - resized_width) / 2 - .1), round((canvas_h - resized_height) / 2 - .1)
    meta = WholeMeta(width, height, canvas_h, canvas_w, resized_width / width, resized_height / height, left, top)
    tensor = torch.from_numpy(np.ascontiguousarray(arranged[..., ::-1].transpose(2, 0, 1))).to(backend.device).float().unsqueeze(0) / 255
    return tensor, meta


def infer_original_image(backend, image, method_id=WHOLE, conf=.25, iou=.7, tile_microbatch=4, array_color='BGR'):
    """Application result is original-pixel xyxy/conf/class plus explicit views.

    Whole source retains full resolution until native960 preprocessing. Preview
    downscaling/drawing belongs to the caller and never changes this source.
    """
    frame = as_bgr(image, array_color)
    inputs, meta = prepare_single_native_whole(frame, backend)
    result = infer_prepared_batch(backend, inputs, [frame], [meta], method_id, tile_microbatch, conf, iou)
    return {'detections': result['original_predictions'][0], 'view_metadata': result['diagnostics'][0],
        'inference_variant_id': method_id, 'confidence': conf, 'iou': iou, 'max_det': 300,
        'multi_label': True, 'half': False, 'device': str(backend.device),
        'original_size': [meta.width, meta.height], 'whole_canvas': [meta.canvas_width, meta.canvas_height],
        'whole_preprocessing': 'pinned_native_val_rectTrue_pad0.5_batch1'}
