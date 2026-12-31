"""Conservative training-only crops with exact transformed object annotations.

Derived crops are augmentations, not additional independent photographed scenes.
No validation/test file is read or changed by this module. A crop is rejected when
it would leave an inadequately visible labeled object as unlabelled background.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

from PIL import Image


def _validate_labels(labels):
    validated = []
    for row in labels:
        if len(row) != 5:
            raise ValueError('Each label must be class_id x_center y_center width height.')
        category, x, y, width, height = map(float, row)
        if not all(math.isfinite(value) for value in (category, x, y, width, height)):
            raise ValueError('Object labels must be finite.')
        if category != int(category) or not 0 <= category <= 2:
            raise ValueError('Only canonical class IDs0,1,2 are supported.')
        if width <= 0 or height <= 0 or min(x - width / 2, y - height / 2) < -1e-6:
            raise ValueError('Object boxes must have positive area inside the image.')
        if max(x + width / 2, y + height / 2) > 1 + 1e-6:
            raise ValueError('Object boxes must be normalized within the image.')
        validated.append((int(category), x, y, width, height))
    return validated


def crop_labels(labels, image_size, crop, min_visibility=0.6, min_side_px=4.0):
    """Return YOLO labels for a pixel crop, or None when the crop is unsafe.

    Every intersecting target must retain the requested fraction of its original
    box area and have both clipped sides at least min_side_px source pixels.
    Unlike a drop-small-box rule, rejecting the entire crop avoids turning a
    severed target into a misleading negative region.
    """
    width, height = map(int, image_size)
    left, top, right, bottom = map(int, crop)
    if width <= 0 or height <= 0 or not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('Crop must be a nonempty rectangle inside the source image.')
    if not 0 < min_visibility <= 1 or min_side_px <= 0:
        raise ValueError('Visibility and minimum side must be positive.')
    output = []
    crop_width, crop_height = right - left, bottom - top
    for category, x, y, box_width, box_height in _validate_labels(labels):
        x1, y1 = (x - box_width / 2) * width, (y - box_height / 2) * height
        x2, y2 = (x + box_width / 2) * width, (y + box_height / 2) * height
        ix1, iy1, ix2, iy2 = max(left, x1), max(top, y1), min(right, x2), min(bottom, y2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        visible = (ix2 - ix1) * (iy2 - iy1) / ((x2 - x1) * (y2 - y1))
        if visible + 1e-9 < min_visibility or min(ix2 - ix1, iy2 - iy1) + 1e-9 < min_side_px:
            return None
        output.append((category, ((ix1 + ix2) / 2 - left) / crop_width,
                       ((iy1 + iy2) / 2 - top) / crop_height,
                       (ix2 - ix1) / crop_width, (iy2 - iy1) / crop_height))
    return output


def _sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def build_training_tiles(dataset_root, output_root, seed=42, max_per_image=2,
                         max_total=300, window_fraction=0.55,
                         target_side_at_640=48.0, min_visibility=0.6):
    """Write a separate YOLO TRAIN tile tree, preserving the active source data.

    Callers may merge these artifacts into a derived training dataset while
    retaining their provenance and real-versus-derived counts. Existing full
    frames should remain in training. Output must be outside the source dataset.
    """
    dataset_root, output_root = Path(dataset_root).resolve(), Path(output_root).resolve()
    if output_root == dataset_root or output_root.is_relative_to(dataset_root):
        raise ValueError('Derived output must be outside the active source dataset.')
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError('Use a new empty output folder; existing data is never overwritten.')
    if max_per_image < 1 or max_total < 1 or not 0.2 <= window_fraction < 1:
        raise ValueError('Invalid crop count or window fraction.')
    image_root, label_root = dataset_root / 'images/train', dataset_root / 'labels/train'
    if not image_root.is_dir() or not label_root.is_dir():
        raise ValueError('Source must have images/train and labels/train.')
    images = {path.stem: path for path in image_root.iterdir()
              if path.is_file() and path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp', '.bmp')}
    image_dest, label_dest = output_root / 'images/train', output_root / 'labels/train'
    image_dest.mkdir(parents=True, exist_ok=True)
    label_dest.mkdir(parents=True, exist_ok=True)
    randomizer = random.Random(seed)
    entries, rejected, sources_used, object_count = [], 0, set(), 0
    labels = sorted(label_root.glob('*.txt'))
    randomizer.shuffle(labels)
    for label_path in labels:
        if len(entries) >= max_total:
            break
        if label_path.stem not in images:
            raise ValueError('Missing training image for ' + label_path.name)
        source_path = images[label_path.stem]
        rows = _validate_labels([line.split() for line in label_path.read_text(encoding='utf-8').splitlines() if line.strip()])
        if not rows:
            continue
        with Image.open(source_path) as image:
            image = image.convert('RGB')
            width, height = image.size
            targets = [row for row in rows if min(row[3] * width, row[4] * height) * 640 / max(width, height) <= target_side_at_640]
            randomizer.shuffle(targets)
            window_width = min(width, max(128, round(width * window_fraction)))
            window_height = min(height, max(128, round(height * window_fraction)))
            if window_width * window_height >= width * height * 0.9:
                continue
            seen = set()
            made = 0
            for target in targets:
                if made >= max_per_image or len(entries) >= max_total:
                    break
                for _ in range(4):
                    center_x = target[1] * width + randomizer.uniform(-0.06, 0.06) * window_width
                    center_y = target[2] * height + randomizer.uniform(-0.06, 0.06) * window_height
                    left = max(0, min(width - window_width, round(center_x - window_width / 2)))
                    top = max(0, min(height - window_height, round(center_y - window_height / 2)))
                    rectangle = (left, top, left + window_width, top + window_height)
                    if rectangle in seen:
                        continue
                    seen.add(rectangle)
                    clipped = crop_labels(rows, image.size, rectangle, min_visibility=min_visibility)
                    if not clipped:
                        rejected += 1
                        continue
                    name = f'tile_{label_path.stem}_{made + 1:02d}'
                    image.crop(rectangle).save(image_dest / (name + '.jpg'), 'JPEG', quality=92)
                    text = '\n'.join(str(row[0]) + ' ' + ' '.join(f'{value:.8f}' for value in row[1:]) for row in clipped)
                    (label_dest / (name + '.txt')).write_text(text + '\n', encoding='utf-8')
                    entries.append({'file': f'images/train/{name}.jpg', 'label': f'labels/train/{name}.txt',
                                    'source_image': source_path.relative_to(dataset_root).as_posix(),
                                    'source_label': label_path.relative_to(dataset_root).as_posix(),
                                    'source_image_sha256': _sha(source_path),
                                    'source_label_sha256': _sha(label_path), 'source_size': [width, height],
                                    'crop_pixels': list(rectangle), 'objects': len(clipped), 'derived': True})
                    sources_used.add(source_path.name)
                    object_count += len(clipped)
                    made += 1
                    break
    manifest = {'kind': 'training-only derived crops', 'source_split': 'train', 'seed': seed,
                'independent_photographs_added': 0, 'derived_images': len(entries),
                'derived_object_annotations': object_count, 'source_images_with_tiles': len(sources_used),
                'unsafe_crop_proposals_rejected': rejected, 'window_fraction': window_fraction,
                'minimum_visible_area_fraction': min_visibility,
                'target_min_side_threshold_at_640': target_side_at_640,
                'validation_or_test_files_read': False, 'tiles': entries}
    (output_root / 'tile-provenance.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest
