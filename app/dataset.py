"""Portable, auditable TACO -> YOLO dataset preparation.

Only three deliberately narrow classes are supported. Original TACO objects outside
these classes are background for this detector; this is not a universal waste model.
No network access occurs during import, training, evaluation, or inference.
"""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import io
import json
import math
import random
import shutil
import tempfile
import time
import urllib.request
import uuid
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

CLASSES = ["Plastic bottle", "Metal can", "Paper and cardboard"]
BINS = ["Plastic", "Metal", "Paper"]
ANNOTATIONS_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
SOURCE_URL = "https://github.com/pedropro/TACO"
CATEGORY_MAP = {
    "other plastic bottle": 0, "clear plastic bottle": 0,
    "food can": 1, "drink can": 1,
    "toilet tube": 2, "other carton": 2, "egg carton": 2,
    "corrugated carton": 2, "meal carton": 2, "pizza box": 2,
    "magazine paper": 2, "wrapping paper": 2, "normal paper": 2,
    "paper bag": 2,
}
MAX_ARCHIVE_BYTES = 4 * 1024 ** 3
MAX_ARCHIVE_FILES = 30000
MAX_IMAGE_BYTES = 50 * 1024 ** 2
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _notify(progress, message, percent):
    if progress:
        progress(str(message), int(percent))


def _fetch(url, limit=MAX_IMAGE_BYTES):
    if not str(url).startswith("https://"):
        raise ValueError("Only HTTPS dataset sources are accepted.")
    request = urllib.request.Request(url, headers={"User-Agent": "WasteVision/1.0 (local educational research)"})
    last_error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                content = response.read(limit + 1)
                if len(content) > limit:
                    raise ValueError("Downloaded file exceeds its size limit.")
                return content
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {last_error}") from last_error


def _normalized_box(bbox, width, height):
    """Clamp partially visible boxes and reject malformed/empty annotations."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x, y, w, h = map(float, bbox)
        width, height = float(width), float(height)
    except (ValueError, TypeError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h, width, height)):
        return None
    if width <= 0 or height <= 0 or w <= 0 or h <= 0:
        return None
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height)


def _coco_records(coco):
    categories = {c["id"]: CATEGORY_MAP.get(str(c.get("name", "")).strip().lower())
                  for c in coco.get("categories", [])}
    image_list = coco.get("images", [])
    if any(not isinstance(image.get("id"), int) or isinstance(image.get("id"), bool) or image["id"] < 0 for image in image_list):
        raise ValueError("COCO image IDs must be nonnegative integers.")
    images = {image["id"]: image for image in image_list}
    if len(images) != len(image_list):
        raise ValueError("Duplicate COCO image IDs are not accepted.")
    labels = defaultdict(list)
    for annotation in coco.get("annotations", []):
        image = images.get(annotation.get("image_id"))
        class_id = categories.get(annotation.get("category_id"))
        if image is None or class_id is None or annotation.get("iscrowd", 0):
            continue
        box = _normalized_box(annotation.get("bbox"), image.get("width", 0), image.get("height", 0))
        if box:
            labels[image["id"]].append((class_id, *box))
    records = []
    for image_id, image_labels in labels.items():
        image = images[image_id]
        records.append({"id": image_id, "image": image, "labels": image_labels,
                        "classes": sorted({line[0] for line in image_labels}),
                        "group": image.get("flickr_url") or image.get("coco_url") or str(image_id)})
    return records


def _balanced_selection(records, limit, seed):
    if limit < 9:
        raise ValueError("At least 9 source images are required for three independent splits.")
    rng = random.Random(seed)
    buckets = [[r for r in records if c in r["classes"]] for c in range(len(CLASSES))]
    if any(not bucket for bucket in buckets):
        raise ValueError("The dataset must contain valid annotations for all three supported classes.")
    for bucket in buckets:
        rng.shuffle(bucket)
    selected, seen = [], set()
    positions = [0] * len(CLASSES)
    while len(selected) < min(limit, len(records)):
        changed = False
        for class_id, bucket in enumerate(buckets):
            while positions[class_id] < len(bucket) and bucket[positions[class_id]]["id"] in seen:
                positions[class_id] += 1
            if positions[class_id] < len(bucket):
                record = bucket[positions[class_id]]
                positions[class_id] += 1
                seen.add(record["id"])
                selected.append(record)
                changed = True
                if len(selected) >= limit:
                    break
        if not changed:
            break
    return selected


def _split_records(records, seed):
    """Split source groups, assigning rare classes first, without image leakage.

    Validation/test target 15% each; train receives the rest. Counts can differ
    slightly because duplicates stay in one split and all classes need coverage.
    """
    # Union by either original source OR identical content, not just one key.
    parents = list(range(len(records)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    known = {}
    for index, record in enumerate(records):
        keys = [("source", record["group"])]
        if record.get("content_hash"):
            keys.append(("content", record["content_hash"]))
        for key in keys:
            if key in known:
                parents[find(index)] = find(known[key])
            else:
                known[key] = index
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[find(index)].append(record)
    grouped = list(groups.values())
    if len(grouped) < 9:
        raise ValueError("At least 9 distinct images are required after duplicate detection.")
    support = Counter(c for group in grouped for c in {c for r in group for c in r["classes"]})
    missing = [CLASSES[c] for c in range(3) if support[c] < 3]
    if missing:
        raise ValueError("Each class needs at least three independent source images: " + ", ".join(missing))
    rng = random.Random(seed)
    rng.shuffle(grouped)
    grouped.sort(key=lambda group: min(support[c] for r in group for c in r["classes"]))
    assigned = {"train": [], "val": [], "test": []}
    class_support = {name: Counter() for name in assigned}
    remaining = list(grouped)
    # Ensure every split sees all supported classes; choose rarest first.
    for class_id in sorted(range(3), key=lambda c: support[c]):
        for split in ("test", "val", "train"):
            if class_support[split][class_id]:
                continue
            candidate = next((g for g in remaining if any(class_id in r["classes"] for r in g)), None)
            if candidate is None:
                raise ValueError("Not enough independent source groups to cover all classes in every split.")
            remaining.remove(candidate)
            assigned[split].extend(candidate)
            class_support[split].update(c for r in candidate for c in r["classes"])
    rng.shuffle(remaining)
    total = len(records)
    targets = {"val": max(3, round(total * 0.15)), "test": max(3, round(total * 0.15))}
    for group in remaining:
        deficits = {s: targets[s] - len(assigned[s]) for s in ("val", "test")}
        split = max(deficits, key=deficits.get) if max(deficits.values()) > 0 else "train"
        assigned[split].extend(group)
        class_support[split].update(c for r in group for c in r["classes"])
    return assigned


def _new_stage(destination):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}-prepare-", dir=destination.parent))
    return destination, stage


def _commit(stage, destination):
    backup = destination.with_name(f".{destination.name}-backup-{uuid.uuid4().hex[:8]}")
    moved = False
    try:
        if destination.exists():
            destination.rename(backup)
            moved = True
        stage.rename(destination)
    except BaseException:
        if moved and not destination.exists():
            backup.rename(destination)
        raise
    if moved:
        shutil.rmtree(backup)


def _write_converted(stage, records, source, seed, metadata=None):
    splits = _split_records(records, seed)
    class_counts = Counter()
    per_split = {}
    provenance = []
    for split, items in splits.items():
        (stage / "images" / split).mkdir(parents=True)
        (stage / "labels" / split).mkdir(parents=True)
        counts = Counter()
        for record in items:
            name = f"taco_{record['id']}"
            shutil.move(str(record["local_path"]), stage / "images" / split / f"{name}.jpg")
            lines = [f"{line[0]} " + " ".join(f"{v:.8f}" for v in line[1:]) for line in record["labels"]]
            (stage / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            counts.update(line[0] for line in record["labels"])
            image = record["image"]
            provenance.append({"source_image_id": record["id"], "split": split,
                               "file": f"images/{split}/{name}.jpg", "original_file": image.get("file_name"),
                               "url": image.get("flickr_url") or image.get("coco_url"),
                               "download_url": record.get("download_url"),
                               "license_id": image.get("license"),
                               "sha256": record.get("content_hash")})
        per_split[split] = {"images": len(items), "objects": sum(counts.values()),
                            "class_counts": {CLASSES[c]: counts[c] for c in range(3)}}
        class_counts.update(counts)
    manifest = {
        "version": 1, "ready": True, "classes": CLASSES, "source": source, "seed": seed,
        "counts": {name: len(items) for name, items in splits.items()},
        "class_counts": {CLASSES[c]: class_counts[c] for c in range(3)}, "per_split": per_split,
        "split_policy": "Approximate 70/15/15; disjoint source/content groups; all classes in every split.",
        "mapping": CATEGORY_MAP,
        "limitations": ["Only the three selected waste classes are labeled; other TACO categories are background.",
                         "Composite cartons, paper cups, tissues, glass, hazardous and organic waste are outside scope.",
                         "A small subset is intended for demonstration, not production sorting."],
        **(metadata or {}),
    }
    _write_metadata(stage, manifest)
    (stage / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _write_metadata(stage, manifest):
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Worker resolves path to this directory in a disposable runtime YAML.
    text = "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    text += "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    (stage / "dataset.yaml").write_text(text, encoding="utf-8")


def prepare_taco(destination: Path, limit=240, seed=42, progress=None):
    """Download a balanced real-image subset and atomically create YOLO splits.

    Requires internet only for this explicit operation. TLS validation is enabled.
    TACO's thumbnail URLs reduce package size; annotation coordinates remain
    normalized against the original image and must preserve its aspect ratio.
    """
    limit, seed = int(limit), int(seed)
    if not 9 <= limit <= 1500:
        raise ValueError("Image limit must be between 9 and 1500.")
    destination, stage = _new_stage(destination)
    downloads = stage / "_downloads"
    downloads.mkdir()
    try:
        _notify(progress, "Downloading official TACO annotations", 1)
        raw = _fetch(ANNOTATIONS_URL, 20 * 1024 ** 2)
        coco = json.loads(raw)
        records = _balanced_selection(_coco_records(coco), limit, seed)
        _notify(progress, f"Selected {len(records)} real TACO images; downloading images", 4)

        def download(record):
            image = record["image"]
            urls = list(dict.fromkeys(u for u in (image.get("flickr_640_url"), image.get("flickr_url"), image.get("coco_url")) if u))
            last_error = None
            for url in urls:
                try:
                    data = _fetch(url)
                    with Image.open(io.BytesIO(data)) as decoded:
                        decoded.load()
                        if decoded.width * decoded.height > 90_000_000:
                            raise ValueError("Image is too large.")
                        expected = float(image["width"]) / float(image["height"])
                        if abs((decoded.width / decoded.height) / expected - 1) > 0.025:
                            raise ValueError("Downloaded image aspect ratio does not match its annotations.")
                        rgb = decoded.convert("RGB")
                        rgb.thumbnail((960, 960), Image.Resampling.LANCZOS)
                        local = downloads / f"{record['id']}.jpg"
                        rgb.save(local, "JPEG", quality=88)
                    return {**record, "local_path": local, "download_url": url,
                            "content_hash": hashlib.sha256(local.read_bytes()).hexdigest()}
                except Exception as error:
                    last_error = error
            raise RuntimeError(f"Image {record['id']} unavailable: {last_error}")

        successful, failures = [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(download, record): record for record in records}
            try:
                for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    try:
                        successful.append(future.result())
                    except Exception as error:
                        failures.append(str(error))
                    _notify(progress, f"Downloaded {len(successful)}/{len(records)} images ({len(failures)} unavailable)", 4 + index * 85 // len(records))
            except BaseException:
                # The progress callback can signal cancellation. Do not let the
                # context manager drain every queued download before exiting;
                # only requests already in progress must finish before cleanup.
                for pending in futures:
                    pending.cancel()
                raise
        if len(successful) < max(9, int(len(records) * 0.8)):
            raise RuntimeError(f"Too many TACO images unavailable ({len(failures)}/{len(records)}); existing dataset was preserved.")
        # Stable order is essential because download completion order is arbitrary.
        successful.sort(key=lambda record: str(record["id"]))
        _notify(progress, "Converting labels and creating independent train/validation/test splits", 92)
        manifest = _write_converted(stage, successful, "TACO official subset", seed, {
            "source_url": SOURCE_URL, "annotations_url": ANNOTATIONS_URL,
            "annotations_sha256": hashlib.sha256(raw).hexdigest(), "requested_images": limit,
            "download_failures": failures, "licenses": coco.get("licenses", []),
            "license_note": "TACO toolkit repository is MIT-licensed. The current official annotation file supplies no image licenses and null image license IDs. Photograph licensing is not verified by this application. See provenance.json and contact the TACO maintainers before redistribution/commercial use.",
        })
        shutil.rmtree(downloads)
        _commit(stage, destination)
        _notify(progress, f"Dataset ready: {len(successful)} images", 100)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _safe_extract(archive_path, directory):
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ARCHIVE_FILES or sum(info.file_size for info in entries) > MAX_ARCHIVE_BYTES:
            raise ValueError("Dataset ZIP exceeds 30,000 files or 4 GiB uncompressed.")
        targets = set()
        for info in entries:
            name = info.filename.replace("\\", "/")
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or ":" in name or "\x00" in name
                    or (info.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError("Unsafe path or symbolic link in dataset ZIP.")
            # Windows treats these names specially; reject to make extraction portable.
            if any(part.endswith((".", " ")) or part.split(".")[0].upper() in
                   {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
                   for part in path.parts):
                raise ValueError("Unsupported Windows filename in ZIP.")
            key = name.rstrip("/").casefold()
            if key in targets:
                raise ValueError("Duplicate archive paths are not accepted.")
            targets.add(key)
            if info.file_size > MAX_IMAGE_BYTES and not name.endswith(".json"):
                raise ValueError("A dataset file exceeds 50 MiB.")
        for info in entries:
            archive.extract(info, directory)


def _find_image(root, file_name):
    relative = PurePosixPath(str(file_name).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or ":" in str(relative):
        raise ValueError("Unsafe image path in COCO annotations.")
    for candidate in (root / str(relative), root / "images" / str(relative)):
        if candidate.is_file():
            return candidate
    matches = list(root.rglob(relative.name))
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Missing or ambiguous COCO image: {file_name}")


def _import_coco(root, annotations, stage, seed, progress):
    coco = json.loads(annotations.read_text(encoding="utf-8-sig"))
    records = _coco_records(coco)
    if not records:
        raise ValueError("No supported TACO classes found in the COCO annotations.")
    downloads = stage / "_downloads"
    downloads.mkdir()
    for index, record in enumerate(records):
        image = record["image"]
        source = _find_image(root, image.get("file_name", ""))
        with Image.open(source) as decoded:
            decoded.load()
            if (decoded.width, decoded.height) != (int(image["width"]), int(image["height"])):
                raise ValueError(f"COCO dimensions do not match image {source.name}.")
            rgb = decoded.convert("RGB")
            rgb.thumbnail((960, 960), Image.Resampling.LANCZOS)
            local = downloads / f"{index}.jpg"
            rgb.save(local, "JPEG", quality=88)
        record["local_path"] = local
        record["content_hash"] = hashlib.sha256(local.read_bytes()).hexdigest()
        _notify(progress, f"Validated COCO image {index+1}/{len(records)}", 10 + index * 75 // len(records))
    manifest = _write_converted(stage, records, "Imported COCO/TACO dataset", seed,
                                {"licenses": coco.get("licenses", [])})
    shutil.rmtree(downloads)
    return manifest


def _import_yolo(root, yaml_path, stage, seed, progress):
    import yaml
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Invalid YOLO dataset YAML.")
    names = config.get("names")
    if isinstance(names, dict):
        try:
            names = [names[i] if i in names else names[str(i)] for i in range(len(names))]
        except (KeyError, TypeError):
            raise ValueError("YOLO class indices must be contiguous starting at zero.")
    if names != CLASSES:
        raise ValueError("YOLO names must be exactly: Plastic bottle, Metal can, Paper and cardboard (in that order).")
    # Only the documented portable directory structure is accepted. YAML paths
    # cannot reference host files, downloads, or locations outside the ZIP.
    base = yaml_path.parent
    if not (base / "images").is_dir():
        raise ValueError("YOLO ZIP must contain images/train, images/val, images/test next to its YAML.")
    if config.get("download"):
        raise ValueError("Executable or remote download entries in YOLO YAML are not accepted.")
    seen, counts, per_split, totals = {}, {}, {}, Counter()
    for split in ("train", "val", "test"):
        image_dir, label_dir = base / "images" / split, base / "labels" / split
        images = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS) if image_dir.exists() else []
        if not images:
            raise ValueError(f"YOLO split '{split}' is missing or has no supported images.")
        target_images, target_labels = stage / "images" / split, stage / "labels" / split
        target_images.mkdir(parents=True)
        target_labels.mkdir(parents=True)
        support = Counter()
        for index, image_path in enumerate(images):
            relative = image_path.relative_to(image_dir)
            label_path = label_dir / relative.with_suffix(".txt")
            if not label_path.is_file():
                raise ValueError(f"Missing label file for {split}/{relative.as_posix()} (empty file required for background).")
            with Image.open(image_path) as image:
                image.load()
                if image.width * image.height > 90_000_000:
                    raise ValueError("Image is too large.")
                rgb = image.convert("RGB")
                digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            if digest in seen and seen[digest] != split:
                raise ValueError(f"Image leakage detected between {seen[digest]} and {split}.")
            seen[digest] = split
            lines = []
            for line in label_path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                values = line.split()
                if len(values) != 5:
                    raise ValueError(f"Detection labels require 5 values per row: {label_path.name}")
                try:
                    cls_float, x, y, w, h = map(float, values)
                except ValueError:
                    raise ValueError(f"Non-numeric label: {label_path.name}")
                if (not all(math.isfinite(v) for v in (cls_float, x, y, w, h)) or
                        cls_float not in (0.0, 1.0, 2.0) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1)
                        or x-w/2 < -1e-5 or x+w/2 > 1+1e-5 or y-h/2 < -1e-5 or y+h/2 > 1+1e-5):
                    raise ValueError(f"Invalid class or normalized bounding box: {label_path.name}")
                support[int(cls_float)] += 1
                lines.append(f"{int(cls_float)} {x:.8f} {y:.8f} {w:.8f} {h:.8f}")
            name = f"{split}_{index:06d}"
            shutil.copy2(image_path, target_images / f"{name}{image_path.suffix.lower()}")
            (target_labels / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if any(support[c] == 0 for c in range(3)):
            raise ValueError(f"Every split must contain all three classes; '{split}' does not.")
        counts[split] = len(images)
        per_split[split] = {"images": len(images), "objects": sum(support.values()),
                            "class_counts": {CLASSES[c]: support[c] for c in range(3)}}
        totals.update(support)
        _notify(progress, f"Validated YOLO {split} split: {len(images)} images", {"train": 40, "val": 65, "test": 90}[split])
    manifest = {"version": 1, "ready": True, "classes": CLASSES, "source": "Imported YOLO dataset", "seed": seed,
                "counts": counts, "class_counts": {CLASSES[c]: totals[c] for c in range(3)}, "per_split": per_split,
                "split_policy": "Preserved provided splits; image-content leakage checked.",
                "license_note": "Imported data: the user is responsible for image rights and attribution."}
    _write_metadata(stage, manifest)
    return manifest


def import_dataset(archive_path: Path, destination: Path, seed=42, progress=None):
    """Import a safe local COCO/TACO or canonical three-class YOLO ZIP atomically."""
    destination, stage = _new_stage(destination)
    extracted = stage / "_import"
    extracted.mkdir()
    try:
        _notify(progress, "Validating and extracting dataset ZIP", 1)
        _safe_extract(archive_path, extracted)
        annotations = list(extracted.rglob("annotations.json"))
        if len(annotations) > 1:
            raise ValueError("ZIP contains multiple annotations.json files.")
        if annotations:
            manifest = _import_coco(annotations[0].parent, annotations[0], stage, int(seed), progress)
        else:
            yamls = [p for p in extracted.rglob("*") if p.name.lower() in ("data.yaml", "dataset.yaml")]
            if len(yamls) != 1:
                raise ValueError("ZIP must include one annotations.json or one data.yaml/dataset.yaml.")
            manifest = _import_yolo(extracted, yamls[0], stage, int(seed), progress)
        shutil.rmtree(extracted)
        _commit(stage, destination)
        _notify(progress, "Dataset imported and validated", 100)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def dataset_summary(destination: Path):
    destination = Path(destination)
    try:
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if (destination / "dataset.yaml").is_file() and all((destination / "images" / s).is_dir() for s in ("train", "val", "test")):
            return manifest
    except (OSError, ValueError):
        pass
    return {"ready": False, "counts": {"train": 0, "val": 0, "test": 0},
            "classes": CLASSES, "source": "No dataset prepared", "class_counts": {}, "per_split": {}}

