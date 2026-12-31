"""Add additional human-submitted TACO images without changing prior holdouts.

These labels are explicitly unreviewed upstream submissions. Geometric validation
and a stratified visual spot check reduce obvious errors; they do not certify every
annotation. Model predictions are never used to invent or replace labels.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import math
import random
import shutil
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps
try:
    from .dataset import CLASSES, CATEGORY_MAP, _normalized_box, _fetch, _new_stage, _commit, _write_metadata
    from .expand_dataset import _dhash, _distance, _assign_new, frozen_files, holdout_digest
except ImportError:
    from dataset import CLASSES, CATEGORY_MAP, _normalized_box, _fetch, _new_stage, _commit, _write_metadata
    from expand_dataset import _dhash, _distance, _assign_new, frozen_files, holdout_digest

UNOFFICIAL_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations_unofficial.json"
ALLOWED_IMAGE_HOSTS = {"img.tacodataset.org", "olm-s3.s3.eu-west-1.amazonaws.com"}
PREPROCESS_VERSION = 2

def _orientation_header(url):
    """Read a bounded JPEG header instead of downloading a cached photo again."""
    if not valid_image_url(url):
        raise ValueError("Unapproved source URL.")
    request = urllib.request.Request(url, headers={"User-Agent": "WasteVision/1.0 annotation orientation QA",
                                                   "Range": "bytes=0-262143"})
    with urllib.request.urlopen(request, timeout=25) as response:
        if not valid_image_url(response.geturl()):
            raise ValueError("Source redirected outside the approved image hosts.")
        payload = response.read(262144)
    with Image.open(io.BytesIO(payload)) as source:
        if source.format != "JPEG":
            raise ValueError("Non-JPEG source requires a complete orientation check.")
        return int(source.getexif().get(274, 1)), source.size

def _apply_orientation(image, orientation):
    operations = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                  4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                  6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                  8: Image.Transpose.ROTATE_90}
    return image.transpose(operations[orientation]) if orientation in operations else image.copy()

def _aspect_matches(size, metadata):
    expected = float(metadata["width"]) / float(metadata["height"])
    return abs((size[0] / size[1]) / expected - 1) <= 0.025

def _sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def source_keys(record):
    """Use URL identities across thumbnail/original forms, never COCO raw IDs."""
    result = set()
    for key in ("url", "download_url", "flickr_url", "flickr_640_url", "coco_url"):
        value = record.get(key)
        if not value:
            continue
        parsed = urlsplit(str(value))
        host = (parsed.hostname or "").lower()
        result.add(host + parsed.path)
        stem = Path(parsed.path).stem
        token = stem.split("_")[0]
        if host == "img.tacodataset.org" and token.isdigit():
            result.add("taco-photo:" + token)
    return result

def valid_image_url(url):
    try:
        parsed = urlsplit(str(url))
        return (parsed.scheme == "https" and parsed.hostname in ALLOWED_IMAGE_HOSTS
                and not parsed.username and not parsed.password and parsed.port in (None, 443))
    except ValueError:
        return False

def box_iou(first, second):
    def corners(box):
        _, x, y, width, height = box
        return x - width / 2, y - height / 2, x + width / 2, y + height / 2
    a, b = corners(first), corners(second)
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = first[3] * first[4] + second[3] * second[4] - intersection
    return intersection / union if union > 0 else 0.0

def quality_records(coco):
    """Validate dimensions/target boxes and remove duplicate same-class boxes."""
    categories = {item["id"]: CATEGORY_MAP.get(str(item.get("name", "")).strip().lower())
                  for item in coco.get("categories", [])}
    images = {}
    for image in coco.get("images", []):
        identity = image.get("id")
        if not isinstance(identity, int) or isinstance(identity, bool) or identity < 0 or identity in images:
            raise ValueError("Unofficial image IDs must be unique nonnegative integers.")
        images[identity] = image
    annotations = {}
    bad_images = set()
    rejected = Counter()
    for annotation in coco.get("annotations", []):
        identity = annotation.get("image_id")
        image = images.get(identity)
        category = categories.get(annotation.get("category_id"))
        if image is None or category is None or annotation.get("iscrowd", 0):
            continue
        width, height = image.get("width"), image.get("height")
        if (not isinstance(width, (int, float)) or not isinstance(height, (int, float))
                or not math.isfinite(width) or not math.isfinite(height) or width < 16 or height < 16):
            rejected["missing_or_invalid_dimensions"] += 1
            bad_images.add(identity)
            continue
        box = _normalized_box(annotation.get("bbox"), width, height)
        if box is None:
            rejected["invalid_or_empty_box"] += 1
            bad_images.add(identity)
            continue
        # A source box smaller than one pixel is not a reliable localized label.
        if box[2] * width < 1 or box[3] * height < 1:
            rejected["subpixel_box"] += 1
            bad_images.add(identity)
            continue
        raw_width, raw_height = map(float, annotation["bbox"][2:])
        if box[2] * width * box[3] * height < 0.5 * raw_width * raw_height:
            rejected["mostly_outside_image_box"] += 1
            bad_images.add(identity)
            continue
        target = (category, *box)
        accepted = annotations.setdefault(identity, [])
        if any(old["box"][0] == category and box_iou(old["box"], target) >= 0.98 for old in accepted):
            rejected["duplicate_same_class_box_iou_098"] += 1
            continue
        accepted.append({"box": target, "annotation_id": annotation.get("id"),
                         "original_bbox": annotation["bbox"]})
    result = []
    for identity, boxes in annotations.items():
        if identity in bad_images:
            rejected["images_excluded_for_invalid_target_annotation"] += 1
            continue
        image = images[identity]
        urls = list(dict.fromkeys(url for url in (image.get("flickr_url"), image.get("coco_url"), image.get("flickr_640_url")) if url and valid_image_url(url)))
        if not urls:
            rejected["no_allowed_https_image_source"] += 1
            continue
        result.append({"id": identity, "image": image, "labels": [item["box"] for item in boxes],
                       "annotation_records": boxes, "classes": sorted({item["box"][0] for item in boxes}),
                       "urls": urls, "source_keys": source_keys(image),
                       "group": str(image.get("flickr_url") or urls[0])})
    return sorted(result, key=lambda item: item["id"]), dict(rejected)

def _existing_records(root):
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    records = []
    for row in provenance:
        image_path = (root / row["file"]).resolve()
        if not image_path.is_relative_to(root):
            raise ValueError("Existing provenance references a file outside its dataset.")
        with Image.open(image_path) as decoded:
            perceptual = _dhash(decoded)
        records.append({"source_keys": source_keys(row), "content_hash": _sha(image_path),
                        "dhash": perceptual, "group": row.get("url") or row["file"],
                        "file": row["file"], "split": row["split"]})
    return records, provenance

def duplicate_reason(record, existing, threshold=4):
    for reference in existing:
        if record["source_keys"] & reference["source_keys"]:
            return "same_source_url", reference.get("file", reference.get("id"))
        if record["content_hash"] == reference["content_hash"]:
            return "same_image_content", reference.get("file", reference.get("id"))
        if _distance(record["dhash"], reference["dhash"]) <= threshold:
            return "near_duplicate_dhash", reference.get("file", reference.get("id"))
    return None

def prepare_extension(destination, baseline_backup, progress=None, seed=314, annotations_cache=None,
                      max_new=None, download_cache=None, max_workers=12, excluded_source_ids=None):
    """Stage a complete extension; active data is never replaced by this function."""
    destination, stage = _new_stage(destination)
    baseline_backup = Path(baseline_backup).resolve()
    if baseline_backup.is_relative_to(destination) or destination.is_relative_to(baseline_backup):
        raise ValueError("Backup must be outside the active dataset.")
    def notify(message, value):
        if progress:
            progress(str(message), int(value))
    keep_stage = False
    try:
        inventory = frozen_files(destination, ("train", "val", "test"))
        holdouts = frozen_files(destination)
        old_manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if old_manifest.get("extension", {}).get("source_url") == UNOFFICIAL_URL:
            raise ValueError("This source was already added. Start from the v2 backup for a fresh run.")
        if baseline_backup.exists():
            if frozen_files(baseline_backup, ("train", "val", "test")) != inventory:
                raise ValueError("Existing backup is not byte-identical to current data.")
        else:
            baseline_backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(destination, baseline_backup)
        notify("Backed up all current images and labels; prior validation/test members frozen", 1)
        raw = Path(annotations_cache).read_bytes() if annotations_cache else _fetch(UNOFFICIAL_URL, 30 * 1024 ** 2)
        annotation_hash = hashlib.sha256(raw).hexdigest()
        coco = json.loads(raw)
        records, rejected_annotations = quality_records(coco)
        manual_exclusions = {int(value) for value in (excluded_source_ids or [])}
        records = [record for record in records if record["id"] not in manual_exclusions]
        existing, provenance = _existing_records(destination)
        known_sources = set().union(*(item["source_keys"] for item in existing))
        exclusions = [{"source_record_id": f"unofficial:{item['id']}", "reason": "same_source_url"}
                      for item in records if item["source_keys"] & known_sources]
        records = [item for item in records if not item["source_keys"] & known_sources]
        if max_new is not None:
            records = records[:max(0, int(max_new))]
        cache_root = Path(download_cache).resolve() / annotation_hash[:16] if download_cache else stage / "_downloads"
        cache_root.mkdir(parents=True, exist_ok=True)
        failures = []
        def download(record):
            image = record["image"]
            local = cache_root / f"unoff_{record['id']}.jpg"
            receipt_path = local.with_suffix(".json")
            if local.exists() and receipt_path.exists():
                try:
                    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if receipt["sha256"] == _sha(local) and receipt["source_url"] in record["urls"]:
                        if receipt.get("preprocess_version") != PREPROCESS_VERSION:
                            orientation, source_dimensions = _orientation_header(receipt["source_url"])
                            with Image.open(local) as decoded:
                                corrected = _apply_orientation(decoded.convert("RGB"), orientation)
                            if not _aspect_matches(corrected.size, image):
                                raise ValueError("EXIF-oriented cached image/annotation dimensions disagree.")
                            if orientation != 1:
                                corrected.save(local, "JPEG", quality=92)
                            receipt.update({"sha256": _sha(local), "preprocess_version": PREPROCESS_VERSION,
                                            "source_exif_orientation": orientation,
                                            "source_dimensions": source_dimensions, "orientation_applied": orientation != 1})
                            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
                        with Image.open(local) as decoded:
                            if not _aspect_matches(decoded.size, image):
                                raise ValueError("Cached oriented image/annotation aspect ratios disagree.")
                            return {**record, "local_path": local, "content_hash": receipt["sha256"],
                                    "dhash": _dhash(decoded), "download_url": receipt["source_url"], "dimensions": decoded.size,
                                    "source_exif_orientation": receipt.get("source_exif_orientation", 1)}
                except (ValueError, KeyError, OSError):
                    pass
            last = None
            for url in record["urls"]:
                try:
                    payload = _fetch(url)
                    with Image.open(io.BytesIO(payload)) as decoded:
                        if decoded.width * decoded.height > 90_000_000:
                            raise ValueError("Source exceeds the image pixel limit.")
                        orientation = int(decoded.getexif().get(274, 1))
                        source_dimensions = decoded.size
                        rgb = ImageOps.exif_transpose(decoded).convert("RGB")
                        if not _aspect_matches(rgb.size, image):
                            raise ValueError("Image/annotation aspect ratios disagree.")
                        perceptual = _dhash(rgb)
                        rgb.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                        dimensions = rgb.size
                        rgb.save(local, "JPEG", quality=92)
                    content_hash = _sha(local)
                    receipt_path.write_text(json.dumps({"sha256": content_hash, "source_url": url,
                                                       "preprocess_version": PREPROCESS_VERSION,
                                                       "source_exif_orientation": orientation,
                                                       "source_dimensions": source_dimensions,
                                                       "orientation_applied": orientation != 1}), encoding="utf-8")
                    return {**record, "local_path": local, "content_hash": content_hash,
                            "dhash": perceptual, "download_url": url, "dimensions": dimensions,
                            "source_exif_orientation": orientation}
                except Exception as exc:
                    last = exc
            raise RuntimeError(f"Unofficial image {record['id']} unavailable: {last}")
        downloaded = []
        notify(f"Downloading {len(records)} additional human-labeled positive images", 3)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(24, int(max_workers)))) as pool:
            futures = {pool.submit(download, record): record for record in records}
            try:
                for number, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    try:
                        downloaded.append(future.result())
                    except Exception as exc:
                        failures.append(str(exc))
                    notify(f"Downloaded {len(downloaded)}/{len(records)} images; {len(failures)} source/alignment exclusions", 3 + number * 72 // max(1, len(records)))
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        accepted = []
        # Prefer the most completely annotated representation if upstream repeats a source.
        for record in sorted(downloaded, key=lambda item: (-len(item["labels"]), item["id"])):
            reason = duplicate_reason(record, existing)
            if reason:
                exclusions.append({"source_record_id": f"unofficial:{record['id']}", "reason": reason[0], "duplicate_of": reason[1]})
                continue
            exact = next((old for old in accepted if old["content_hash"] == record["content_hash"] or old["source_keys"] & record["source_keys"]), None)
            if exact:
                exclusions.append({"source_record_id": f"unofficial:{record['id']}", "reason": "duplicate_new_source_or_content", "duplicate_of": f"unofficial:{exact['id']}"})
                continue
            accepted.append(record)
        if not accepted:
            raise ValueError("No usable independent new target images remained.")
        added = _assign_new(accepted, seed, validation_fraction=0.15)
        notify("Copying old data unchanged and assembling protected splits", 80)
        for item in destination.iterdir():
            if item.is_dir():
                shutil.copytree(item, stage / item.name)
            else:
                shutil.copy2(item, stage / item.name)
        added_provenance = []
        for split, items in added.items():
            for record in items:
                stem = f"unoff_{record['id']}"
                relative = f"images/{split}/{stem}.jpg"
                target = stage / relative
                if target.exists():
                    raise ValueError("Namespaced source filename collision.")
                shutil.copy2(record["local_path"], target)
                label_file = stage / "labels" / split / (stem + ".txt")
                lines = [f"{line[0]} " + " ".join(f"{value:.8f}" for value in line[1:]) for line in record["labels"]]
                label_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                image = record["image"]
                added_provenance.append({"source_dataset": "taco_unofficial", "source_record_id": f"unofficial:{record['id']}",
                                         "source_image_id": record["id"], "split": split, "file": relative,
                                         "original_file": image.get("file_name"), "url": record["group"],
                                         "download_url": record["download_url"], "license_id": image.get("license"),
                                         "sha256": record["content_hash"], "dhash64": f"{record['dhash']:016x}",
                                         "negative": False, "annotation_review_status": "upstream human submission; not centrally reviewed",
                                         "source_exif_orientation": record.get("source_exif_orientation", 1),
                                         "exif_transpose_applied": record.get("source_exif_orientation", 1) != 1,
                                         "annotation_records": record["annotation_records"], "annotation_source_sha256": annotation_hash})
        after = frozen_files(stage, ("train", "val", "test"))
        if any(after.get(path) != digest for path, digest in inventory.items()):
            raise RuntimeError("Existing image/label bytes changed during staging.")
        if {k: v for k, v in holdouts.items() if "/test/" in k} != {k: v for k, v in after.items() if "/test/" in k}:
            raise RuntimeError("Test members changed during extension.")
        counts, per_split, class_counts = {}, {}, Counter()
        for split in ("train", "val", "test"):
            support = Counter()
            negatives = 0
            labels = list((stage / "labels" / split).glob("*.txt"))
            for label in labels:
                contents = label.read_text(encoding="utf-8").splitlines()
                if not any(line.strip() for line in contents):
                    negatives += 1
                support.update(int(line.split()[0]) for line in contents if line.strip())
            counts[split] = len(labels)
            per_split[split] = {"images": len(labels), "objects": sum(support.values()), "negative_images": negatives,
                                "class_counts": {CLASSES[c]: support[c] for c in range(3)}}
            class_counts.update(support)
        manifest = {**old_manifest, "version": 3, "source": "Official TACO plus additional unreviewed human submissions",
                    "counts": counts, "per_split": per_split, "class_counts": {CLASSES[c]: class_counts[c] for c in range(3)},
                    "real_source_image_counts": counts.copy(), "derived_image_counts": {name: 0 for name in counts},
                    "split_policy": "All prior members retained in their original split; new near-duplicate/source groups assigned85/15 train/validation; no new test images.",
                    "extension": {"source_url": UNOFFICIAL_URL, "annotations_sha256": annotation_hash,
                                  "upstream_review_status": "human submitted; not centrally reviewed", "seed": seed,
                                  "previous_counts": old_manifest["counts"], "source_positive_candidates": len(records),
                                  "downloaded_images": len(downloaded), "accepted_new_images": len(accepted),
                                  "added_train": len(added["train"]), "added_validation": len(added["val"]),
                                  "annotation_rejections": rejected_annotations, "download_failures": failures,
                                  "preprocess_version": PREPROCESS_VERSION,
                                  "manual_visual_excluded_source_ids": sorted(manual_exclusions),
                                  "source_orientation_counts": dict(Counter(str(record.get("source_exif_orientation", 1)) for record in accepted)),
                                  "duplicate_exclusions": exclusions, "frozen_v2_holdout_test_sha256": holdout_digest(holdouts),
                                  "dhash_exclusion_distance": 4, "filenames_namespace": "unoff_<raw_id>",
                                  "validation_quality_note": "New validation includes unreviewed source labels; old official validation remains identifiable."},
                    "limitations": list(old_manifest.get("limitations", [])) + [
                        "Additional source annotations are human-submitted and not centrally reviewed; geometric checks and a stratified visual spot check are not full label certification."]}
        _write_metadata(stage, manifest)
        (stage / "provenance.json").write_text(json.dumps(provenance + added_provenance, indent=2), encoding="utf-8")
        (stage / "frozen-v2-holdouts.json").write_text(json.dumps(holdouts, indent=2, sort_keys=True), encoding="utf-8")
        source_folder = stage / "source_annotations"
        source_folder.mkdir(exist_ok=True)
        (source_folder / "taco_unofficial.json").write_bytes(raw)
        preparation = {"destination": str(destination), "baseline_backup": str(baseline_backup),
                       "old_file_inventory": inventory, "new_provenance": added_provenance,
                       "manifest": manifest, "stage": str(stage), "quality_review_required": True}
        (stage / "extension-preparation.json").write_text(json.dumps(preparation, indent=2), encoding="utf-8")
        # A local stage-only download cache is no longer needed in the staged dataset.
        if not download_cache and cache_root.exists():
            shutil.rmtree(cache_root)
        keep_stage = True
        notify(f"Staged {sum(counts.values())} images, with {len(accepted)} new real sources; visual review required before commit", 95)
        return preparation
    finally:
        if not keep_stage and stage.exists():
            if stage.parent != destination.parent or not stage.name.startswith(f".{destination.name}-prepare-"):
                raise RuntimeError("Unsafe staging cleanup path.")
            shutil.rmtree(stage)

def prune_stage(stage, excluded_source_ids):
    """Remove only explicitly rejected NEW images; never alter existing members."""
    stage = Path(stage).resolve()
    preparation = json.loads((stage / "extension-preparation.json").read_text(encoding="utf-8"))
    destination = Path(preparation["destination"]).resolve()
    if stage.parent != destination.parent or not stage.name.startswith(f".{destination.name}-prepare-"):
        raise ValueError("Stage is not a controlled sibling of the destination.")
    excluded = {int(identity) for identity in excluded_source_ids}
    removed = [row for row in preparation["new_provenance"] if row["source_image_id"] in excluded]
    for row in removed:
        image = (stage / row["file"]).resolve()
        label = (stage / "labels" / row["split"] / (Path(row["file"]).stem + ".txt")).resolve()
        if (not image.is_relative_to(stage) or not label.is_relative_to(stage)
                or image.name != f"unoff_{row['source_image_id']}.jpg"):
            raise ValueError("Unsafe new-image exclusion path.")
        image.unlink(missing_ok=True)
        label.unlink(missing_ok=True)
    retained = [row for row in preparation["new_provenance"] if row["source_image_id"] not in excluded]
    if not retained:
        raise ValueError("No new images remain; keep the existing dataset instead.")
    provenance = json.loads((stage / "provenance.json").read_text(encoding="utf-8"))
    provenance = [row for row in provenance if not (row.get("source_dataset") == "taco_unofficial" and row["source_image_id"] in excluded)]
    counts, per_split, totals = {}, {}, Counter()
    for split in ("train", "val", "test"):
        labels = list((stage / "labels" / split).glob("*.txt"))
        support, negatives = Counter(), 0
        for label in labels:
            lines = [line for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                negatives += 1
            support.update(int(line.split()[0]) for line in lines)
        counts[split] = len(labels)
        per_split[split] = {"images": len(labels), "objects": sum(support.values()), "negative_images": negatives,
                            "class_counts": {CLASSES[c]: support[c] for c in range(3)}}
        totals.update(support)
    manifest = preparation["manifest"]
    manifest.update({"counts": counts, "per_split": per_split,
                     "class_counts": {CLASSES[c]: totals[c] for c in range(3)},
                     "real_source_image_counts": counts.copy(), "derived_image_counts": {name: 0 for name in counts}})
    extension = manifest["extension"]
    extension["manual_visual_excluded_source_ids"] = sorted(set(extension.get("manual_visual_excluded_source_ids", [])) | excluded)
    extension.update({"accepted_new_images": len(retained),
                      "added_train": sum(row["split"] == "train" for row in retained),
                      "added_validation": sum(row["split"] == "val" for row in retained)})
    staged_inventory = frozen_files(stage, ("train", "val", "test"))
    if any(staged_inventory.get(name) != digest for name, digest in preparation["old_file_inventory"].items()):
        raise RuntimeError("Existing image/label bytes changed during pruning.")
    preparation["new_provenance"] = retained
    preparation["manifest"] = manifest
    _write_metadata(stage, manifest)
    (stage / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (stage / "extension-preparation.json").write_text(json.dumps(preparation, indent=2), encoding="utf-8")
    return {"removed_new_images": len(removed), "retained_new_images": len(retained), "counts": counts,
            "all_existing_files_preserved": True}

def scene_duplicate_exclusion_plan(records, edges):
    """Keep every existing split; reject only conflicting new source images.

    Edges are evidence from pixel/hash/feature matching or explicit scene review.
    No label is generated and no record moves between splits.
    """
    parent = list(range(len(records)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for edge in edges:
        parent[find(edge["first"])] = find(edge["second"])
    groups = {}
    for index, row in enumerate(records):
        groups.setdefault(find(index), []).append(index)
    exclusions, clusters = set(), []
    for members in groups.values():
        if len(members) < 2 or not any(records[index]["is_new"] for index in members):
            continue
        old_holdout = any(not records[index]["is_new"] and records[index]["split"] in ("val", "test") for index in members)
        train = any(records[index]["split"] == "train" for index in members)
        removed = [index for index in members if records[index]["is_new"]
                   and (old_holdout or (train and records[index]["split"] == "val"))]
        exclusions.update(records[index]["source_image_id"] for index in removed)
        clusters.append({"members": [records[index] for index in members],
                         "excluded_new_source_ids": [records[index]["source_image_id"] for index in removed],
                         "policy": "Preserve old holdout; reject all new matches" if old_holdout else
                                   "Keep training members; reject conflicting new validation" if train else
                                   "Already entirely validation"})
    return {"clusters": clusters, "excluded_new_source_ids": sorted(exclusions)}


def commit_extension(stage, destination, review_report):
    """Commit only a visually reviewed stage whose old dataset is still identical."""
    stage, destination = Path(stage).resolve(), Path(destination).resolve()
    if stage.parent != destination.parent or not stage.name.startswith(f".{destination.name}-prepare-"):
        raise ValueError("Stage is not a controlled sibling of the destination.")
    preparation = json.loads((stage / "extension-preparation.json").read_text(encoding="utf-8"))
    current = frozen_files(destination, ("train", "val", "test"))
    if current != preparation["old_file_inventory"]:
        raise RuntimeError("Active source data changed since preparation; refusing commit.")
    backup = Path(preparation["baseline_backup"]).resolve()
    for name in ("manifest.json", "provenance.json"):
        if _sha(destination / name) != _sha(backup / name):
            raise RuntimeError("Active source metadata changed since preparation; refusing commit.")
    review = json.loads(Path(review_report).read_text(encoding="utf-8"))
    if review.get("stage") != str(stage) or review.get("reviewed_image_count", 0) < min(24, preparation["manifest"]["extension"]["accepted_new_images"]):
        raise ValueError("A matching stratified visual review of at least24 new images is required.")
    if review.get("status") != "passed" or review.get("source_annotations_sha256") != preparation["manifest"]["extension"]["annotations_sha256"]:
        raise ValueError("Visual review is missing, failed or refers to another source.")
    retained_source_ids = {row["source_image_id"] for row in preparation["new_provenance"]}
    retained_annotation_ids = {record["annotation_id"] for row in preparation["new_provenance"] for record in row["annotation_records"]}
    if (review.get("full_annotation_crop_audit_complete") is not True
            or not retained_source_ids.issubset(set(review.get("reviewed_image_ids", [])))
            or not retained_annotation_ids.issubset(set(review.get("reviewed_annotation_ids", [])))):
        raise ValueError("Complete crop-audit coverage of every retained new source and target annotation is required.")
    staged = frozen_files(stage, ("train", "val", "test"))
    expected_test = {path: digest for path, digest in preparation["old_file_inventory"].items() if "/test/" in path}
    staged_test = {path: digest for path, digest in staged.items() if "/test/" in path}
    if staged_test != expected_test:
        raise RuntimeError("Staged test membership or bytes changed after preparation; refusing commit.")
    if any(staged.get(path) != digest for path, digest in current.items()):
        raise RuntimeError("Staged prior data does not match the active source.")
    for row in preparation["new_provenance"]:
        image = stage / row["file"]
        label = stage / "labels" / row["split"] / (Path(row["file"]).stem + ".txt")
        expected = "\n".join(f"{record['box'][0]} " + " ".join(f"{value:.8f}" for value in record["box"][1:])
                             for record in row["annotation_records"]) + "\n"
        if _sha(image) != row["sha256"] or label.read_text(encoding="utf-8") != expected:
            raise RuntimeError("A staged new image or its human-label coordinates changed after preparation.")
    (stage / "v3-source-quality-review.json").write_text(json.dumps(review, indent=2), encoding="utf-8")
    _commit(stage, destination)
    return json.loads((destination / "manifest.json").read_text(encoding="utf-8"))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("destination")
    prepare.add_argument("backup")
    prepare.add_argument("--annotations-cache")
    prepare.add_argument("--download-cache")
    prepare.add_argument("--max-new", type=int)
    prepare.add_argument("--excluded-source-ids", help="JSON list of source image IDs rejected by visual review")
    prepare.add_argument("--result", required=True)
    commit = commands.add_parser("commit")
    commit.add_argument("stage")
    commit.add_argument("destination")
    commit.add_argument("--review-report", required=True)
    prune = commands.add_parser("prune")
    prune.add_argument("stage")
    prune.add_argument("--excluded-source-ids", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare_extension(args.destination, args.backup, annotations_cache=args.annotations_cache,
                                   download_cache=args.download_cache, max_new=args.max_new,
                                   excluded_source_ids=json.loads(Path(args.excluded_source_ids).read_text()) if args.excluded_source_ids else None,
                                   progress=lambda message, value: print(f"{value:3d}% {message}", flush=True))
        Path(args.result).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"stage": result["stage"], "counts": result["manifest"]["counts"],
                          "new_images": result["manifest"]["extension"]["accepted_new_images"]}, indent=2))
    elif args.action == "prune":
        print(json.dumps(prune_stage(args.stage, json.loads(Path(args.excluded_source_ids).read_text())), indent=2))
    else:
        print(json.dumps(commit_extension(args.stage, args.destination, args.review_report), indent=2))
