"""Expand TACO training data while freezing an existing independent holdout.

All image/label bytes in the original validation and test sets are retained.
Additional official images are filtered for source, exact-content and perceptual
duplicates before seeded assignment. No model prediction is used for selection.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image
try:
    from .dataset import (ANNOTATIONS_URL, CATEGORY_MAP, CLASSES, SOURCE_URL,
                          _coco_records, _fetch, _new_stage, _commit, _write_metadata)
except ImportError:
    from dataset import (ANNOTATIONS_URL, CATEGORY_MAP, CLASSES, SOURCE_URL,
                         _coco_records, _fetch, _new_stage, _commit, _write_metadata)

def _sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def _dhash(image):
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    value = 0
    for row in range(8):
        for column in range(8):
            value = (value << 1) | int(pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return value

def _distance(first, second):
    return (int(first) ^ int(second)).bit_count()

def frozen_files(root, splits=("val", "test")):
    """A portable byte-level inventory used before and after dataset replacement."""
    root = Path(root)
    return {str(p.relative_to(root)).replace("\\", "/"): _sha(p)
            for kind in ("images", "labels") for split in splits
            for p in sorted((root / kind / split).rglob("*")) if p.is_file() and p.suffix != ".cache"}

def holdout_digest(inventory, split="test"):
    selected = {key: value for key, value in inventory.items() if f"/{split}/" in key}
    return hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def _similar(record, protected, threshold=4):
    for item in protected:
        if record["group"] == item["group"] or record["content_hash"] == item["content_hash"]:
            return True
        if _distance(record["dhash"], item["dhash"]) <= threshold:
            return True
    return False

def _assign_new(records, seed, validation_fraction=0.15):
    """Keep source/content/perceptually matched records in one split."""
    records = sorted(records, key=lambda item: item["id"])
    parent = list(range(len(records)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for index, item in enumerate(records):
        for other in range(index):
            previous = records[other]
            if (item["group"] == previous["group"] or item["content_hash"] == previous["content_hash"]
                    or _distance(item["dhash"], previous["dhash"]) <= 4):
                parent[find(index)] = find(other)
    groups = {}
    for index, item in enumerate(records):
        groups.setdefault(find(index), []).append(item)
    groups = list(groups.values())
    random.Random(seed).shuffle(groups)
    target = max(1, round(len(records) * validation_fraction)) if records else 0
    result = {"train": [], "val": []}
    # Original validation already covers all classes, so no forced class reassignment.
    for group in groups:
        split = "val" if len(result["val"]) < target else "train"
        result[split].extend(group)
    return result

def _load_original(root, provenance, coco):
    images = {item["id"]: item for item in coco["images"]}
    records = []
    for item in provenance:
        file = root / item["file"]
        image = images[item["source_image_id"]]
        label = root / "labels" / item["split"] / (file.stem + ".txt")
        lines = []
        for line in label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields:
                lines.append((int(fields[0]), *map(float, fields[1:])))
        with Image.open(file) as decoded:
            perceptual = _dhash(decoded)
        records.append({"id": image["id"], "image": image, "labels": lines,
                        "classes": sorted({line[0] for line in lines}),
                        "group": item.get("url") or image.get("flickr_url") or str(image["id"]),
                        "local_path": file, "label_path": label,
                        "content_hash": _sha(file), "dhash": perceptual,
                        "download_url": item.get("download_url"), "original_split": item["split"]})
    return records

def expand_taco(destination, baseline_backup, progress=None, seed=42, max_negative=100,
                annotations_cache=None):
    """Download all available target-positive TACO images and a capped negative set.

    The baseline backup must be absent or a byte-identical previous backup. Downloading
    is the only internet operation. Existing data is changed only after full validation.
    """
    destination, stage = _new_stage(destination)
    baseline_backup = Path(baseline_backup).resolve()
    if baseline_backup.is_relative_to(destination) or destination.is_relative_to(baseline_backup):
        raise ValueError("Baseline backup must be outside the active dataset.")
    def notify(message, value):
        if progress:
            progress(str(message), int(value))
    try:
        before = frozen_files(destination)
        baseline_manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        provenance = json.loads((destination / "provenance.json").read_text(encoding="utf-8"))
        if baseline_manifest.get("expansion"):
            raise ValueError("Expand from the original baseline dataset, not an already-expanded dataset.")
        if baseline_backup.exists():
            if frozen_files(baseline_backup) != before:
                raise ValueError("Existing baseline backup does not match the active dataset holdouts.")
        else:
            baseline_backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(destination, baseline_backup)
        notify("Baseline backed up; original validation/test bytes are frozen", 1)
        cache = Path(annotations_cache) if annotations_cache else None
        raw = cache.read_bytes() if cache and cache.is_file() else _fetch(ANNOTATIONS_URL, 20 * 1024 ** 2)
        coco = json.loads(raw)
        positives = _coco_records(coco)
        positive_ids = {item["id"] for item in positives}
        original = _load_original(destination, provenance, coco)
        original_ids = {item["id"] for item in original}
        remaining = [item for item in positives if item["id"] not in original_ids]
        negatives = []
        # Choose only annotated real images containing no selected target category.
        annotated_ids = {item["image_id"] for item in coco["annotations"]}
        for image in coco["images"]:
            if image["id"] in annotated_ids and image["id"] not in positive_ids and image["id"] not in original_ids:
                negatives.append({"id": image["id"], "image": image, "labels": [], "classes": [],
                                  "group": image.get("flickr_url") or image.get("coco_url") or str(image["id"])})
        random.Random(seed + 1).shuffle(negatives)
        train_upgrades = [item for item in original if item["original_split"] == "train"]
        records = remaining + negatives[:int(max_negative)] + train_upgrades
        download_root = stage / "_downloads"
        download_root.mkdir()
        failures = []
        def download(record):
            image = record["image"]
            urls = list(dict.fromkeys(url for url in (image.get("flickr_url"), image.get("coco_url"), image.get("flickr_640_url")) if url))
            last = None
            for url in urls:
                try:
                    content = _fetch(url)
                    with Image.open(io.BytesIO(content)) as decoded:
                        if decoded.width * decoded.height > 90_000_000:
                            raise ValueError("Source image is too large.")
                        expected = float(image["width"]) / float(image["height"])
                        if abs((decoded.width / decoded.height) / expected - 1) > 0.025:
                            raise ValueError("Image/annotation aspect ratios disagree.")
                        rgb = decoded.convert("RGB")
                        perceptual = _dhash(rgb)
                        rgb.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                        dimensions = rgb.size
                        local = download_root / (str(record["id"]) + ".jpg")
                        rgb.save(local, "JPEG", quality=92)
                    return {**record, "local_path": local, "download_url": url,
                            "content_hash": _sha(local), "dhash": perceptual, "dimensions": dimensions}
                except Exception as exc:
                    last = exc
            raise RuntimeError(f"Image {record['id']} unavailable: {last}")
        downloaded = []
        notify(f"Downloading {len(remaining)} additional positives, {min(len(negatives), int(max_negative))} negatives and {len(train_upgrades)} higher-resolution training originals", 3)
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            futures = {pool.submit(download, item): item for item in records}
            try:
                for number, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    try:
                        downloaded.append(future.result())
                    except Exception as exc:
                        failures.append(str(exc))
                    notify(f"Downloaded {len(downloaded)}/{len(records)} additional images ({len(failures)} excluded)",
                           3 + number * 77 // max(1, len(records)))
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        replacements = {item["id"]: item for item in downloaded if item["id"] in original_ids}
        upgraded_count = 0
        upgraded_ids = []
        for index, item in enumerate(original):
            if item["id"] not in replacements:
                continue
            replacement = replacements[item["id"]]
            with Image.open(item["local_path"]) as decoded:
                previous_size = max(decoded.size)
            if max(replacement["dimensions"]) > previous_size:
                original[index] = replacement
                upgraded_count += 1
                upgraded_ids.append(item["id"])
        downloaded = [item for item in downloaded if item["id"] not in original_ids]
        protected = [item for item in original if item["original_split"] in ("val", "test")]
        rejected_duplicates = []
        fixed = {"train": [], "val": [], "test": []}
        preexisting_near_holdouts = []
        for item in original:
            if item["original_split"] == "train" and _similar(item, protected):
                preexisting_near_holdouts.append(item["id"])
            fixed[item["original_split"]].append(item)
        # Avoid both holdout leakage and duplicate representations of original train data.
        accepted = []
        for item in sorted(downloaded, key=lambda value: value["id"]):
            if _similar(item, original):
                rejected_duplicates.append({"id": item["id"], "reason": "Source, exact or dHash duplicate of baseline image"})
            else:
                accepted.append(item)
        added = _assign_new(accepted, seed)
        for split in ("train", "val"):
            fixed[split].extend(added[split])
        class_counts = Counter()
        per_split = {}
        new_provenance = []
        for split, items in fixed.items():
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)
            support = Counter()
            for item in sorted(items, key=lambda value: value["id"]):
                stem = f"taco_{item['id']}"
                target = stage / "images" / split / (stem + ".jpg")
                shutil.copy2(item["local_path"], target)
                label_target = stage / "labels" / split / (stem + ".txt")
                if item.get("label_path"):
                    shutil.copy2(item["label_path"], label_target)
                else:
                    lines = [f"{line[0]} " + " ".join(f"{value:.8f}" for value in line[1:]) for line in item["labels"]]
                    label_target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                support.update(line[0] for line in item["labels"])
                image = item["image"]
                new_provenance.append({"source_image_id": item["id"], "split": split,
                                       "file": f"images/{split}/{stem}.jpg", "original_file": image.get("file_name"),
                                       "url": item["group"], "download_url": item.get("download_url"),
                                       "license_id": image.get("license"), "sha256": item["content_hash"],
                                       "dhash64": f"{item['dhash']:016x}", "negative": not bool(item["labels"]),
                                       "preserved_from_baseline": bool(item.get("original_split"))})
            per_split[split] = {"images": len(items), "objects": sum(support.values()),
                                "negative_images": sum(not bool(item["labels"]) for item in items),
                                "class_counts": {CLASSES[c]: support[c] for c in range(3)}}
            class_counts.update(support)
        after = frozen_files(stage)
        # Existing validation members are a subset of expanded validation; exact test membership is unchanged.
        if any(after.get(path) != digest for path, digest in before.items()):
            raise RuntimeError("Frozen validation/test bytes changed; refusing dataset replacement.")
        if {k: v for k, v in before.items() if "/test/" in k} != {k: v for k, v in after.items() if "/test/" in k}:
            raise RuntimeError("Test split membership changed; refusing dataset replacement.")
        for split in fixed:
            if any(per_split[split]["class_counts"][name] == 0 for name in CLASSES):
                raise RuntimeError("Expanded split lost a supported target class.")
        shutil.rmtree(download_root)
        manifest = {"version": 2, "ready": True, "classes": CLASSES,
                    "source": "Expanded official TACO with frozen baseline test set", "seed": seed,
                    "counts": {split: len(items) for split, items in fixed.items()},
                    "class_counts": {CLASSES[c]: class_counts[c] for c in range(3)}, "per_split": per_split,
                    "mapping": CATEGORY_MAP,
                    "split_policy": "Original test members and bytes frozen; original validation bytes preserved; new source/content/dHash groups assigned 85/15 train/validation.",
                    "source_url": SOURCE_URL, "annotations_url": ANNOTATIONS_URL,
                    "annotations_sha256": hashlib.sha256(raw).hexdigest(),
                    "expansion": {"all_official_images": len(coco["images"]), "all_target_positive_images": len(positives),
                                  "baseline_counts": baseline_manifest["counts"], "downloaded_new_images": len(downloaded),
                                  "upgraded_baseline_training_images": upgraded_count,
                                  "upgraded_baseline_training_image_ids": upgraded_ids,
                                  "preexisting_perceptually_similar_train_ids": preexisting_near_holdouts,
                                  "added_train": len(added["train"]), "added_validation": len(added["val"]),
                                  "frozen_test_sha256": holdout_digest(before), "frozen_test_files": len([p for p in before if "/test/" in p]),
                                  "dhash_exclusion_distance": 4, "duplicate_exclusions": rejected_duplicates},
                    "download_failures": failures,
                    "limitations": ["Only the three selected material categories are labeled; other categories are background.",
                                    "The frozen test set contains only 33 images, so comparative estimates remain uncertain.",
                                    "Source/content/dHash filtering reduces duplication but does not establish perfect scene separation."],
                    "licenses": coco.get("licenses", []), "license_note": baseline_manifest.get("license_note")}
        _write_metadata(stage, manifest)
        (stage / "provenance.json").write_text(json.dumps(new_provenance, indent=2), encoding="utf-8")
        (stage / "frozen-baseline-holdouts.json").write_text(json.dumps(before, indent=2, sort_keys=True), encoding="utf-8")
        _commit(stage, destination)
        notify(f"Expanded dataset ready: {sum(manifest['counts'].values())} images; original test set unchanged", 100)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination")
    parser.add_argument("baseline_backup")
    parser.add_argument("--annotations-cache")
    parser.add_argument("--negative", type=int, default=100)
    arguments = parser.parse_args()
    result = expand_taco(arguments.destination, arguments.baseline_backup, max_negative=arguments.negative,
                         annotations_cache=arguments.annotations_cache,
                         progress=lambda message, value: print(f"{value:3d}% {message}", flush=True))
    print(json.dumps(result, indent=2), flush=True)
