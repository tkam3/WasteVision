"""Local FP32 inference with measured whole/tile strategies and sorting rules."""
import base64
import io
import json
import threading
import time
from config import ROOT, BINS, COLORS, MODELS, model_summary, deployment_image_size, deployment_variant, native_deployment_profile
from runtime_device import execution_device

class Detector:
    def __init__(self):
        self.lock = threading.Lock()
        self.loaded = None
        self.model = None

    def detect(self, payload, confidence=0.25, iou=0.7):
        from PIL import Image, ImageOps, ImageDraw, ImageFont
        Image.MAX_IMAGE_PIXELS = 40_000_000
        try:
            image = Image.open(io.BytesIO(payload))
            if image.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                raise ValueError("Use a JPEG, PNG, WebP or BMP image.")
            original = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("The image could not be decoded or is too large.") from exc
        selected = model_summary()
        if not selected["ready"]:
            raise ValueError("No trained waste model is installed. Train a model first.")
        pixels = deployment_image_size(selected.get("details"))
        profile = native_deployment_profile(selected.get("details"))
        variant = deployment_variant(selected.get("details"))
        device = execution_device()
        image = original.copy()
        image.thumbnail((2400, 2400))
        with self.lock:
            import torch
            torch.set_num_threads(4)
            profile_key = json.dumps(profile, sort_keys=True, separators=(',', ':')) if profile else None
            cache_key = (selected['name'], variant, device, profile_key) if profile else (selected['name'], variant, device)
            if profile:
                from resolution_core import verify_portable_sources
                verify_portable_sources(profile, ROOT / 'app')
            if self.loaded != cache_key:
                self.model = None
                if profile:
                    from resolution_core import create_backend
                    self.model = create_backend(MODELS / selected['name'], '0' if device == 'cuda:0' else 'cpu')
                elif variant:
                    from validator_adapter import verify_portable_sources
                    verify_portable_sources(selected['details']['inference_variant'], ROOT / 'app')
                    from inference_core import create_backend
                    self.model = create_backend(MODELS / selected['name'], '0' if device == 'cuda:0' else 'cpu')
                else:
                    from ultralytics import YOLO
                    self.model = YOLO(str(MODELS / selected['name']))
                self.loaded = cache_key
            start = time.perf_counter()
            if profile:
                from resolution_core import infer_original_image
                result = infer_original_image(self.model, original, profile=profile, conf=confidence, iou=iou)
                rows = [(int(row[5]), float(row[4]), list(row[:4])) for row in result['detections'].cpu().tolist()]
                names, views = self.model.names, result['view_metadata']
                inference_context = {'batch_size': 1, 'max_det': 300, 'multi_label': True,
                    'whole_preprocessing': result['whole_preprocessing'], 'imgsz': pixels, 'augment': profile['augment']}
                sx, sy = image.width / original.width, image.height / original.height
            elif variant:
                from inference_core import infer_original_image
                result = infer_original_image(self.model, original, method_id=variant,
                    conf=confidence, iou=iou, tile_microbatch=4)
                rows = [(int(row[5]), float(row[4]), list(row[:4]))
                        for row in result['detections'].cpu().tolist()]
                names, views = self.model.names, result['view_metadata']
                inference_context = {'batch_size':1,'max_det':300,'multi_label':True,
                    'whole_preprocessing':result.get('whole_preprocessing', 'pinned_native_val_rectTrue_pad0.5_batch1')}
                sx, sy = image.width / original.width, image.height / original.height
            else:
                result = self.model.predict(image, conf=confidence, iou=iou, imgsz=pixels,
                    device=device, half=False, verbose=False, max_det=100)[0]
                rows = [(int(box.cls.item()), float(box.conf.item()), box.xyxy[0].tolist())
                        for box in result.boxes] if result.boxes is not None else []
                names, views = result.names, {'tiles': 0, 'legacy_predictor': True}
                inference_context = {'batch_size':1,'max_det':100,'multi_label':False,
                    'whole_preprocessing':'legacy_ultralytics_predict'}
                sx = sy = 1.0
            elapsed = (time.perf_counter() - start) * 1000
            detections = []
            bins = {name: [] for name in ("Plastic", "Metal", "Paper", "Other")}
            for number, (class_id, score, coordinates) in enumerate(rows, 1):
                name = str(names[class_id])
                box = [round(v * (sx if index % 2 == 0 else sy), 1)
                       for index, v in enumerate(coordinates)]
                record = {"id": number, "class_name": name, "confidence": round(score, 5),
                          "box": box, "bin": BINS.get(name, "Other")}
                detections.append(record)
                bins[record['bin']].append(record)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=max(14, min(image.size) // 45))
        line_width = max(2, min(image.size) // 200)
        for item in detections:
            box = item["box"]
            color = COLORS[item["bin"]]
            draw.rectangle(box, outline=color, width=line_width)
            text = f"{item['id']}  {item['class_name']}  {item['confidence']:.0%}"
            bounds = draw.textbbox((0, 0), text, font=font)
            x = min(max(0, box[0]), max(0, image.width - (bounds[2] + 12)))
            y = max(0, box[1] - bounds[3] - 10)
            draw.rectangle((x, y, min(image.width, x + bounds[2] + 12), y + bounds[3] + 8), fill=color)
            draw.text((x + 6, y + 2), text, fill="white", font=font)
        output = io.BytesIO()
        image.save(output, "JPEG", quality=91)
        return {"image": "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode(),
                "width": image.width, "height": image.height, "detections": detections,
                "bins": bins, "elapsed_ms": round(elapsed, 1), "model": selected["name"],
                "coordinate_space": "pixels in returned image after EXIF orientation and resizing",
                "confidence_threshold": confidence, "iou_threshold": iou,
                "inference_image_size": pixels,
                "native_inference_profile": profile,
                "inference_variant": None if profile else (variant or 'legacy_whole_predictor'),
                "device": device, "half": False, "views": views,
                "inference_context": inference_context,
                "source_width": original.width, "source_height": original.height,
                "note": "No detections does not mean no waste. Only the three trained categories are supported."}
