"""Loopback-only HTTP application. No cloud or external web service required."""
import io
import json
import mimetypes
import os
import platform
import re
import sys
import threading
import urllib.parse
import uuid
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from config import ROOT, DATA, MODELS, REPORTS, STATE, CLASSES, setup, registry, model_summary, read_json, write_json
from jobs import Jobs
from engine import Detector
from runtime_device import device_info

setup()
JOBS = Jobs()
DETECTOR = Detector()
MUTATION_LOCK = threading.Lock()

def current_metrics():
    value = read_json(REPORTS / "latest.json")
    if not value or value.get("model") != registry().get("active"):
        return None
    from worker import fingerprint
    if value.get("dataset_fingerprint") != fingerprint():
        return None
    return value

def status():
    from dataset import dataset_summary
    models = registry()
    try:
        from importlib.metadata import version
        torch_version = version("torch")
    except Exception:
        torch_version = "unavailable"
    return {"model": model_summary(), "runtime": {"python": platform.python_version(),
            "torch": torch_version, **device_info(), "portable": (ROOT / "runtime" / "python.exe").is_file(),
            "platform": "Windows x64", "offline": True},
            "dataset": dataset_summary(DATA), "job": JOBS.snapshot(), "metrics": current_metrics(),
            "models": [{**m, "active": m["name"] == models.get("active")} for m in models["models"]]}

class Handler(BaseHTTPRequestHandler):
    server_version = "WasteVision/2.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if self.path.startswith("/api/status") or self.path.startswith("/api/job"):
            return
        print("HTTP", self.address_string(), fmt % args, flush=True)

    def headers_common(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; font-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'")

    def send_json(self, obj, code=200, download=None):
        payload = json.dumps(obj, ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.headers_common()
        self.end_headers()
        self.wfile.write(payload)

    def check_local(self):
        # Reject DNS rebinding and cross-origin form/fetch requests to localhost.
        host = self.headers.get("Host", "")
        accepted = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in accepted:
            raise PermissionError("Use the local address printed by WasteVision.")
        origin = self.headers.get("Origin")
        if origin and origin not in {"http://" + h for h in accepted}:
            raise PermissionError("Cross-origin requests are not allowed.")

    def send_file(self, base, relative, attachment=False):
        path = (base / urllib.parse.unquote(relative)).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            raise FileNotFoundError("File not found.")
        # Report plots and sample images only; internal configs and checkpoints stay private.
        if base == REPORTS and path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".json", ".csv"}:
            raise FileNotFoundError("File not found.")
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-cache")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.headers_common()
        self.end_headers()
        with path.open("rb") as source:
            import shutil
            shutil.copyfileobj(source, self.wfile)

    def do_GET(self):
        try:
            self.check_local()
            path = urllib.parse.urlsplit(self.path).path
            if path == "/api/status":
                return self.send_json(status())
            if path == "/api/job":
                return self.send_json({"job": JOBS.snapshot()})
            if path == "/api/models":
                return self.send_json({"models": status()["models"]})
            if path == "/api/samples":
                samples = [{"name": p.stem.replace("_", " "), "url": "/samples/" + urllib.parse.quote(p.name)}
                           for p in sorted((ROOT / "samples").glob("*")) if p.suffix.lower() in {".jpg", ".png", ".jpeg"}]
                return self.send_json({"samples": samples})
            if path == "/api/report":
                report = current_metrics()
                if not report:
                    raise FileNotFoundError("No evaluation matches the current model and dataset. Run evaluation first.")
                return self.send_json(report, download="WasteVision-evaluation.json")
            if path == "/api/model/export":
                name = registry().get("active")
                if not name:
                    raise FileNotFoundError("No trained model is active.")
                return self.send_file(MODELS, name, attachment=True)
            if path.startswith("/samples/"):
                return self.send_file(ROOT / "samples", path[9:])
            if path.startswith("/reports/"):
                return self.send_file(REPORTS, path[9:])
            if path.startswith("/static/"):
                return self.send_file(ROOT / "app" / "static", path[8:])
            return self.send_file(ROOT / "app" / "static", "index.html" if path == "/" else path.lstrip("/"))
        except Exception as exc:
            self.error_response(exc)

    def read_body(self, maximum):
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid request size.") from exc
        if size < 1 or size > maximum:
            self.close_connection = True
            raise ValueError(f"Request must be between 1 and {maximum // (1024 * 1024)} MB.")
        data = self.rfile.read(size)
        if len(data) != size:
            raise ValueError("Incomplete upload.")
        return data

    def json_body(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Use application/json for this operation.")
        value = json.loads(self.read_body(64 * 1024))
        if not isinstance(value, dict):
            raise ValueError("A JSON object is required.")
        return value

    def multipart(self, maximum):
        content_type = self.headers.get("Content-Type", "")
        if self.headers.get_content_type() != "multipart/form-data":
            raise ValueError("A multipart file upload is required.")
        raw = self.read_body(maximum)
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + content_type.encode("ascii") + b"\r\nMIME-Version: 1.0\r\n\r\n" + raw)
        fields = {}
        if not message.is_multipart():
            raise ValueError("Invalid multipart upload.")
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name:
                fields[name] = part.get_payload(decode=True) or b""
        if not fields.get("file"):
            raise ValueError("Choose a file before continuing.")
        return fields

    def do_POST(self):
        try:
            self.check_local()
            path = urllib.parse.urlsplit(self.path).path
            if path == "/api/detect":
                fields = self.multipart(22 * 1024 * 1024)
                confidence = number(fields.get("confidence", b"0.25"), 0.01, 0.99, "Confidence")
                iou = number(fields.get("iou", b"0.7"), 0.05, 0.95, "IoU")
                with MUTATION_LOCK:
                    if JOBS.running():
                        raise RuntimeError("A local job is running. Wait for completion or stop it before detection.")
                    return self.send_json(DETECTOR.detect(fields["file"], confidence, iou))
            if path == "/api/jobs/stop":
                self.json_body()
                return self.send_json(JOBS.stop())
            with MUTATION_LOCK:
                if JOBS.running():
                    raise RuntimeError("A job is already running. Wait for completion or stop it.")
                if path == "/api/train":
                    args = self.json_body()
                    params = {"epochs": integer(args.get("epochs", 20), 1, 500, "Epochs"),
                              "imgsz": integer(args.get("imgsz", 416), 128, 1024, "Image size"),
                              "batch": integer(args.get("batch", 4), 1, 32, "Batch size"),
                              "lr0": number(args.get("lr0", 0.001), 0.000001, 0.1, "Learning rate")}
                    if params["imgsz"] % 32:
                        raise ValueError("Image size must be a multiple of 32.")
                    from dataset import dataset_summary
                    if not dataset_summary(DATA)["ready"]:
                        raise ValueError("A prepared dataset is required before training.")
                    return self.send_json({"job": JOBS.start("train", params)}, 202)
                if path == "/api/evaluate":
                    args = self.json_body()
                    split = args.get("split", "test")
                    if split not in ("test", "val"):
                        raise ValueError("Choose test or val.")
                    return self.send_json({"job": JOBS.start("evaluate", {"split": split})}, 202)
                if path == "/api/dataset/prepare":
                    args = self.json_body()
                    params = {"limit": integer(args.get("limit", 240), 30, 1500, "Image limit"),
                              "seed": integer(args.get("seed", 42), 0, 2**31 - 1, "Seed")}
                    return self.send_json({"job": JOBS.start("prepare", params)}, 202)
                if path == "/api/dataset/import":
                    fields = self.multipart(512 * 1024 * 1024)
                    path_to_zip = STATE / "tmp" / (uuid.uuid4().hex + ".zip")
                    path_to_zip.write_bytes(fields["file"])
                    try:
                        job = JOBS.start("import", {"archive": str(path_to_zip)})
                    except Exception:
                        path_to_zip.unlink(missing_ok=True)
                        raise
                    return self.send_json({"job": job}, 202)
                if path == "/api/model/select":
                    args = self.json_body()
                    models = registry()
                    name = args.get("name")
                    if name not in {m["name"] for m in models["models"]}:
                        raise ValueError("Choose an installed waste model.")
                    from locking import mutation_lock
                    with mutation_lock():
                        models["active"] = name
                        write_json(MODELS / "registry.json", models)
                    return self.send_json({"model": model_summary()})
                raise FileNotFoundError("API route not found.")
        except Exception as exc:
            self.error_response(exc)

    def error_response(self, exc):
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        code = 403 if isinstance(exc, PermissionError) else 404 if isinstance(exc, FileNotFoundError) else 409 if isinstance(exc, RuntimeError) else 400 if isinstance(exc, (ValueError, KeyError)) else 500
        if code == 500:
            import traceback
            traceback.print_exc()
        try:
            self.send_json({"error": str(exc) if code != 500 else "The operation failed. See the local console log."}, code)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

def number(value, low, high, label):
    import math
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{label} must be between {low} and {high}.")
    return result

def integer(value, low, high, label):
    result = number(value, low, high, label)
    if result != int(result):
        raise ValueError(f"{label} must be a whole number.")
    return int(result)

def create_server(port=8765):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)

def serve(port=8765, browser=True):
    import webbrowser
    server = None
    for candidate in range(port, port + 20):
        try:
            server = create_server(candidate)
            break
        except OSError:
            continue
    if server is None:
        raise OSError("No free local port. Close another WasteVision instance and try again.")
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"\nWasteVision — Local Waste Detection & Sorting\n{address}\n", flush=True)
    print("Keep this window open. Press Ctrl+C here to stop the application.\n", flush=True)
    if browser:
        threading.Timer(0.8, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\nStopping local application...", flush=True)
    finally:
        JOBS.shutdown()
        server.server_close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="WasteVision loopback application")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    options = parser.parse_args()
    serve(options.port, not options.no_browser)
