"""One managed background process; browser closure does not interrupt training."""
import json
import os
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from config import ROOT, STATE, write_json

class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.current = None
        self.process = None

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.current)) if self.current else None

    def running(self):
        with self.lock:
            return bool(self.current and self.current["status"] in ("running", "stopping"))

    def start(self, kind, arguments):
        with self.lock:
            if self.current and self.current["status"] in ("running", "stopping"):
                raise RuntimeError("A job is already running. Wait for it to finish or stop it.")
            identity = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            folder = STATE / "jobs" / identity
            folder.mkdir(parents=True)
            spec = {"kind": kind, "arguments": arguments, "id": identity, "folder": str(folder)}
            write_json(folder / "spec.json", spec)
            self.current = {"id": identity, "kind": kind, "status": "running", "progress": 0,
                            "message": "Starting local process...", "logs": [], "result": None,
                            "started_at": datetime.now(timezone.utc).isoformat()}
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            try:
                self.process = subprocess.Popen([sys.executable, "-u", str(ROOT / "app" / "worker.py"),
                                             str(folder / "spec.json")], cwd=ROOT, env=os.environ.copy(),
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            encoding="utf-8", errors="replace", creationflags=flags)
            except Exception as exc:
                self.current["status"] = "failed"
                self.current["message"] = "Could not start the local process: " + str(exc)
                raise
            threading.Thread(target=self._watch, args=(self.process, folder), daemon=True).start()
            return dict(self.current)

    def _watch(self, process, folder):
        with (folder / "console.log").open("w", encoding="utf-8") as log:
            for line in process.stdout:
                line = line.rstrip()
                log.write(line + "\n")
                log.flush()
                with self.lock:
                    if line.startswith("@@WV@@"):
                        try:
                            event = json.loads(line[6:])
                            self.current.update({k: v for k, v in event.items() if k in
                                                 ("progress", "message", "epoch", "epochs", "metrics")})
                        except ValueError:
                            pass
                    elif line:
                        self.current["logs"].append(line[-1200:])
                        self.current["logs"] = self.current["logs"][-100:]
        code = process.wait()
        from config import read_json
        outcome = read_json(folder / "result.json", {})
        with self.lock:
            stopped = self.current["status"] == "stopping"
            self.current["status"] = ("cancelled" if stopped or outcome.get("cancelled") else
                                      "completed" if code == 0 else "failed")
            self.current["message"] = outcome.get("message", "Job stopped." if stopped else
                                                "Finished." if code == 0 else "Job failed. See the log for details.")
            self.current["result"] = outcome
            if code == 0 and not stopped:
                self.current["progress"] = 100
            write_json(folder / "job.json", self.current)

    def stop(self):
        with self.lock:
            if not self.current or self.current["status"] not in ("running", "stopping"):
                return {"message": "No job is running."}
            self.current["status"] = "stopping"
            self.current["message"] = "Stopping after the current training epoch or dataset step..."
            (STATE / "jobs" / self.current["id"] / "stop").touch()
            return dict(self.current)

    def shutdown(self):
        self.stop()
        if self.process and self.process.poll() is None:
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.terminate()
