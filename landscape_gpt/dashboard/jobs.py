"""Run CLI jobs separately and keep the browser informed about their progress."""

from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading


class JobBusy(ValueError):
    pass


def read_metrics(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as file:
        # A concurrent trainer might be in the middle of appending the last line.
        return [json.loads(line) for line in file if line.endswith("\n") and line.strip()]


class JobRunner:
    def __init__(self, root):
        self.root = root
        self.lock = threading.RLock()
        self.status = "idle"
        self.worker = None
        self.stop_file = None
        self.logs = deque(maxlen=65)
        self.metrics = []
        self.details = {}

    def busy(self):
        with self.lock:
            return self.status in {"running", "stopping"}

    def start(self, command, *, stage, label, run=None, target=None, metrics=(), settings=None):
        with self.lock:
            if self.busy():
                raise JobBusy("Another job is already running.")
            temporary = tempfile.TemporaryDirectory(prefix="landscape-gpt-job-")
            stop_file = None if stage == "prepare" else Path(temporary.name) / "stop"
            if stop_file is not None:
                command = [*command, "--stop-file", str(stop_file), "--progress-every", "10"]
            try:
                process = subprocess.Popen(
                    [sys.executable, "-u", "-m", *command],
                    cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                    creationflags=(
                        getattr(subprocess, "CREATE_NO_WINDOW", 0)
                        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    ),
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
            except OSError:
                temporary.cleanup()
                raise
            self.status = "running"
            self.stop_file = stop_file
            self.logs.clear()
            self.metrics = list(metrics)
            self.details = {
                "stage": stage, "label": label, "run": run, "target": target,
                "settings": settings,
                "step": self.metrics[-1]["step"] if self.metrics else 0,
            }
            self.worker = threading.Thread(target=self._read_output, args=(process, temporary), daemon=True)
            self.worker.start()
            return self.snapshot()

    def _read_output(self, process, temporary):
        stopped = False
        with process.stdout:
            for line in process.stdout:
                line = line.rstrip()
                with self.lock:
                    if line.startswith("{"):
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            event = {}
                        if "progress_step" in event:
                            self.details.update(step=event["progress_step"], target=event["target"])
                            continue
                        if "val_loss" in event:
                            self.metrics.append(event)
                            self.details["step"] = event["step"]
                            self.logs.append(f"Step {event['step']:,} · train {event['train_loss']:.4f} · validation {event['val_loss']:.4f}")
                            continue
                    if line:
                        self.logs.append(line)
                    if line == "Stop requested. Checkpoint saved.":
                        stopped = True
        code = process.wait()
        with self.lock:
            self.status = "failed" if code else "stopped" if stopped else "finished"
            self.stop_file = None
        temporary.cleanup()

    def stop(self):
        with self.lock:
            if not self.busy() or self.stop_file is None:
                raise ValueError("There is no training run to stop.")
            self.stop_file.touch(exist_ok=True)
            self.status = "stopping"
            return self.snapshot()

    def snapshot(self):
        with self.lock:
            return {
                **self.details, "status": self.status, "logs": list(self.logs),
                "metrics": self.metrics[-250:], "canStop": self.status == "running" and self.stop_file is not None,
            }

    def close(self):
        with self.lock:
            if self.busy() and self.stop_file is not None:
                self.stop()
        if self.worker is not None:
            self.worker.join()
