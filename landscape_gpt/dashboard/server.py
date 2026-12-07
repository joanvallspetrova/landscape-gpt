"""Serve Landscape GPT on this computer and connect the UI to the Python tools."""

import argparse
import base64
import binascii
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import platform
import re
import threading
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps
import torch

from training.data import IMAGE_SUFFIXES
from training.model import COMPLETION_DIRECTIONS, IMAGE_SIZES, ImageTokenizer, PRESETS, checkpoint_direction, preset_for
from training.runtime import device_for, load_checkpoint
from training.train import stage_defaults

from ..inference import complete, encode_result, render_report
from .jobs import JobBusy, JobRunner, read_metrics


PROJECT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}
STAGES = ("tokenizer", "gpt")
MAX_UPLOAD = 8 * 1024 * 1024


@lru_cache(maxsize=32)
def released_model_direction(path, modified_ns, size):
    # A downloaded model may be the only file in its run folder. Cache its
    # direction across dashboard polls and refresh it when the file changes.
    return checkpoint_direction(load_checkpoint(path)["identity"])


def folder_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", value):
        raise ValueError("Use lowercase letters, numbers, and hyphens for the folder name.")
    if re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", value):
        raise ValueError("Choose a folder name that Windows does not reserve.")
    return value


def number(data, key, low, high, default=None):
    value = data.get(key)
    if value is None:
        value = default
    if value is not None and (type(value) is not int or not low <= value <= high):
        raise ValueError(f"{key} must be a whole number between {low:,} and {high:,}.")
    return value


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as processor:
                name, _ = winreg.QueryValueEx(processor, "ProcessorNameString")
                if isinstance(name, str) and name.strip():
                    return name.strip()
        except OSError:
            pass
    return platform.processor().strip() or None


class Dashboard:
    def __init__(self, workspace=PROJECT):
        self.root = workspace.resolve()
        self.jobs = JobRunner(self.root)
        # Serialize starts and inference so we don't compete for GPU memory.
        self.activity = threading.Lock()
        self.inference_active = False
        self._checkpoint_cache = {}
        self.cpu = cpu_name()
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        if self.gpu is None:
            torch.set_num_threads(min(8, torch.get_num_threads()))

    def load_cached_checkpoint(self, path):
        resolved = self.managed(path).resolve()
        stat = resolved.stat()
        key = (resolved, stat.st_mtime_ns, stat.st_size)
        checkpoint = self._checkpoint_cache.get(key)
        if checkpoint is None:
            checkpoint = load_checkpoint(resolved)
            if len(self._checkpoint_cache) >= 4:
                self._checkpoint_cache.clear()
            self._checkpoint_cache[key] = checkpoint
        return checkpoint

    def managed(self, path):
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Choose a folder within the project's data or runs directory.")
        return path

    def datasets(self):
        for manifest in sorted((self.root / "data").glob("*/manifest.json")):
            try:
                details = json.loads(self.managed(manifest).read_text(encoding="utf-8"))
                size = details["size"]
                if size in IMAGE_SIZES and all((manifest.parent / f"{split}.npy").is_file() for split in ("train", "validation")):
                    yield {
                        "id": manifest.parent.name, "size": size, "source": details.get("sourceFolder"),
                        "train": len(details["train"]), "validation": len(details["validation"]),
                    }
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def checkpoints(self):
        directions = {}
        for path in sorted((self.root / "runs").glob("*/gpt/*.pt")):
            if path.is_file() and path.resolve().is_relative_to(self.root):
                run = path.parent.parent.name
                settings = path.parent / "settings.json"
                if settings.is_file():
                    if run not in directions:
                        directions[run] = self.run_direction(settings)
                    direction = directions[run]
                else:
                    try:
                        details = path.stat()
                        direction = released_model_direction(path, details.st_mtime_ns, details.st_size)
                    except (OSError, ValueError, EOFError, KeyError, RuntimeError, pickle.UnpicklingError):
                        continue
                label = f"{run} / {path.stem}"
                yield {"id": path.relative_to(self.root).as_posix(), "label": label, "direction": direction}

    def run_direction(self, path):
        try:
            return checkpoint_direction(self.read_training_settings(path))
        except (OSError, ValueError):
            return "bottom"

    def source_folders(self):
        data = self.managed(self.root / "data")
        folders = {}
        # A parent folder can be selected when it contains photos in subfolders.
        for directory, children, files in os.walk(data, topdown=True):
            path = Path(directory)
            children[:] = [
                child for child in children if not child.startswith(".")
                and not (path / child).is_symlink() and not (path / child).is_junction()
            ]
            folders[path] = any(Path(name).suffix.lower() in IMAGE_SUFFIXES for name in files)
        for path in reversed(folders):
            if path != data and folders[path]:
                folders[path.parent] = True
        return [
            {"id": path.relative_to(data).as_posix(), "hasImages": folders[path]}
            for path in sorted(folders) if path != data
        ]

    def runs(self):
        for path in sorted((self.root / "runs").glob("*")):
            if path.name.startswith(".") or not path.is_dir() or not path.resolve().is_relative_to(self.root / "runs"):
                continue
            tokenizer = (path / "tokenizer" / "best.pt").is_file()
            gpt_checkpoints = any((path / "gpt").glob("*.pt"))
            yield {"id": path.name, "trainable": tokenizer or not gpt_checkpoints}

    def existing_run(self, name):
        if not any(item["id"] == name and item["trainable"] for item in self.runs()):
            raise ValueError("Choose an existing training run or Create new run.")
        return self.managed(self.root / "runs" / name)

    def new_run(self, dataset):
        base = re.sub(r"[^a-z0-9]+", "-", dataset.lower()).strip("-")[:44] or "run"
        try:
            folder_name(base)
        except ValueError:
            base = f"run-{base}"
        path = self.root / "runs" / base
        suffix = 2
        while path.exists() or path.is_symlink():
            path = path.with_name(f"{base}-{suffix}")
            suffix += 1
        return self.managed(path)

    def state(self):
        job = self.jobs.snapshot()
        return {
            "cpu": self.cpu, "gpu": self.gpu,
            "sample": (self.root / "runs/example/sample.png").is_file(),
            "datasets": list(self.datasets()), "checkpoints": list(self.checkpoints()),
            "sourceFolders": self.source_folders(), "runs": list(self.runs()),
            "job": job, "inferenceActive": self.inference_active,
            "latestTraining": self.latest_training() if job.get("stage") not in STAGES or job["status"] == "failed" else None,
            "resolutions": IMAGE_SIZES,
            "presets": {
                name: {"tokenizer": config.tokenizer_steps, "gpt": config.gpt_steps}
                for name, config in PRESETS.items()
            },
        }

    def latest_training(self):
        latest = None
        newest = 0
        for path in (self.root / "runs").glob("*/*/settings.json"):
            if path.parent.name not in STAGES or not path.resolve().is_relative_to(self.root / "runs"):
                continue
            try:
                updated = path.stat().st_mtime_ns
                if updated > newest:
                    latest = self.read_training_settings(path)
                    newest = updated
            except (OSError, ValueError):
                continue
        return latest

    def read_training_settings(self, path):
        settings = json.loads(self.managed(path).read_text(encoding="utf-8"))
        settings.update(run=path.parent.parent.name, stage=path.parent.name)
        settings.setdefault("direction", "bottom")
        return settings

    def history(self, query):
        run = self.existing_run(query.get("run", [""])[0])
        stage = query.get("stage", [""])[0]
        if stage not in STAGES:
            raise ValueError("Choose the image tokenizer or GPT stage.")
        path = self.managed(run / stage)
        settings = path / "settings.json"
        return {
            "resumable": (path / "last.pt").is_file(),
            "tokenizerReady": (run / "tokenizer" / "best.pt").is_file(),
            "metrics": read_metrics(path / "metrics.jsonl")[-250:],
            "settings": self.read_training_settings(settings) if settings.is_file() else None,
            "direction": self.run_direction(run / "tokenizer" / "settings.json")
            if (run / "tokenizer" / "best.pt").is_file() else "right",
        }

    def prepare(self, data):
        name = folder_name(data.get("name"))
        size = data.get("size")
        if type(size) is not int or size not in IMAGE_SIZES:
            raise ValueError("Choose one of the available image resolutions.")
        output = self.managed(self.root / "data" / name)
        if output.exists():
            raise ValueError(f"The dataset folder {name} already exists. Choose a new name.")
        folder = data.get("source")
        if not any(item["id"] == folder and item["hasImages"] for item in self.source_folders()):
            raise ValueError("Select a folder under data/ that contains supported images.")
        path = self.managed(self.root / "data" / folder)
        command = [
            "training.data", "prepare", "--source", str(path),
            "--output", str(output), "--size", str(size),
        ]
        return self.jobs.start(
            command, stage="prepare", label=f"Preparing {name}", run=name,
            settings={"source": folder, "size": size, "dataset": name},
        )

    def train(self, data):
        name = data.get("run")
        preset, stage, dataset = (data.get(key) for key in ("preset", "stage", "dataset"))
        if preset not in PRESETS or stage not in STAGES:
            raise ValueError("Choose a preset and a training stage.")
        prepared = next((item for item in self.datasets() if item["id"] == dataset), None)
        if prepared is None:
            raise ValueError("Choose a prepared dataset.")
        defaults = stage_defaults(preset, preset_for(preset, prepared["size"]), stage)
        data_path = self.managed(self.root / "data" / dataset)
        if name in (None, ""):
            if stage != "tokenizer" or data.get("resume") is True:
                raise ValueError("Start a new run with the image tokenizer, or choose an existing run.")
            run = self.new_run(dataset)
        else:
            run = self.existing_run(name)
        name = run.name
        output = self.managed(run / stage)
        if stage == "gpt" and not self.managed(run / "tokenizer" / "best.pt").is_file():
            raise ValueError("Train the image tokenizer in this run before starting GPT.")
        resume = data.get("resume") is True
        existing = (output / "last.pt").is_file()
        if existing != resume:
            raise ValueError("This stage already has a checkpoint. Use Resume." if existing else "This stage has no saved checkpoint to resume.")
        target = number(data, "steps", 1, 1_000_000, default=defaults["steps"])
        metrics = read_metrics(output / "metrics.jsonl") if resume else []
        if metrics and metrics[-1]["step"] >= target:
            raise ValueError(f"Choose a total step target above {metrics[-1]['step']:,}.")
        device = data.get("device", "auto")
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("Select Auto, GPU, or CPU.")
        if device == "cuda" and self.gpu is None:
            raise ValueError("This PyTorch installation cannot see a CUDA GPU.")
        if device == "auto":
            device = "cuda" if self.gpu else "cpu"
        if resume:
            direction = self.run_direction(output / "settings.json")
            if data.get("direction") not in (None, direction):
                raise ValueError("This run already uses a different completion direction.")
        elif stage == "gpt":
            direction = self.run_direction(run / "tokenizer" / "settings.json")
            if data.get("direction") not in (None, direction):
                raise ValueError("This run already uses a different completion direction.")
        else:
            direction = data.get("direction", "right")
            if direction not in COMPLETION_DIRECTIONS:
                raise ValueError("Choose Right or Bottom for the completion direction.")
        settings = {
            "run": name, "stage": stage, "preset": preset, "dataset": dataset,
            "source": prepared["source"], "size": prepared["size"], "device": device, "steps": target,
            "direction": direction,
        }
        command = [
            "training.train", stage, "--preset", preset, "--data", str(data_path),
            "--run", str(run), "--device", device, "--steps", str(target),
        ]
        if not resume and stage == "tokenizer":
            command.extend(("--direction", direction))
        for key, option, ceiling in (
            ("batchSize", "--batch-size", 128), ("accumulation", "--accumulation", 128),
            ("evalEvery", "--eval-every", 100_000),
        ):
            value = number(data, key, 1, ceiling, default=defaults[key])
            settings[key] = value
            command.extend((option, str(value)))
        if resume:
            command.append("--resume")
        stage_label = "GPT" if stage == "gpt" else "Image tokenizer"
        return self.jobs.start(command, stage=stage, label=stage_label, run=name, target=target, metrics=metrics, settings=settings)

    def generate(self, data):
        if self.jobs.busy():
            raise JobBusy("Finish or stop the active job before generating images.")
        selected = data.get("checkpoints")
        available = {item["id"] for item in self.checkpoints()}
        if not isinstance(selected, list) or not 1 <= len(selected) <= 2 or any(
            not isinstance(item, str) or item not in available for item in selected
        ):
            raise ValueError("Select one or two available GPT checkpoints.")
        source = data.get("image")
        if source is None and data.get("sample") is True:
            source = (self.root / "runs/example/sample.png").read_bytes()
        elif isinstance(source, str):
            try:
                source = base64.b64decode(source, validate=True)
            except (ValueError, binascii.Error) as error:
                raise ValueError("Choose a valid image file.") from error
        if not isinstance(source, bytes) or len(source) > MAX_UPLOAD:
            raise ValueError("Choose a photo up to 8 MB.")
        temperature = data.get("temperature", 0.85)
        seed = number(data, "seed", 0, 2**32 - 1, default=42)
        top_k = number(data, "topK", 1, ImageTokenizer.vocab_size, default=64)
        if type(temperature) not in (float, int) or not 0.05 <= temperature <= 3:
            raise ValueError("Temperature must be between 0.05 and 3.")
        with Image.open(BytesIO(source)) as original:
            if original.width * original.height > 32_000_000:
                raise ValueError("Choose an image with fewer than 32 million pixels.")
            image = ImageOps.exif_transpose(original).convert("RGB")
        results = []
        for name in selected:
            checkpoint_path = self.root / name
            checkpoint = self.load_cached_checkpoint(checkpoint_path)
            result = complete(
                image, checkpoint_path, 3, temperature, top_k, seed, device_for("auto"),
                checkpoint=checkpoint,
            )
            result["label"] = f"{Path(name).parent.parent.name} · {result['label']}"
            results.append(encode_result(result))
        return {
            "results": results, "seed": seed, "temperature": temperature, "topK": top_k,
            "reportHtml": render_report(results, seed, temperature, top_k),
        }


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port, dashboard):
        super().__init__(("127.0.0.1", port), Handler)
        self.dashboard = dashboard


class Handler(BaseHTTPRequestHandler):
    def send_content(self, status, content, media):
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def json(self, data, status=HTTPStatus.OK):
        self.send_content(status, json.dumps(data).encode(), "application/json")

    def local_request(self, write=False):
        port = self.server.server_port
        host = self.headers.get("Host")
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"} or (
            write and self.headers.get("Origin") != f"http://{host}"
        ):
            self.json({"error": "Open the dashboard from the local address printed in PowerShell."}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        endpoint = urlsplit(self.path)
        dashboard = self.server.dashboard
        try:
            if endpoint.path in ASSETS:
                name, media = ASSETS[endpoint.path]
                self.send_content(HTTPStatus.OK, (STATIC / name).read_bytes(), media)
            elif endpoint.path == "/api/state":
                self.json(dashboard.state())
            elif endpoint.path == "/api/history":
                self.json(dashboard.history(parse_qs(endpoint.query)))
            elif endpoint.path == "/sample.png":
                path = dashboard.root / "runs/example/sample.png"
                if path.is_file():
                    self.send_content(HTTPStatus.OK, path.read_bytes(), "image/png")
                else:
                    self.json({"error": "The example image is missing."}, HTTPStatus.NOT_FOUND)
            else:
                self.json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
        except (OSError, ValueError) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self):
        if not self.local_request(write=True):
            return
        dashboard = self.server.dashboard
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_UPLOAD * 4 // 3 + 4096 or self.headers.get_content_type() != "application/json":
                raise ValueError("Send a JSON request, with photos no larger than 8 MB.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            endpoint = urlsplit(self.path).path
            if endpoint == "/api/stop":
                self.json(dashboard.jobs.stop())
                return
            actions = {"/api/prepare": dashboard.prepare, "/api/train": dashboard.train, "/api/generate": dashboard.generate}
            if endpoint not in actions:
                self.json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
                return
            if not dashboard.activity.acquire(blocking=False):
                raise JobBusy("Generation is already running. Wait for it to finish.")
            try:
                dashboard.inference_active = endpoint == "/api/generate"
                self.json(actions[endpoint](data))
            finally:
                dashboard.inference_active = False
                dashboard.activity.release()
        except JobBusy as error:
            self.json({"error": str(error)}, HTTPStatus.CONFLICT)
        except (OSError, ValueError, TypeError, Image.DecompressionBombError) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except (EOFError, KeyError, RuntimeError, pickle.UnpicklingError) as error:
            self.json({"error": f"The model could not complete this request. {error}"}, HTTPStatus.UNPROCESSABLE_ENTITY)

    def log_message(self, format, *args):
        # Regular state polling would otherwise drown out useful console output.
        if "/api/state" not in str(args) and "/api/history" not in str(args):
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535.")
    dashboard = Dashboard()
    with LocalServer(args.port, dashboard) as server:
        print(f"Landscape GPT dashboard: http://127.0.0.1:{server.server_port}")
        print("Press Ctrl+C here to close it. An active training run will save before stopping.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            dashboard.jobs.close()
