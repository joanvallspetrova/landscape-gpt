"""Train the image tokenizer, then train GPT on its frozen image tokens."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import (
    COMPLETION_DIRECTIONS, PRESETS, ImageTokenizer, LandscapeGPT,
    checkpoint_direction, checkpoint_size, completion_order, preset_for,
)
from .runtime import autocast_for, device_for, file_hash, load_checkpoint, save_atomic, to_images
from .transfer import expand_full_model


@torch.inference_mode()
def tokenize_data(arrays, run, preset, run_identity, device, snapshot):
    tokenizer_id = file_hash(run / "tokenizer" / "best.pt")
    identity = snapshot["identity"]
    direction = run_identity["direction"]
    data_id = run_identity["data"]
    if (identity["stage"] != "tokenizer"
            or PRESETS[identity["preset"]].image_width != preset.image_width or identity["data"] != data_id
            or checkpoint_size(identity) != preset.size or checkpoint_direction(identity) != direction):
        raise ValueError("The tokenizer was trained for a different model preset, image size, data split, or direction.")
    cache = run / "tokens.pt"
    if cache.exists():
        stored = load_checkpoint(cache)
        if (stored["tokenizer"] == tokenizer_id and stored["data"] == data_id
                and stored.get("direction", "bottom") == direction):
            return (stored["train"], stored["validation"]), tokenizer_id
    tokenizer = ImageTokenizer(preset.image_width).to(device)
    tokenizer.load_state_dict(snapshot["model"])
    tokenizer.eval()
    stored = {"tokenizer": tokenizer_id, "data": data_id, "direction": direction}
    for split, array in zip(("train", "validation"), arrays):
        batches = []
        for start in range(0, len(array), preset.tokenizer_batch):
            batch = to_images(array[start:start + preset.tokenizer_batch], device)
            tokens = tokenizer.encode_image(batch, direction).flatten(1).cpu().short()
            batches.append(tokens)
            if split == "train":
                flipped = tokenizer.encode_image(batch.flip(-1), direction).flatten(1).cpu().short()
                batches.append(flipped)
        stored[split] = torch.cat(batches)
        print(f"Encoded {split}: {tuple(stored[split].shape)}")
    save_atomic(stored, cache)
    return (stored["train"], stored["validation"]), tokenizer_id


def take_batch(data, indices, stage, device):
    if stage == "gpt":
        return data[indices].to(device=device, dtype=torch.long)
    return to_images(data[indices.numpy()], device)


def tokenizer_loss(model, images, direction):
    # The encoder sees each half on its own during both training and sampling.
    halves = torch.cat(completion_order(images, direction).chunk(2, dim=2), dim=0)
    decoded, ids = model(halves)
    decoded = decoded.float()
    l1 = F.l1_loss(decoded, halves)
    # Matching local gradients helps preserve ridgelines and shorelines.
    edge = F.l1_loss(decoded.diff(dim=-1), halves.diff(dim=-1))
    edge = edge + F.l1_loss(decoded.diff(dim=-2), halves.diff(dim=-2))
    return l1 + 0.15 * edge, F.mse_loss(decoded, halves), ids


@torch.inference_mode()
def evaluate(model, validation, stage, batch_size, device, cap, direction):
    model.eval()
    weighted_loss = secondary = 0.0
    count = min(len(validation), cap)
    codes_seen = torch.zeros(ImageTokenizer.vocab_size, dtype=torch.bool)
    for start in range(0, count, batch_size):
        indices = torch.arange(start, min(start + batch_size, count))
        batch = take_batch(validation, indices, stage, device)
        with autocast_for(device):
            if stage == "tokenizer":
                loss, mse, ids = tokenizer_loss(model, batch, direction)
                codes_seen[ids.flatten().unique().cpu()] = True
                secondary += mse.item() * len(indices)
            else:
                loss, accuracy = model.completion_loss(batch)
                secondary += accuracy.item() * len(indices)
        weighted_loss += loss.item() * len(indices)
    metrics = {"val_loss": weighted_loss / count, "validation_images": count}
    if stage == "tokenizer":
        metrics.update(psnr_db=-10 * math.log10(max(secondary / count, 1e-12)), codes_used=int(codes_seen.sum().item()))
    else:
        metrics["token_accuracy"] = secondary / count
    return metrics


def learning_rate_at(step, maximum, horizon, warmup_steps):
    if step <= warmup_steps:
        return maximum * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / (horizon - warmup_steps))
    return maximum * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def stage_defaults(preset_name, preset, stage):
    tokenizer = stage == "tokenizer"
    return {
        "steps": preset.tokenizer_steps if tokenizer else preset.gpt_steps,
        "batchSize": preset.tokenizer_batch if tokenizer else preset.gpt_batch,
        "accumulation": preset.tokenizer_accumulation if tokenizer else preset.gpt_accumulation,
        "evalEvery": 50 if preset_name == "mini" else 250,
    }


def train(args):
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    data_id = file_hash(args.data / "manifest.json")
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    preset = preset_for(args.preset, manifest["size"])
    defaults = stage_defaults(args.preset, preset, args.stage)
    batch_size = args.batch_size or defaults["batchSize"]
    accumulation = args.accumulation or defaults["accumulation"]
    interval = args.eval_every or defaults["evalEvery"]
    arrays = tuple(np.load(args.data / f"{split}.npy", mmap_mode="r", allow_pickle=False) for split in ("train", "validation"))
    if any(array.ndim != 4 or array.shape[1:] != (preset.size, preset.size, 3) or not len(array) for array in arrays):
        raise ValueError("Prepared image arrays do not match the dataset size or contain no images.")
    output = args.run / args.stage
    last_path = output / "last.pt"
    best_path = output / "best.pt"
    if last_path.exists() != args.resume:
        raise ValueError(f"{'Missing checkpoint for resume' if args.resume else 'Run already exists. Pass --resume'}: {last_path}")
    saved = load_checkpoint(last_path) if args.resume else None
    tokenizer_snapshot = load_checkpoint(args.run / "tokenizer" / "best.pt") if args.stage == "gpt" else None
    previous = saved if saved is not None else tokenizer_snapshot
    direction = checkpoint_direction(previous["identity"]) if previous is not None else args.direction or "right"
    if args.direction and args.direction != direction:
        raise ValueError("This run already uses a different completion direction. Start a new run to change it.")
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "preset": args.preset, "size": preset.size, "stage": args.stage, "data": data_id,
        "validation_images": min(len(arrays[1]), args.validation_limit),
        "direction": direction,
    }
    if args.stage == "tokenizer":
        model = ImageTokenizer(preset.image_width).to(device)
        maximum_lr = 4e-4
    else:
        arrays, tokenizer_id = tokenize_data(arrays, args.run, preset, identity, device, tokenizer_snapshot)
        identity["tokenizer"] = tokenizer_id
        model = LandscapeGPT(preset).to(device)
        maximum_lr = 3e-4
        if args.warm_start:
            source = load_checkpoint(args.warm_start)
            original = source["identity"]
            if (original["stage"] != "gpt" or original["preset"] != "full"
                    or original["data"] != data_id or original["tokenizer"] != tokenizer_id
                    or checkpoint_size(original) != preset.size or checkpoint_direction(original) != direction):
                raise ValueError("Warm start requires a Full GPT trained with this dataset, tokenizer and direction.")
            expand_full_model(model, source["model"])
            print(f"Initialized from the Full GPT at step {source['step']:,}.")
            maximum_lr = 1e-4

    start = 0
    target = args.steps or defaults["steps"]
    # Keep the preset's schedule for short trials unless a run explicitly
    # chooses its own horizon. Resume restores the schedule from the snapshot.
    horizon = args.schedule_steps or max(defaults["steps"], target)
    best_loss = math.inf
    # Apply AdamW decay to weight matrices, and leave scalar gains and biases alone.
    decay = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in model.parameters() if parameter.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
        lr=maximum_lr, betas=(0.9, 0.95),
        fused=True if args.preset == "large" and device.type == "cuda" else None,
    )
    sample_rng = torch.Generator().manual_seed(args.seed + 1)
    if saved is not None:
        saved_identity = saved["identity"]
        def comparable_identity(value):
            normalized = {
                "size": checkpoint_size(value),
                "direction": checkpoint_direction(value),
                **value,
            }
            normalized.pop("validation_images", None)
            return normalized

        if comparable_identity(saved_identity) != comparable_identity(identity):
            raise ValueError("Checkpoint uses different data, model preset, size, or tokenizer. Start a new run instead.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        sample_rng.set_state(saved["sample_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        start, best_loss, horizon = saved["step"], saved["best_loss"], saved["horizon"]
        maximum_lr = saved.get("maximum_lr", maximum_lr)
        # If interrupted between writes, restore the latest best at resume.
        if saved["metrics"]["val_loss"] == best_loss:
            best_step = load_checkpoint(best_path)["step"] if best_path.exists() else None
            if best_step is None or best_step < start:
                save_atomic(saved, best_path)
    if target <= start:
        raise ValueError(f"This run has already finished {start} steps. Set --steps above {start} to extend it.")

    # Record actual settings after validation and resume checks, before the first update.
    settings = {
        "run": args.run.name, "stage": args.stage, "preset": args.preset,
        "dataset": args.data.name, "size": preset.size, "source": manifest.get("sourceFolder"),
        "steps": target, "device": device.type, "batchSize": batch_size,
        "accumulation": accumulation, "evalEvery": interval,
        "direction": direction, "scheduleSteps": horizon, "maxLearningRate": maximum_lr,
    }
    settings_file = output / "settings.json"
    settings_temp = settings_file.with_suffix(".tmp")
    settings_temp.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    settings_temp.replace(settings_file)

    training, validation = arrays
    warmup = min(200, horizon // 10)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"{args.stage} / {args.preset} | {preset.size}×{preset.size} | {direction} half | {device} | {parameters:,} parameters | steps {start + 1:,} to {target:,}")
    clock = time.perf_counter()
    if args.progress_every:
        print(json.dumps({"progress_step": start, "target": target}))
    model.train()
    for step in range(start + 1, target + 1):
        lr = learning_rate_at(step, maximum_lr, horizon, warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        train_loss = torch.zeros((), device=device)
        for _ in range(accumulation):
            indices = torch.randint(len(training), (batch_size,), generator=sample_rng)
            batch = take_batch(training, indices, args.stage, device)
            with autocast_for(device):
                if args.stage == "tokenizer":
                    if torch.rand((), generator=sample_rng).item() < 0.5:
                        batch = batch.flip(-1)
                    loss = tokenizer_loss(model, batch, direction)[0]
                else:
                    loss = model.completion_loss(batch)[0]
            (loss / accumulation).backward()
            train_loss += loss.detach() / accumulation
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()

        # The dashboard requests a stop through a file. Finish the current
        # optimizer update before saving, so the checkpoint is safe to resume.
        stopping = args.stop_file is not None and args.stop_file.exists()
        if args.progress_every and (step % args.progress_every == 0 or step == target):
            print(json.dumps({"progress_step": step, "target": target}))
        if step == 1 or step % interval == 0 or step == target or stopping:
            metrics = evaluate(model, validation, args.stage, batch_size, device, args.validation_limit, direction)
            metrics.update(step=step, train_loss=train_loss.item(), learning_rate=lr, elapsed_seconds=round(time.perf_counter() - clock, 1))
            if device.type == "cuda":
                metrics["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
            improved = metrics["val_loss"] < best_loss
            best_loss = min(best_loss, metrics["val_loss"])
            snapshot = {
                "identity": identity, "step": step, "best_loss": best_loss, "metrics": metrics,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "horizon": horizon,
                "maximum_lr": maximum_lr,
                "sample_rng": sample_rng.get_state(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            if tokenizer_snapshot is not None:
                # Embed the frozen tokenizer so generation needs only one file.
                snapshot["image_tokenizer"] = tokenizer_snapshot["model"]
            save_atomic(snapshot, last_path)
            if improved:
                save_atomic(snapshot, best_path)
            record = json.dumps(metrics, allow_nan=False)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(record + "\n")
            print(record)
            model.train()
        if stopping and step < target:
            print("Stop requested. Checkpoint saved.")
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tokenizer", "gpt"))
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument("--direction", choices=COMPLETION_DIRECTIONS, help="Generated half for a new run (default: right)")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, help="Total optimizer steps, including previous steps when resuming")
    parser.add_argument("--schedule-steps", type=int, help="Learning-rate schedule length for a new run")
    parser.add_argument("--warm-start", type=Path, help="Initialize a new Large GPT from a Full GPT checkpoint")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--validation-limit", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--progress-every", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    for key in ("steps", "schedule_steps", "batch_size", "accumulation", "eval_every", "validation_limit", "progress_every"):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.resume and args.schedule_steps is not None:
        parser.error("--schedule-steps applies to a new run. Resume uses the saved schedule.")
    if args.warm_start and (args.resume or args.stage != "gpt" or args.preset != "large"):
        parser.error("--warm-start applies to a new Large GPT run.")
    train(args)


if __name__ == "__main__":
    main()
