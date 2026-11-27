"""Prepare reproducible image splits, or make offline test images."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageOps

from .model import IMAGE_SIZES, PRESETS


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def square_rgb(image, size):
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS)


def prepare(source, output, size, seed, limit):
    if output.exists():
        raise ValueError(f"{output} already exists. Use a new directory for a new split.")
    if not source.is_dir():
        raise ValueError(f"Image directory not found: {source}")
    paths = sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file())
    order = np.random.default_rng(seed).permutation(len(paths))
    identities, photos, records = set(), [], []
    for index in order:
        path = paths[index]
        try:
            with Image.open(path) as original:
                photo = np.array(square_rgb(original, size))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            print(f"Skipping {path.name}: {error}")
            continue
        digest = hashlib.sha256(photo.tobytes()).hexdigest()
        # Deduplicate exactly matching model inputs before assigning a split.
        if digest in identities:
            continue
        identities.add(digest)
        photos.append(photo)
        records.append({"file": path.relative_to(source).as_posix(), "sha256_rgb": digest})
        if limit and len(photos) == limit:
            break
    if len(photos) < 12:
        raise ValueError("Provide at least 12 distinct, readable images.")
    validation_count = max(2, round(len(photos) * 0.1))
    manifest = {
        "size": size,
        "seed": seed,
        "validation": records[:validation_count],
        "train": records[validation_count:],
    }
    data_root = output.parent.resolve()
    if source.resolve().is_relative_to(data_root):
        manifest["sourceFolder"] = source.resolve().relative_to(data_root).as_posix()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as directory:
        prepared = Path(directory) / "prepared"
        prepared.mkdir()
        np.save(prepared / "validation.npy", np.stack(photos[:validation_count]), allow_pickle=False)
        np.save(prepared / "train.npy", np.stack(photos[validation_count:]), allow_pickle=False)
        (prepared / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        prepared.rename(output.absolute())
    print(f"Prepared {len(photos) - validation_count} train and {validation_count} validation images in {output}")


def synthetic(output, count, seed):
    """Simple mountains and water to exercise the pipeline without a download."""
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:128, 0:128] / 127
    base = np.array([75, 135, 192], dtype=np.float32)
    for index in range(count):
        palette = rng.uniform(0.65, 1.3, (4, 3)).astype(np.float32)
        sky = (0.72 + y[..., None] * 0.65) * base * palette[0]
        dusk = rng.uniform(-0.02, 0.21)
        sky[:, :, 0] += dusk * 250
        scene = sky.copy()
        for layer in range(2):
            phase = rng.uniform(0, 2 * np.pi)
            ridge = (0.43 + 0.15 * layer + 0.11 * np.sin(x * 8 + phase)
                     + 0.055 * np.sin(x * 19 - phase) + 0.021 * np.sin(x * 41 + phase))
            colour = np.array([96, 116, 128] if layer == 0 else [42, 75, 57])
            shading = 0.75 + 0.22 * np.sin(x * 11 + phase) + y * 0.25
            scene = np.where((y > ridge)[..., None], colour * palette[layer + 1] * shading[..., None], scene)
        shore = 0.76 + 0.05 * np.sin(x * 4 + rng.uniform(0, 5))
        water = np.array([51, 105, 117]) * palette[3] * (1.0 + 0.11 * np.sin(y * 90 + x * 7))[..., None]
        scene = np.where((y > shore)[..., None], water, scene)
        scene += rng.normal(0, 2.5, (128, 128, 1))
        Image.fromarray(scene.clip(0, 255).astype(np.uint8)).save(output / f"scene-{index:04}.png")
    print(f"Wrote {count} procedural images to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("synthetic")
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--count", type=int, default=128)
    demo.add_argument("--seed", type=int, default=42)
    pre = commands.add_parser("prepare")
    pre.add_argument("--source", type=Path, required=True)
    pre.add_argument("--output", type=Path, required=True)
    size = pre.add_mutually_exclusive_group(required=True)
    size.add_argument("--size", type=int, choices=IMAGE_SIZES)
    size.add_argument("--preset", choices=PRESETS, help="Use the preset's original image size")
    pre.add_argument("--seed", type=int, default=42)
    pre.add_argument("--limit", type=int)
    sample = commands.add_parser("prepare-sample", help="Prepare 128 procedural landscapes")
    sample.add_argument("--output", type=Path, required=True)
    size = sample.add_mutually_exclusive_group(required=True)
    size.add_argument("--size", type=int, choices=IMAGE_SIZES)
    size.add_argument("--preset", choices=PRESETS, help="Use the preset's original image size")
    args = parser.parse_args()
    if args.command == "synthetic":
        if args.count < 12:
            parser.error("--count must be at least 12")
        synthetic(args.output, args.count, args.seed)
    elif args.command == "prepare-sample":
        with tempfile.TemporaryDirectory(prefix="landscape-gpt-photos-") as directory:
            source = Path(directory)
            synthetic(source, 128, seed=42)
            prepare(source, args.output, args.size or PRESETS[args.preset].size, seed=42, limit=None)
    else:
        if args.limit is not None and args.limit < 12:
            parser.error("--limit must be at least 12")
        prepare(args.source, args.output, args.size or PRESETS[args.preset].size, args.seed, args.limit)


if __name__ == "__main__":
    main()
