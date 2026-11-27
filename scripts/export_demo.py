"""Rebuild the five saved cases shown in the public demo."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from landscape_gpt.inference import complete
from training.runtime import device_for


SCENES = ("dunes", "yosemite", "crater", "sunset", "beach")


def export(photos, model, output, device, temperature, top_k):
    output.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        with Image.open(photos / f"{scene}.jpg") as image:
            result = complete(image, model, 3, temperature, top_k, 42, device)
        if result["direction"] != "right" or result["size"] != 192:
            raise ValueError("The demo checkpoint must generate the right half at 192 × 192.")
        original = result["original"]
        Image.fromarray(original).save(output / f"{scene}-original.webp", lossless=True)
        Image.fromarray(result["preview"]).save(output / f"{scene}-input.webp", lossless=True)
        for index, pixels in enumerate(result["images"], 1):
            # The visible input should survive generation and image export exactly.
            if not np.array_equal(pixels[:, :96], original[:, :96]):
                raise ValueError(f"{scene} completion {index} changed the visible half.")
            Image.fromarray(pixels).save(output / f"{scene}-{index}.webp", lossless=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True, help="Folder with " + ", ".join(f"{scene}.jpg" for scene in SCENES))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/examples"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=64)
    args = parser.parse_args()
    if not (0.05 <= args.temperature <= 3 and 1 <= args.top_k <= 1225):
        parser.error("Use a temperature between 0.05 and 3 and a top-k between 1 and 1225.")
    export(args.photos, args.model, args.output, device_for(args.device), args.temperature, args.top_k)
