"""Rebuild the three saved cases shown in the public demo."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from landscape_gpt.inference import complete
from training.runtime import device_for


def export(photos, model, output, device):
    output.mkdir(parents=True, exist_ok=True)
    for scene in ("yosemite", "crater", "dunes"):
        with Image.open(photos / f"{scene}.jpg") as image:
            result = complete(image, model, 3, 0.85, 64, 42, device)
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
    parser.add_argument("--photos", type=Path, required=True, help="Folder with yosemite.jpg, crater.jpg, and dunes.jpg")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/examples"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    export(args.photos, args.model, args.output, device_for(args.device))
