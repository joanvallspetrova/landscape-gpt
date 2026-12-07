"""Generate landscape completions and write a self-contained HTML comparison."""

import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from training.data import square_rgb
from training.model import ImageTokenizer, LandscapeGPT, checkpoint_direction, checkpoint_size, preset_for
from training.runtime import autocast_for, device_for, load_checkpoint, to_images


@torch.inference_mode()
def complete(image, path, count, temperature, top_k, seed, device, *, checkpoint=None):
    if checkpoint is None:
        checkpoint = load_checkpoint(path)
    if checkpoint["identity"]["stage"] != "gpt":
        raise ValueError(f"{path} is a tokenizer checkpoint. Choose a checkpoint in the gpt folder.")
    if "image_tokenizer" not in checkpoint:
        raise ValueError(
            f"{path} does not contain an embedded image_tokenizer. "
            "Choose a self-contained GPT checkpoint that includes image_tokenizer weights."
        )
    name = checkpoint["identity"]["preset"]
    preset = preset_for(name, checkpoint_size(checkpoint["identity"]))
    direction = checkpoint_direction(checkpoint["identity"])
    tokenizer = ImageTokenizer(preset.image_width).to(device).eval()
    tokenizer.load_state_dict(checkpoint["image_tokenizer"])
    model = LandscapeGPT(preset).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    original = np.array(square_rgb(image, preset.size))
    ordered = original.swapaxes(0, 1) if direction == "right" else original
    visible = ordered[:preset.size // 2]
    prefix = tokenizer.quantize(to_images(visible[None], device))[1].flatten(1).expand(count, -1)
    generator = torch.Generator(device=device).manual_seed(seed)
    started = time.perf_counter()
    with autocast_for(device):
        codes = model.sample(prefix, temperature, top_k, generator)
    hidden = codes.reshape(count, model.side // 2, model.side)
    generated = (tokenizer.decode_ids(hidden).permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()
    # Keep the visible pixels exact, then put the result back in photo coordinates.
    images = [np.concatenate((visible, sample), axis=0) for sample in generated]
    preview = ordered.copy()
    preview[preset.size // 2:] = [31, 40, 43]
    if direction == "right":
        preview = preview.swapaxes(0, 1)
        images = [sample.swapaxes(0, 1) for sample in images]
    metrics = checkpoint["metrics"]
    print(f"{path} | {count} completions | {time.perf_counter() - started:.2f} s")
    return {
        "label": f"{name.title()} · {path.stem} · step {checkpoint['step']:,}",
        "preview": preview,
        "original": original,
        "images": images,
        "size": preset.size,
        "direction": direction,
        "loss": metrics["val_loss"],
    }


def image_data(array):
    with BytesIO() as data:
        Image.fromarray(array).save(data, format="PNG")
        return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def encode_result(run):
    """Encode the images once for the dashboard and the offline report."""
    return {
        **run,
        "preview": image_data(run["preview"]),
        "original": image_data(run["original"]),
        "images": [image_data(image) for image in run["images"]],
    }


def tile(source, label):
    return f'<figure><img src="{escape(source, quote=True)}" alt="{escape(label)}"><figcaption>{escape(label)}</figcaption></figure>'


def render_report(runs, seed, temperature, top_k):
    sections = []
    for run in runs:
        direction = run["direction"]
        panels = tile(run["preview"], "Visible left half" if direction == "right" else "Visible top half")
        panels += "".join(tile(image, f"Completion {index}") for index, image in enumerate(run["images"], 1))
        sections.append(f"""
          <section aria-label="{escape(run['label'])}">
            <div class="section-head">
              <h2>{escape(run['label'])}</h2>
              <p>{direction.title()} half generated · {run['size']}×{run['size']} · Validation loss {run['loss']:.3f}</p>
            </div>
            <div class="gallery">{panels}</div>
            <details><summary>Reveal the original image</summary>{tile(run["original"], "Original after resizing")}</details>
          </section>""")
    template = (Path(__file__).parent / "templates" / "report.html").read_text(encoding="utf-8")
    return template.replace("{{RUNS}}", "".join(sections)).replace(
        "{{SAMPLING}}", f"Seed {seed} · Temperature {temperature:g} · Top-k {top_k}"
    )


def write_report(output, runs, seed, temperature, top_k):
    report = render_report([encode_result(run) for run in runs], seed, temperature, top_k)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Open {output.resolve()} in your browser.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--validation-data", type=Path, help="Prepared dataset folder")
    parser.add_argument("--index", type=int, default=0, help="Image index in the prepared validation split")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True, help="Repeat to compare another checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not (1 <= args.samples <= 8 and 0 < args.temperature < 10 and 1 <= args.top_k <= ImageTokenizer.vocab_size):
        parser.error("Use 1–8 samples, temperature between 0 and 10, and top-k between 1 and 1225.")
    device = device_for(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    if args.image:
        with Image.open(args.image) as original:
            image = original.copy()
    else:
        validation = np.load(args.validation_data / "validation.npy", mmap_mode="r", allow_pickle=False)
        if not 0 <= args.index < len(validation):
            parser.error(f"--index must be between 0 and {len(validation) - 1}")
        image = Image.fromarray(np.array(validation[args.index]))
    runs = [complete(image, path, args.samples, args.temperature, args.top_k, args.seed, device) for path in args.checkpoint]
    write_report(args.output, runs, args.seed, args.temperature, args.top_k)


if __name__ == "__main__":
    main()
