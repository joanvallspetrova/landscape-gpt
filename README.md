# Landscape GPT

I trained a small GPT to finish a landscape from half a photo. The model sees the left half and generates the right half.

[Open the browser demo](https://joanvallspetrova.github.io/landscape-gpt/) to see three completions per photo. The page shows saved outputs, so it works without Python, a GPU, or an account. The local dashboard can generate new completions from your photos and train new models.

## Run the released model

Clone this repository and install PyTorch using the [PyTorch install guide](https://pytorch.org/get-started/locally/) and `python -m pip install -r requirements.txt`. Download [landscape-gpt-192.pt](https://github.com/joanvallspetrova/landscape-gpt/releases/latest/download/landscape-gpt-192.pt) into `runs/release/gpt/` and open the dashboard, or run:

```powershell
python -u -m landscape_gpt.inference --image path/to/photo.jpg --checkpoint runs/release/gpt/landscape-gpt-192.pt --output runs/release/demo.html
```

The checkpoint contains the GPT and its tokenizer. To train or resume training, use the commands and training snapshots described below.

## What I built

1. **Prepare the photos.** Crop each image to a square, remove exact duplicates after resizing, and split the photos into training and validation sets with a fixed seed.
2. **Train the image tokenizer.** A convolutional network compresses each half into a grid of discrete codes and learns to reconstruct it. Four quantized values combine to give one of 1,225 possible codes at each grid position.
3. **Train GPT.** Encode the visible half and the hidden half independently so the input cannot reveal hidden pixels. GPT learns to predict the hidden codes one at a time. For left-to-right runs, I transpose the spatial axes to put the left half first in the sequence.
4. **Complete an image.** GPT samples the missing codes, the tokenizer decodes them to RGB, and the original visible pixels are copied into the output.

## Portfolio experiment

| Setting | Value |
| --- | --- |
| Dataset | Landscape Pictures, 3,729 training photos and 414 validation photos |
| Resolution | 192 × 192 pixels |
| Model | Full GPT, 18,210,432 parameters |
| Training | 3,000 tokenizer steps and 6,000 GPT steps |
| Hardware | NVIDIA GeForce RTX 3060 Laptop GPU |
| Effective GPT batch | 4 images per step, processed one at a time |
| Demo sampling | Three variations per photo, seed 42, temperature 0.85, top-k 64 |

I verified that the visible half matches the input pixel for pixel in all nine demo outputs. The model can extend broad shapes and colours, but it can miss fine detail and leave a visible seam. The original photo gives a reference for each example.

The larger tokenizer improved reconstruction PSNR from **22.85 to 25.70 dB** on the same 414 validation photos. The released GPT scored **3.5442 validation loss** and **25.44% next-token accuracy** at step 6,000 with the new tokenizer. Token losses depend on the vocabulary produced by each tokenizer. I compared the actual completions on the same inputs to judge their visual quality.

The training dataset is [Landscape Pictures on Kaggle](https://www.kaggle.com/datasets/arnaud58/landscape-pictures), listed as CC0. The demo uses photos from Wikimedia Commons with public-domain credits: [Yosemite Valley by Jon Sullivan](https://commons.wikimedia.org/wiki/File:El_capitan_and_merced_river_in_Yosemite_park.jpg), [Crater Lake by Tupper Ansel Blake, USFWS](https://commons.wikimedia.org/wiki/File:Crater_lake_crater_lake_national_park_Oregon.jpg), and [Great Sand Dunes by M. Reed, NPS](https://commons.wikimedia.org/wiki/File:Great_Sand_Dunes_National_Park_and_Preserve_(32382686824).jpg). The model is inspired by [Andrej Karpathy’s GPT lecture](https://github.com/karpathy/ng-video-lecture), [Image GPT](https://proceedings.mlr.press/v119/chen20s.html), and [Finite Scalar Quantization](https://arxiv.org/abs/2309.15505).

### Reproduce the released run

Put the original Kaggle photos in `data/landscape-pictures`. Run the following in a fresh checkout:

```powershell
python -u -m training.data prepare --source data/landscape-pictures --size 192 --seed 42 --output data/landscape-pictures-dataset-192
python -u -m training.train tokenizer --preset full --data data/landscape-pictures-dataset-192 --run runs/landscape-192 --device cuda --steps 3000 --batch-size 8 --accumulation 1 --eval-every 250
python -u -m training.train gpt --preset full --data data/landscape-pictures-dataset-192 --run runs/landscape-192 --device cuda --steps 6000 --schedule-steps 6000 --batch-size 1 --accumulation 4 --eval-every 250
```

Save the three credited demo photos as `yosemite.jpg`, `crater.jpg`, and `dunes.jpg` in one folder. Run `python -m scripts.export_demo --photos path/to/photos --model runs/landscape-192/gpt/best.pt` to recreate the gallery. Exact training results can vary with hardware and PyTorch versions.

## Run the dashboard locally

From the project directory, install PyTorch for your machine using the [PyTorch install guide](https://pytorch.org/get-started/locally/), then run:

```powershell
python -m pip install -r requirements.txt
python -u -m landscape_gpt.dashboard
```

Open [the local dashboard](http://127.0.0.1:8765). Tested on Windows with Python 3.14 and CUDA PyTorch. The dashboard can also run on CPU. Add `--port 8766` if port 8765 is already in use.

- **Complete.** Choose a photo and a GPT model version. Pick a second version if you want to compare. The app produces three variations per model and can export them as an HTML report. Temperature changes sampling variety, top-k limits how many candidate codes can be sampled at each position, and the seed controls the random draws.
- **Train.** Put photos in a folder under `data/`, then use **Prepare a dataset** to crop and split them. Choose the resulting dataset, your preset, and **Create new run**. Train the image tokenizer first. Then select the same run and switch to GPT. Resolution comes from the prepared dataset, with square sizes from 32 to 192 pixels.
- **Stop and resume.** **Stop and save** finishes the current optimizer step and writes a checkpoint. To continue, choose the same stage, dataset, preset, and run folder, then enter a higher **Total steps** target. Closing the browser tab leaves training running. Ctrl+C in the dashboard terminal requests a save before shutdown.

## Train from the command line

Use Mini for a quick experiment and Full for more model capacity. These are starting settings:

| Preset | Example image size | GPT width / layers / heads | Tokenizer steps | GPT steps |
| --- | --- | --- | ---: | ---: |
| Mini | 32 × 32 | 128 / 4 / 4 | 600 | 1,200 |
| Full | 96 × 96 | 384 / 10 / 6 | 8,000 | 16,000 |

**Mini with generated sample images**

```powershell
python -u -m training.data prepare-sample --size 32 --output data/mini
python -u -m training.train tokenizer --preset mini --data data/mini --run runs/mini
python -u -m training.train gpt --preset mini --data data/mini --run runs/mini
python -u -m landscape_gpt.inference --validation-data data/mini --checkpoint runs/mini/gpt/best.pt --output runs/mini/demo.html
```

**Full with real photos**

Put JPG, PNG, WebP or BMP images in `data/photos`. The preparation command also reads its subfolders.

```powershell
python -u -m training.data prepare --source data/photos --size 96 --output data/full
python -u -m training.train tokenizer --preset full --data data/full --run runs/full --device cuda
python -u -m training.train gpt --preset full --data data/full --run runs/full --device cuda
python -u -m landscape_gpt.inference --validation-data data/full --checkpoint runs/full/gpt/best.pt --output runs/full/demo.html
```

Open the generated `demo.html` in your browser. Repeat `--checkpoint` to compare models, add `--index 1` for another validation photo, or replace `--validation-data data/full` with `--image path/to/photo.jpg` to use your own input.

New runs generate the right half. To train a bottom-half model, pass `--direction bottom` when you start the tokenizer in a new run folder. The GPT inherits that direction. Earlier snapshots without direction metadata generate the bottom half.

### Training settings and saved files

- **Microbatch** is the number of images processed in one pass. **Accumulation** is the number of passes combined before a weight update. A microbatch of 2 and accumulation of 8 means 16 images per optimizer step. Use a smaller microbatch if GPU memory is tight.
- **Resolution** sets the number of image tokens. Larger images take more memory and time. Prepare a new split and start a new run when changing resolution. Try `--steps 20 --eval-every 10` to check memory and speed before a longer run.
- **Learning-rate schedule** controls how quickly the optimizer reduces the size of its updates. On a new run, `--schedule-steps` sets the number of steps over which this happens. Resume restores the schedule from the saved checkpoint.
- **Checkpoints** live in `runs/<run>/<stage>/`. `last.pt` is the latest saved state and `best.pt` is selected by validation loss. The GPT checkpoint contains its tokenizer. Resume with `--resume --steps N`, where N is the total target. Use a new run folder for a new tokenizer and GPT pair.
- **Metrics and settings** are stored beside the checkpoints in `metrics.jsonl` and `settings.json`. Check reconstruction quality and code usage for the tokenizer, then compare GPT checkpoints on the same tokenizer and validation split.

## Where to read the code

| File | What to look for |
| --- | --- |
| [training/data.py](training/data.py) | Cropping, deduplication, splitting, and generated sample photos |
| [training/model.py](training/model.py) | `encode_image()`, `completion_loss()`, and `sample()` trace the model from input to output |
| [training/train.py](training/train.py) | The training loop, gradient accumulation, evaluation, and resume |
| [training/runtime.py](training/runtime.py) | Device selection and checkpoint I/O |
| [landscape_gpt/inference.py](landscape_gpt/inference.py) | The missing-half generation and the downloadable report |
| [landscape_gpt/dashboard/](landscape_gpt/dashboard/) | Local web interface, API, and training job runner |
| [docs/](docs/) | Portfolio preview and saved examples |

`data/` and `runs/` hold local inputs and outputs and are excluded by `.gitignore`.
