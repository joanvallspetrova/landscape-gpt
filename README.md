# Landscape GPT

I trained a 100M-parameter GPT to look at the left half of a landscape and generate the right half.

[Open the browser demo](https://joanvallspetrova.github.io/landscape-gpt/) to explore five photos and three completions per photo. The public page loads saved outputs. The local dashboard trains models and generates new completions from your photos.

## Trainer and executor

The **Train** tab prepares image folders, sets training options, plots validation loss and saves checkpoints.

[![Train tab showing a Large GPT run and its validation loss](docs/dashboard/train.jpg)](docs/dashboard/train.jpg)

The **Complete** tab runs a saved model on a photo, displays alternative completions and can download an HTML report.

[![Complete tab showing the photo, mask and three generated completions](docs/dashboard/complete.jpg)](docs/dashboard/complete.jpg)

## Run the released model

Clone this repository and install PyTorch using the [PyTorch install guide](https://pytorch.org/get-started/locally/) and `python -m pip install -r requirements.txt`. Download [landscape-gpt-192.pt](https://github.com/joanvallspetrova/landscape-gpt/releases/latest/download/landscape-gpt-192.pt) into `runs/release/gpt/` and open the dashboard, or run:

```powershell
python -u -m landscape_gpt.inference --image path/to/photo.jpg --checkpoint runs/release/gpt/landscape-gpt-192.pt --output runs/release/demo.html
```

The checkpoint contains the GPT and its tokenizer. To train or resume training, use the commands and training snapshots described below.

## Architecture

1. **Prepare the photos.** Crop each image to a square, remove exact duplicates after resizing, and split the photos into training and validation sets with a fixed seed.
2. **Train the image tokenizer.** A convolutional encoder and decoder learn to reconstruct each half. Two stride-2 convolutions shrink it by four in both directions. Finite scalar quantization combines four values with 7, 7, 5 and 5 levels into one of 1,225 codes. A 192 × 192 image becomes a 48 × 48 token grid.
3. **Train GPT.** I encode the two halves independently. For left-to-right runs, I transpose the spatial axes to put the left half first in the sequence. A causal transformer with learned row and column embeddings, RMSNorm and gated feed-forward layers predicts only the hidden half in the training loss. The input and output share the token embedding weights.
4. **Complete an image.** The GPT caches its attention keys and values as it samples 1,152 missing codes. The decoder translates those codes to RGB. The visible pixels are copied into the output.

I initialized the Large GPT from my trained Full GPT by doubling the width and adding four blocks. The new blocks start as identities and the widened weights preserve the original predictions at initialization. I then fine-tuned the expanded model with AdamW and a fresh optimizer state. [The weight transfer](training/transfer.py) and [the GPT architecture](training/model.py) are separate from the [inference pipeline](landscape_gpt/inference.py).

## Portfolio experiment

| Setting | Value |
| --- | --- |
| Dataset | Landscape Pictures, 3,729 training photos and 414 validation photos |
| Resolution | 192 × 192 pixels |
| Model | Large GPT, 100,128,000 parameters |
| Transformer | 14 blocks, 12 attention heads, width 768, feed-forward width 2,048 |
| Context | 2,304 token positions, with 1,152 tokens generated |
| Training | 3,000 tokenizer steps, 6,000 Full GPT steps, and 1,800 Large GPT fine-tuning steps |
| Hardware | NVIDIA GeForce RTX 3060 Laptop GPU |
| Effective Large batch | 2 images per step, processed one at a time |
| Large learning rate | Warmup to 0.0001, then cosine decay |
| Demo sampling | Three variations per photo, seed 42, temperature 0.85, top-k 64 |

I verified that the visible half matches the input pixel for pixel in all 15 demo outputs. The model can extend broad shapes and colours, but it can miss fine detail and leave a visible seam. The original photo gives a reference for each example.

The Full GPT scored **3.5442 validation loss**. The released Large GPT scored **3.5352** with **25.49% next-token accuracy**. Both used the same tokenizer and 414 validation photos. The release averages the Large weights saved at steps 1,350, 1,500, 1,650 and 1,800. The last checkpoint alone scored 3.5356. These numbers measure token prediction. For image quality, I also compared the completions on the same photos.

The training dataset is [Landscape Pictures on Kaggle](https://www.kaggle.com/datasets/arnaud58/landscape-pictures), listed as CC0. Demo photo credits are [Yosemite Valley by Jon Sullivan](https://commons.wikimedia.org/wiki/File:El_capitan_and_merced_river_in_Yosemite_park.jpg), [Crater Lake by Tupper Ansel Blake, USFWS](https://commons.wikimedia.org/wiki/File:Crater_lake_crater_lake_national_park_Oregon.jpg), [Great Sand Dunes by M. Reed, NPS](https://commons.wikimedia.org/wiki/File:Great_Sand_Dunes_National_Park_and_Preserve_(32382686824).jpg), [Lake at sunset by Sagar Tamang](https://wordpress.org/photos/photo/9476953741/) and [Tropical beach by fabi46](https://wordpress.org/photos/photo/866b062861/). Model references include [Andrej Karpathy’s GPT lecture](https://github.com/karpathy/ng-video-lecture), [Image GPT](https://proceedings.mlr.press/v119/chen20s.html), and [Finite Scalar Quantization](https://arxiv.org/abs/2309.15505).

### Reproduce the released run

Put the original Kaggle photos in `data/landscape-pictures`. Run the following in a fresh checkout:

```powershell
python -u -m training.data prepare --source data/landscape-pictures --size 192 --seed 42 --output data/landscape-pictures-dataset-192
python -u -m training.train tokenizer --preset full --data data/landscape-pictures-dataset-192 --run runs/landscape-192 --device cuda --steps 3000 --batch-size 8 --accumulation 1 --eval-every 250
python -u -m training.train gpt --preset full --data data/landscape-pictures-dataset-192 --run runs/landscape-192 --device cuda --steps 6000 --schedule-steps 6000 --batch-size 1 --accumulation 4 --eval-every 250
New-Item -ItemType Directory -Path runs/landscape-192-large
Copy-Item -Recurse runs/landscape-192/tokenizer runs/landscape-192-large/tokenizer
python -u -m training.train gpt --preset large --data data/landscape-pictures-dataset-192 --run runs/landscape-192-large --device cuda --warm-start runs/landscape-192/gpt/best.pt --steps 1800 --schedule-steps 1800 --batch-size 1 --accumulation 2 --eval-every 150
```

To repeat the weight averaging, keep the `model` state from each of the four late checkpoints, then take the elementwise mean of the corresponding tensors. For the published gallery, use the downloaded checkpoint. Save the five credited photos as `yosemite.jpg`, `crater.jpg`, `dunes.jpg`, `sunset.jpg`, and `beach.jpg`, then run `python -m scripts.export_demo --photos path/to/photos --model runs/release/gpt/landscape-gpt-192.pt`. Exact training results can vary with hardware and PyTorch versions.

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

Use Mini for a quick experiment, Full for more capacity or Large for the 100M architecture. These are the defaults for new runs:

| Preset | Example image size | GPT width / layers / heads | Tokenizer steps | GPT steps |
| --- | --- | --- | ---: | ---: |
| Mini | 32 × 32 | 128 / 4 / 4 | 600 | 1,200 |
| Full | 96 × 96 | 384 / 10 / 6 | 8,000 | 16,000 |
| Large | 192 × 192 | 768 / 14 / 12 | 8,000 | 6,000 |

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
