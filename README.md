# Coronary ISR Prediction

This repository provides two deep learning models for lesion-level 1-year in-stent restenosis (ISR) prediction from diagnostic pre-PCI and final post-PCI coronary angiographic sequences. The models use angiographic frames and lesion bounding boxes only, without structured clinical input.

Model weights and anonymous demo samples are hosted separately on Hugging Face, so the GitHub repository contains only source code and documentation.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download model weights and samples

The assets are available from the [AngioISR Hugging Face repository](https://huggingface.co/99xy/AngioISR):

- [pre-PCI model weights](https://huggingface.co/99xy/AngioISR/tree/main/pre_pci.pth)
- [post-PCI model weights](https://huggingface.coioISR/tree/main/post_pci.pth)
- [anonymous demo samples](https://huggingface.co/99xy/AngioISR/tree/main/samples)

Download both weights and all demo samples with one command:

```bash
python download_assets.py
```

By default, the weights are saved to `weights/`, and the demo samples are saved to `samples/`. These directories, together with `outputs/` and `runs/`, are excluded from Git version control.

A different download directory can be selected:

```bash
python download_assets.py --output-dir your_path/local/assets
```

When using a different directory, pass `--weights-dir` and `--samples` explicitly to `predict.py`.

## Run the sample demo

After downloading the assets, run from the repository root:

```bash
python predict.py --device cpu
```

For GPU inference:

```bash
python predict.py --device cuda --batch-size 16
```

The demo loads the two checkpoints, processes the pre-PCI and post-PCI samples independently, and writes lesion-level results to `outputs/predictions.csv`.

Each result contains the anonymous `sample_id`, `modality`, `frame_sampling`, `num_frames`, and predicted `isr_probability`.

## Training

The development JSON must contain predefined `train` and `test` lists. Here, `test` denotes not the independent temporal test set. Patient overlap between the two lists is rejected automatically. The temporal test set must not be passed to `train.py`.

```json
{
  "train": [
    {"id": "anonymous_id", "file": "your_path/frame.nii.gz", "box": [[10, 20], [100, 120]], "label": 0}
  ],
  "test": [
    {"id": "another_id", "file": "your_path/frame.nii.gz", "box": [[10, 20], [100, 120]], "label": 1}
  ]
}
```

Train the two models independently:

```bash
python train.py \
  --modality pre_pci \
  --data your_path/pre_pci_split.json \
  --output-dir runs/pre_pci

python train.py \
  --modality post_pci \
  --data your_path/post_pci_split.json \
  --output-dir runs/post_pci
```

Resume an interrupted experiment:

```bash
python train.py \
  --modality pre_pci \
  --data your_path/pre_pci_split.json \
  --output-dir runs/pre_pci \
  --resume runs/pre_pci/last.pth
```

Each experiment directory contains `config.json`, `metrics.csv`, `training.log`, `training_summary.json`, `best.pth`, and `last.pth`. Use `best.pth` for inference and `last.pth` for resuming. Optional periodic checkpoints and early stopping are available through `--save-every` and `--early-stopping`.

## Validate a checkpoint

After downloading the weights:

```bash
python model.py --weights weights/pre_pci.pth --device cpu
```

This checks strict checkpoint loading and a forward pass, and prints the model configuration and parameter count.

## Privacy and intended use

The example CSV contains no patient identifiers, clinical variables, original file names, or acquisition dates. It contains only anonymous sample identifiers, inference metadata, and binary ISR labels for evaluation. Images were rewritten with anonymous names and without source metadata. Review institutional requirements before redistributing medical images.

This code is provided for research and demonstration only, not for clinical diagnosis or treatment decisions.
