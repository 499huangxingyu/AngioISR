# Coronary ISR Prediction

This repository provides two deep learning models for lesion-level 1-year in-stent restenosis (ISR) prediction from diagnostic pre-PCI and final post-PCI coronary angiographic sequences. The models use angiographic frames and lesion bounding boxes only, without structured clinical input.

Model weights and anonymous demo samples are hosted separately on Hugging Face, so the GitHub repository contains only source code and documentation.

## Method

1. Pre-PCI and post-PCI models are trained independently.
2. Individual frames are treated as independent instances during training.
3. Each frame is centre-cropped, intensity-normalized, processed by Box Weighting, and resized to 512 × 512 pixels.
4. Box Weighting multiplies pixels inside the annotated lesion bounding box by 3 and leaves pixels outside unchanged.
5. During inference, frame-level probabilities are averaged across the selected frames of a lesion.

## Repository layout

```text
.
├── model.py              # Network definition and strict checkpoint loading
├── dataset.py            # Centre cropping, Box Weighting, and data loaders
├── train.py              # Frame-level training and validation
├── predict.py            # Lesion-level inference and frame-sampling strategies
├── download_assets.py    # Hugging Face weight and sample downloader
├── requirements.txt
└── README.md
```

After downloading the assets, the following directories are created locally:

```text
weights/
├── pre_pci.pth
└── post_pci.pth
samples/
├── samples.csv
├── pre_pci/              # 10 anonymous example lesions
└── post_pci/             # 10 anonymous example lesions
```

The `weights`, `samples`, `outputs`, and `runs` directories are excluded from Git version control.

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
- [post-PCI model weights](https://huggingface.co/99xy/AngioISR/tree/main/post_pci.pth)
- [anonymous demo samples](https://huggingface.co/99xy/AngioISR/tree/main/samples)

Download both weights and all demo samples with one command:

```bash
python download_assets.py
```

By default, files are placed in `weights/` and `samples/` under the repository root. A different local directory can be selected:

```bash
python download_assets.py --output-dir your_path/local/assets
```

If assets are downloaded manually, preserve the directory layout shown above. When using a different directory, pass `--weights-dir` and `--samples` explicitly to `predict.py`.

## Run the sample demo

After downloading the assets, run from the repository root:

```bash
python predict.py --device cpu
```

For GPU inference:

```bash
python predict.py --device cuda --batch-size 16
```

The demo loads the two checkpoints, processes the pre-PCI and post-PCI samples independently, and writes lesion-level results to `outputs/predictions.csv`. The output contains:

- `sample_id`: anonymous lesion identifier;
- `modality`: `pre_pci` or `post_pci`;
- `frame_sampling`: selected frame-sampling strategy;
- `num_frames`: number of frames used;
- `isr_probability`: predicted probability of ISR.

## Frame-sampling strategies

Use all available frames, which is the baseline strategy:

```bash
python predict.py --frame-sampling all
```

Alternatively, select central frames within each angiographic projection before lesion-level averaging:

```bash
python predict.py --frame-sampling middle5 --output outputs/middle5.csv
python predict.py --frame-sampling middle10 --output outputs/middle10.csv
```

If a projection contains fewer frames than requested, all its frames are retained.

## Training

The development JSON must contain predefined `train` and `test` lists. Here, `test` denotes the development validation set, not the independent temporal test set. Patient overlap between the two lists is rejected automatically. The temporal test set must not be passed to `train.py`.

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

Both models use the settings reported in Table S2:

| Parameter | pre-PCI and post-PCI |
|---|---:|
| Image size | 512 |
| Epochs | 1000 |
| Batch size | 8 |
| Optimizer | SGD |
| Learning rate | 0.0001 |
| Weight decay | 0.0005 |
| Momentum | 0.9 |
| Loss | Cross-entropy |
| Random seed | 2024 |

The original experiments used an NVIDIA RTX 3090. The code also supports CPU and other CUDA devices.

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

## Custom data

Create one CSV row per frame. Paths are resolved relative to the CSV file.

```csv
sample_id,modality,image_path,box_x1,box_y1,box_x2,box_y2,sequence_id
case_001,pre_pci,images/case_001/frame_000.nii.gz,120,98,260,230,projection_001
case_001,pre_pci,images/case_001/frame_001.nii.gz,120,98,260,230,projection_001
```

Accepted modalities are `pre_pci` and `post_pci`. Supported formats are NIfTI (`.nii`, `.nii.gz`), NPY, and NPZ. Bounding boxes follow `(x1, y1, x2, y2)` order in the original image. Frames from one lesion share `sample_id`; frames from one projection additionally share `sequence_id`. If `sequence_id` is omitted, the lesion is treated as one sequence.

The supplied `samples/samples.csv` also contains a `label` column for demo evaluation: `0` means no ISR and `1` means ISR. Labels are repeated across frames of the same lesion and are not used during inference. Custom inference CSV files do not need a label column.

For larger images, centre cropping translates the bounding box into cropped coordinates before Box Weighting. Smaller images are retained and resized to 512 × 512.

## Privacy and intended use

The example CSV contains no patient identifiers, clinical variables, original file names, or acquisition dates. It contains only anonymous sample identifiers, inference metadata, and binary ISR labels for evaluation. Images were rewritten with anonymous names and without source metadata. Review institutional requirements before redistributing medical images.

This code is provided for research and demonstration only, not for clinical diagnosis or treatment decisions.
