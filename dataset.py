import ast
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from monai.transforms import NormalizeIntensity, Resize
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Frame:
    sample_id: str
    modality: str
    image_path: Path
    box: tuple[int, int, int, int]
    sequence_id: str | None = None


@dataclass(frozen=True)
class ImageRecord:
    image_path: Path
    box: tuple[int, int, int, int]
    label: int


def read_samples(csv_path):
    csv_path = Path(csv_path)
    samples = defaultdict(list)

    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {
            "sample_id",
            "modality",
            "image_path",
            "box_x1",
            "box_y1",
            "box_x2",
            "box_y2",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Sample CSV must contain columns: {sorted(required)}")

        for row in reader:
            modality = row["modality"].strip()
            if modality not in {"pre_pci", "post_pci"}:
                raise ValueError(f"Unsupported modality: {modality}")

            box = tuple(int(row[f"box_{corner}"]) for corner in ("x1", "y1", "x2", "y2"))
            frame = Frame(
                sample_id=row["sample_id"].strip(),
                modality=modality,
                image_path=csv_path.parent / row["image_path"],
                box=box,
                sequence_id=row.get("sequence_id") or row["sample_id"].strip(),
            )
            samples[(modality, frame.sample_id)].append(frame)

    if not samples:
        raise ValueError("No samples were found in the CSV file.")
    return samples


def load_image(image_path):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    suffix = image_path.suffix.lower()
    if image_path.name.lower().endswith((".nii", ".nii.gz")):
        array = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
    elif suffix == ".npy":
        array = np.load(image_path)
    elif suffix == ".npz":
        with np.load(image_path) as archive:
            array = archive[archive.files[0]]
    else:
        raise ValueError(f"Supported formats are NIfTI, NPY, and NPZ: {image_path}")

    array = np.asarray(array, dtype=np.float32).squeeze()
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D frame, got shape {array.shape}: {image_path}")
    return array


def center_crop(image, box, crop_size):
    """Center-crop an image and translate bounding-box coordinates accordingly."""
    height, width = image.shape[-2:]
    crop_height = min(height, crop_size)
    crop_width = min(width, crop_size)
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2

    image = image[..., top:top + crop_height, left:left + crop_width]
    x1, y1, x2, y2 = box
    return image, (x1 - left, y1 - top, x2 - left, y2 - top)


def preprocess_image(image_path, box, image_size=512, box_weight=3.0):
    array = load_image(image_path)
    image = torch.from_numpy(array).unsqueeze(0)
    image, box = center_crop(image, box, image_size)
    image = NormalizeIntensity()(image)

    x1, y1, x2, y2 = box
    height, width = image.shape[-2:]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid bounding box {box} for {image_path}")

    mask = torch.ones_like(image)
    mask[..., y1:y2, x1:x2] = box_weight
    image = image * mask
    image = Resize(spatial_size=(image_size, image_size))(image)
    return image.float()


def preprocess_frame(frame, image_size=512, box_weight=3.0):
    return preprocess_image(
        frame.image_path,
        frame.box,
        image_size=image_size,
        box_weight=box_weight,
    )


class AngiographyDataset(Dataset):
    """Frame-level dataset; labels are inherited from the corresponding lesion."""

    def __init__(self, records, modality, image_size=512, box_weight=3.0):
        if modality not in {"pre_pci", "post_pci"}:
            raise ValueError(f"Unsupported modality: {modality}")
        self.records = list(records)
        self.modality = modality
        self.image_size = image_size
        self.box_weight = box_weight

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = preprocess_image(
            record.image_path,
            record.box,
            image_size=self.image_size,
            box_weight=self.box_weight,
        )
        return image, torch.tensor(record.label, dtype=torch.long)


def _parse_box(value):
    box = ast.literal_eval(value) if isinstance(value, str) else value
    if len(box) != 2 or any(len(point) != 2 for point in box):
        raise ValueError(f"Expected [[x1, y1], [x2, y2]], got {box}")
    return tuple(int(coordinate) for point in box for coordinate in point)


def _parse_records(items, json_root):
    records = []
    for item in items:
        image_path = Path(item["file"])
        if not image_path.is_absolute():
            image_path = json_root / image_path
        label = int(item["label"])
        if label not in {0, 1}:
            raise ValueError(f"Labels must be 0 or 1, got {label}")
        records.append(ImageRecord(image_path, _parse_box(item["box"]), label))
    return records


def _patient_identifiers(items):
    return {str(item["id"]) for item in items if item.get("id") is not None}


def load_training_split(data_path, modality, image_size=512, box_weight=3.0):
    """Load predefined splits and reject accidental patient-level leakage."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Training split not found: {data_path}")

    with data_path.open(encoding="utf-8") as file:
        split = json.load(file)
    required_splits = ("train", "val", "test")
    missing_splits = [name for name in required_splits if name not in split]
    if missing_splits:
        raise ValueError(f"Missing dataset splits: {missing_splits}")
    if not split["train"] or not split["val"]:
        raise ValueError("Training and validation lists must not be empty")

    patient_sets = {
        name: _patient_identifiers(split[name])
        for name in required_splits
    }
    for index, first in enumerate(required_splits):
        for second in required_splits[index + 1:]:
            overlap = patient_sets[first] & patient_sets[second]
            if overlap:
                raise ValueError(
                    f"Patient leakage detected between {first} and {second}: "
                    f"{len(overlap)} patient(s)"
                )

    train_records = _parse_records(split["train"], data_path.parent)
    validation_records = _parse_records(split["val"], data_path.parent)
    train_dataset = AngiographyDataset(
        train_records, modality, image_size=image_size, box_weight=box_weight
    )
    validation_dataset = AngiographyDataset(
        validation_records, modality, image_size=image_size, box_weight=box_weight
    )
    return train_dataset, validation_dataset


def create_dataloaders(
    data_path,
    modality,
    batch_size,
    image_size=512,
    box_weight=3.0,
    num_workers=1,
    pin_memory=False,
):
    train_dataset, validation_dataset = load_training_split(
        data_path,
        modality,
        image_size=image_size,
        box_weight=box_weight,
    )
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)
    return train_loader, validation_loader
