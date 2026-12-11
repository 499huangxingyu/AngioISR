import argparse
import csv
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from dataset import create_dataloaders
from model import ISRModel


MODALITY_DEFAULTS = {
    "pre_pci": {
        "epochs": 1000,
        "batch_size": 8,
        "learning_rate": 1e-4,
    },
    "post_pci": {
        "epochs": 1000,
        "batch_size": 8,
        "learning_rate": 1e-4,
    },
}


@dataclass(frozen=True)
class TrainingConfig:
    data_path: Path
    modality: str
    output_dir: Path
    epochs: int
    batch_size: int
    learning_rate: float
    momentum: float = 0.9
    weight_decay: float = 5e-4
    box_weight: float = 3.0
    image_size: int = 512
    seed: int = 2024
    device: str = "auto"
    num_workers: int = 1
    resume: Path | None = None
    save_every: int = 0
    early_stopping: int = 0

    def validate(self) -> None:
        if self.modality not in MODALITY_DEFAULTS:
            raise ValueError(f"Unsupported modality: {self.modality}")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer settings")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32")
        if self.box_weight <= 0:
            raise ValueError("box_weight must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if self.save_every < 0 or self.early_stopping < 0:
            raise ValueError("save_every and early_stopping cannot be negative")

    def serializable(self):
        def convert(value):
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [convert(item) for item in value]
            return value

        return convert(asdict(self))


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    auc: float
    sensitivity: float
    specificity: float


class MetricAccumulator:
    def __init__(self):
        self.loss_sum = 0.0
        self.sample_count = 0
        self.correct = 0
        self.true_positive = 0
        self.true_negative = 0
        self.false_positive = 0
        self.false_negative = 0
        self.labels = []
        self.probabilities = []

    def update(self, logits, labels, loss, batch_size):
        probabilities = torch.softmax(logits.detach(), dim=1)[:, 1]
        predictions = logits.detach().argmax(dim=1)

        self.loss_sum += loss.item() * batch_size
        self.sample_count += batch_size
        self.correct += (predictions == labels).sum().item()
        self.true_positive += ((predictions == 1) & (labels == 1)).sum().item()
        self.true_negative += ((predictions == 0) & (labels == 0)).sum().item()
        self.false_positive += ((predictions == 1) & (labels == 0)).sum().item()
        self.false_negative += ((predictions == 0) & (labels == 1)).sum().item()
        self.labels.extend(labels.detach().cpu().tolist())
        self.probabilities.extend(probabilities.cpu().tolist())

    def compute(self):
        if self.sample_count == 0:
            raise RuntimeError("Cannot compute metrics for an empty data loader")

        positive_total = self.true_positive + self.false_negative
        negative_total = self.true_negative + self.false_positive
        auc = (
            roc_auc_score(self.labels, self.probabilities)
            if len(set(self.labels)) == 2
            else float("nan")
        )
        return EpochMetrics(
            loss=self.loss_sum / self.sample_count,
            accuracy=self.correct / self.sample_count,
            auc=auc,
            sensitivity=self.true_positive / positive_total if positive_total else 0.0,
            specificity=self.true_negative / negative_total if negative_total else 0.0,
        )


class ExperimentLogger:
    def __init__(self, config):
        self.config = config
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.csv"
        self.logger = self._configure_logger()
        self._write_json(self.output_dir / "config.json", config.serializable())

    def _configure_logger(self):
        logger = logging.getLogger(f"isr.training.{id(self)}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)

        file_handler = logging.FileHandler(self.output_dir / "training.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger

    @staticmethod
    def _write_json(path, content):
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(content, file, indent=2, ensure_ascii=False)
        temporary.replace(path)

    def append_metrics(self, epoch, training, validation):
        row = {"epoch": epoch}
        row.update({f"train_{key}": value for key, value in asdict(training).items()})
        row.update({f"validation_{key}": value for key, value in asdict(validation).items()})

        write_header = not self.metrics_path.exists()
        with self.metrics_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def log_epoch(self, epoch, total_epochs, training, validation, elapsed, best_auc):
        self.logger.info(
            "Epoch %d/%d | %.1fs | "
            "train loss %.5f, acc %.4f, AUC %.4f | "
            "validation loss %.5f, acc %.4f, AUC %.4f, sen %.4f, spe %.4f | best AUC %.4f",
            epoch,
            total_epochs,
            elapsed,
            training.loss,
            training.accuracy,
            training.auc,
            validation.loss,
            validation.accuracy,
            validation.auc,
            validation.sensitivity,
            validation.specificity,
            best_auc,
        )

    def write_summary(self, summary):
        self._write_json(self.output_dir / "training_summary.json", summary)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a frame-level model for 1-year ISR prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", type=Path, required=True, help="JSON with train/test lists")
    parser.add_argument("--modality", choices=tuple(MODALITY_DEFAULTS), default="pre_pci")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--box-weight", type=float, default=3.0)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--early-stopping", type=int, default=0)
    return parser.parse_args()


def build_config(args):
    defaults = MODALITY_DEFAULTS[args.modality]
    config = TrainingConfig(
        data_path=args.data,
        modality=args.modality,
        output_dir=args.output_dir or Path("runs") / args.modality,
        epochs=args.epochs if args.epochs is not None else defaults["epochs"],
        batch_size=args.batch_size if args.batch_size is not None else defaults["batch_size"],
        learning_rate=args.learning_rate if args.learning_rate is not None else defaults["learning_rate"],
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        box_weight=args.box_weight,
        image_size=args.image_size,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        resume=args.resume,
        save_every=args.save_every,
        early_stopping=args.early_stopping,
    )
    config.validate()
    return config


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_epoch(model, data_loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    metrics = MetricAccumulator()
    gradient_context = torch.enable_grad() if training else torch.inference_mode()

    with gradient_context:
        for images, labels in data_loader:
            images = images.float().to(device, non_blocking=True)
            labels = labels.long().to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            metrics.update(logits, labels, loss, labels.shape[0])

    return metrics.compute()


def _read_training_checkpoint(path, device):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def resume_training(model, optimizer, checkpoint_path, device):
    checkpoint = _read_training_checkpoint(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1
    best_auc = float(checkpoint.get("best_auc", float("-inf")))
    best_epoch = int(checkpoint.get("best_epoch", 0))
    return start_epoch, best_auc, best_epoch


def atomic_torch_save(content, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def save_checkpoint(model, optimizer, epoch, best_auc, best_epoch, config, path):
    atomic_torch_save(
        {
            "epoch": epoch,
            "best_auc": best_auc,
            "best_epoch": best_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config.serializable(),
        },
        path,
    )


def fit(config):
    device = resolve_device(config.device)
    seed_everything(config.seed)
    experiment = ExperimentLogger(config)

    train_loader, validation_loader = create_dataloaders(
        config.data_path,
        config.modality,
        batch_size=config.batch_size,
        image_size=config.image_size,
        box_weight=config.box_weight,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )
    experiment.logger.info(
        "Loaded %d training frames and %d validation frames",
        len(train_loader.dataset),
        len(validation_loader.dataset),
    )

    model = ISRModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )

    start_epoch = 1
    best_auc = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    if config.resume:
        start_epoch, best_auc, best_epoch = resume_training(
            model, optimizer, config.resume, device
        )
        experiment.logger.info("Resumed from %s at epoch %d", config.resume, start_epoch)

    for epoch in range(start_epoch, config.epochs + 1):
        started = time.perf_counter()
        training = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        validation = run_epoch(model, validation_loader, criterion, device)
        elapsed = time.perf_counter() - started

        improved = np.isfinite(validation.auc) and validation.auc > best_auc
        if improved:
            best_auc = float(validation.auc)
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(model.state_dict(), config.output_dir / "best.pth")
        else:
            epochs_without_improvement += 1

        save_checkpoint(
            model,
            optimizer,
            epoch,
            best_auc,
            best_epoch,
            config,
            config.output_dir / "last.pth",
        )
        if config.save_every and epoch % config.save_every == 0:
            save_checkpoint(
                model,
                optimizer,
                epoch,
                best_auc,
                best_epoch,
                config,
                config.output_dir / f"checkpoint_epoch_{epoch:04d}.pth",
            )

        experiment.append_metrics(epoch, training, validation)
        experiment.log_epoch(epoch, config.epochs, training, validation, elapsed, best_auc)

        if config.early_stopping and epochs_without_improvement >= config.early_stopping:
            experiment.logger.info("Early stopping after %d epochs", epoch)
            break

    summary = {
        "modality": config.modality,
        "best_epoch": best_epoch,
        "best_validation_auc": best_auc,
        "last_epoch": epoch,
        "training_frames": len(train_loader.dataset),
        "validation_frames": len(validation_loader.dataset),
        "best_weights": str(config.output_dir / "best.pth"),
        "last_checkpoint": str(config.output_dir / "last.pth"),
    }
    experiment.write_summary(summary)
    experiment.logger.info("Training finished: %s", summary)


def main():
    config = build_config(parse_args())
    fit(config)


if __name__ == "__main__":
    main()
