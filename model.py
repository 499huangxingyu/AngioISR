import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the convolutional ISR prediction network."""

    in_channels: int = 1
    num_classes: int = 2
    feature_channels: tuple[int, ...] = (64, 64, 128, 128, 256, 256, 256)
    pooling_after_blocks: tuple[int, ...] = (1, 3)
    pooling_output_size: tuple[int, int] = (1, 1)

    def validate(self) -> None:
        if self.in_channels < 1:
            raise ValueError("in_channels must be positive")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if not self.feature_channels:
            raise ValueError("feature_channels cannot be empty")
        if any(channel < 1 for channel in self.feature_channels):
            raise ValueError("All feature channels must be positive")
        if len(self.pooling_output_size) != 2:
            raise ValueError("pooling_output_size must contain height and width")


class FeatureEncoder(nn.Sequential):
    """Convolutional feature extractor with batch normalization and pooling."""

    def __init__(self, config: ModelConfig):
        layers = []
        input_channels = config.in_channels
        last_block = len(config.feature_channels) - 1

        for index, output_channels in enumerate(config.feature_channels):
            layers.extend([
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=True,
                ),
                nn.BatchNorm2d(output_channels),
            ])

            if index != last_block:
                layers.append(nn.ReLU(inplace=True))
            if index in config.pooling_after_blocks:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

            input_channels = output_channels

        super().__init__(*layers)
        self.output_channels = input_channels


class ISRModel(nn.Module):
    """Frame-level ISR classifier with lesion-focused image inputs."""

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        self.config.validate()

        self.features = FeatureEncoder(self.config)
        self.avgpool = nn.AdaptiveAvgPool2d(self.config.pooling_output_size)
        self.classifier = nn.Linear(
            self.features.output_channels,
            self.config.num_classes,
        )
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            nn.init.zeros_(module.bias)

    def extract_features(self, images: Tensor) -> Tensor:
        """Extract spatial feature maps before global pooling."""
        if images.ndim != 4:
            raise ValueError(
                f"Expected input shaped (batch, channels, height, width), got {tuple(images.shape)}"
            )
        if images.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} input channel(s), got {images.shape[1]}"
            )
        return self.features(images)

    def pool_features(self, features: Tensor) -> Tensor:
        pooled = self.avgpool(features)
        return torch.flatten(pooled, start_dim=1)

    def classify_features(self, features: Tensor) -> Tensor:
        return self.classifier(self.pool_features(features))

    def forward(self, images: Tensor) -> Tensor:
        features = self.extract_features(images)
        return self.classify_features(features)

    @torch.inference_mode()
    def predict_proba(self, images: Tensor) -> Tensor:
        """Return class probabilities without changing the module's mode."""
        return torch.softmax(self.forward(images), dim=1)

    def count_parameters(self, trainable_only: bool = True) -> int:
        parameters = self.parameters()
        if trainable_only:
            parameters = (parameter for parameter in parameters if parameter.requires_grad)
        return sum(parameter.numel() for parameter in parameters)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.config.in_channels}, "
            f"num_classes={self.config.num_classes}, "
            f"feature_channels={self.config.feature_channels}"
        )


class CheckpointError(RuntimeError):
    pass


def _read_checkpoint(weight_path: Path) -> Mapping[str, Any]:
    if not weight_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weight_path}")

    try:
        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(weight_path, map_location="cpu")

    if not isinstance(checkpoint, Mapping):
        raise CheckpointError("The checkpoint does not contain a parameter mapping")

    for key in ("state_dict", "model_state_dict"):
        nested = checkpoint.get(key)
        if isinstance(nested, Mapping):
            return nested
    return checkpoint


def _normalize_parameter_name(name: str) -> str:
    """Normalize wrapper prefixes and the released checkpoint's classifier key spelling."""
    for prefix in ("module.", "model."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name.replace("classfier", "classifier")


def _normalize_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, Tensor]:
    state_dict = {}
    for name, value in checkpoint.items():
        if not isinstance(name, str) or not isinstance(value, Tensor):
            raise CheckpointError("Invalid parameter name or tensor in the checkpoint")
        state_dict[_normalize_parameter_name(name)] = value

    if not state_dict:
        raise CheckpointError("The checkpoint contains no model parameters")
    return state_dict


def load_model(
    weight_path: str | Path,
    device: str | torch.device,
    config: ModelConfig | None = None,
    strict: bool = True,
) -> ISRModel:
    """Build a model, restore its weights, move it to a device, and enable evaluation."""
    checkpoint = _read_checkpoint(Path(weight_path))
    state_dict = _normalize_state_dict(checkpoint)

    model = ISRModel(config=config)
    try:
        model.load_state_dict(state_dict, strict=strict)
    except RuntimeError as error:
        raise CheckpointError(f"Checkpoint is incompatible with ISRModel: {error}") from error

    model.to(device)
    model.eval()
    return model


def model_summary(model: ISRModel) -> dict[str, Any]:
    return {
        "model_type": model.__class__.__name__,
        "input_channels": model.config.in_channels,
        "number_of_classes": model.config.num_classes,
        "feature_channels": model.config.feature_channels,
        "trainable_parameters": model.count_parameters(trainable_only=True),
        "total_parameters": model.count_parameters(trainable_only=False),
        "device": str(next(model.parameters()).device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an ISR checkpoint with a forward pass")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--input-size", type=int, default=512)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.input_size < 32:
        raise ValueError("input-size must be at least 32")

    model = load_model(args.weights, args.device)
    images = torch.randn(
        1,
        model.config.in_channels,
        args.input_size,
        args.input_size,
        device=args.device,
    )

    with torch.inference_mode():
        logits = model(images)
        probabilities = model.predict_proba(images)

    print("Checkpoint loaded successfully")
    for key, value in model_summary(model).items():
        print(f"{key}: {value}")
    print(f"logits_shape: {tuple(logits.shape)}")
    print(f"probabilities: {probabilities.cpu().numpy().round(6).tolist()}")


if __name__ == "__main__":
    main()
