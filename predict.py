import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch

from dataset import preprocess_frame, read_samples
from model import load_model


FRAME_STRATEGIES = {
    "all": None,
    "middle5": 5,
    "middle10": 10,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict 1-year in-stent restenosis from pre-PCI and post-PCI angiographic frames."
    )
    parser.add_argument("--samples", type=Path, default=Path("samples/samples.csv"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--box-weight", type=float, default=3.0)
    parser.add_argument("--frame-sampling", choices=tuple(FRAME_STRATEGIES), default="all")
    return parser.parse_args()


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def middle_frames(frames, count):
    if len(frames) <= count:
        return list(frames)
    start = (len(frames) - count) // 2
    return list(frames[start:start + count])


def select_frames(frames, strategy):
    """Select central frames within each projection, preserving sequence order."""
    count = FRAME_STRATEGIES[strategy]
    if count is None:
        return list(frames)

    sequences = defaultdict(list)
    for frame in frames:
        sequences[frame.sequence_id or frame.sample_id].append(frame)

    selected = []
    for sequence_frames in sequences.values():
        selected.extend(middle_frames(sequence_frames, count))
    return selected


def predict_sample(model, frames, device, batch_size, box_weight):
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(frames), batch_size):
            batch_frames = frames[start:start + batch_size]
            images = torch.stack(
                [preprocess_frame(frame, box_weight=box_weight) for frame in batch_frames]
            ).to(device)
            logits = model(images)
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    return sum(probabilities) / len(probabilities)


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    device = resolve_device(args.device)
    samples = read_samples(args.samples)
    models = {}

    results = []
    for (modality, sample_id), frames in sorted(samples.items()):
        if modality not in models:
            models[modality] = load_model(
                args.weights_dir / f"{modality}.pth", device=device
            )

        selected_frames = select_frames(frames, args.frame_sampling)
        probability = predict_sample(
            models[modality], selected_frames, device, args.batch_size, args.box_weight
        )
        results.append({
            "sample_id": sample_id,
            "modality": modality,
            "frame_sampling": args.frame_sampling,
            "num_frames": len(selected_frames),
            "isr_probability": f"{probability:.6f}",
        })
        print(f"{modality:8s}  {sample_id:12s}  ISR probability: {probability:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved {len(results)} lesion-level predictions to {args.output}")


if __name__ == "__main__":
    main()
