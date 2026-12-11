import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REPOSITORY_ID = "99xy/AngioISR"
WEIGHT_FILES = ("pre_pci.pth", "post_pci.pth")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download ISR model weights and anonymous demo samples from Hugging Face"
    )
    parser.add_argument("--repo-id", default=REPOSITORY_ID)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def download_assets(repo_id, output_dir):
    output_dir = output_dir.resolve()
    weights_dir = output_dir / "weights"
    samples_dir = output_dir / "samples"
    weights_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading model weights from https://huggingface.co/{repo_id}")
    snapshot_download(
        repo_id=repo_id,
        allow_patterns=list(WEIGHT_FILES),
        local_dir=weights_dir,
    )

    print(f"Downloading demo samples from https://huggingface.co/{repo_id}/tree/main/samples")
    snapshot_download(
        repo_id=repo_id,
        allow_patterns=["samples/*"],
        local_dir=output_dir,
    )

    expected = [weights_dir / filename for filename in WEIGHT_FILES]
    expected.append(samples_dir / "samples.csv")
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Download completed, but expected assets are missing: " + ", ".join(missing)
        )

    print("Assets are ready:")
    for path in expected:
        print(f"  {path}")


def main():
    args = parse_args()
    download_assets(args.repo_id, args.output_dir)


if __name__ == "__main__":
    main()
