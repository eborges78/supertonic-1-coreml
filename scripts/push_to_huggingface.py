#!/usr/bin/env python3
"""Push the heavy Supertonic v1 Core ML artifacts to a Hugging Face model repo.

This script is intended to be run once (or whenever the artifacts change) by
the repository maintainer. End users do not need to run it; they fetch the
artifacts via `scripts/download_models.py`.

Prerequisites:

    pip install -U huggingface_hub
    huggingface-cli login    # paste a write token from
                             # https://huggingface.co/settings/tokens

Then:

    python scripts/push_to_huggingface.py
    # or to first inspect what would be uploaded:
    python scripts/push_to_huggingface.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


DEFAULT_REPO_ID = "eborges78/supertonic-v1-coreml"

REPO_ROOT = Path(__file__).resolve().parents[1]

# Paths relative to the repo root that will be uploaded to Hugging Face.
# Directories are uploaded recursively. Order is informational only.
HEAVY_PATHS: list[str] = [
    "models/supertonic-v1/coreml",
    "resources/supertonic-v1/onnx/duration_predictor.onnx",
    "resources/supertonic-v1/onnx/text_encoder.onnx",
    "resources/supertonic-v1/onnx/vector_estimator.onnx",
    "resources/supertonic-v1/onnx/vocoder.onnx",
]

MODEL_CARD = REPO_ROOT / "huggingface" / "README.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face model repo id (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the HF repo as private if it does not exist yet",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List what would be uploaded without uploading",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        print(
            "huggingface_hub is not installed. Run:\n"
            "    pip install -U huggingface_hub\n"
            "    huggingface-cli login",
            file=sys.stderr,
        )
        return 1

    api = HfApi()

    print(f"Ensuring repo exists: {args.repo_id} (private={args.private})")
    if not args.dry_run:
        create_repo(
            args.repo_id,
            repo_type="model",
            exist_ok=True,
            private=args.private,
        )

    if MODEL_CARD.exists():
        print(f"Uploading model card: {MODEL_CARD.relative_to(REPO_ROOT)} -> README.md")
        if not args.dry_run:
            api.upload_file(
                path_or_fileobj=str(MODEL_CARD),
                path_in_repo="README.md",
                repo_id=args.repo_id,
                repo_type="model",
                commit_message="Update model card",
            )
    else:
        print(f"  ! missing model card at {MODEL_CARD}", file=sys.stderr)

    for rel in HEAVY_PATHS:
        src = REPO_ROOT / rel
        if not src.exists():
            print(f"  ! missing local path: {rel}", file=sys.stderr)
            continue

        print(f"Uploading: {rel}")
        if args.dry_run:
            continue

        if src.is_dir():
            api.upload_folder(
                folder_path=str(src),
                path_in_repo=rel,
                repo_id=args.repo_id,
                repo_type="model",
                commit_message=f"Upload {rel}",
            )
        else:
            api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=rel,
                repo_id=args.repo_id,
                repo_type="model",
                commit_message=f"Upload {rel}",
            )

    print(f"\nDone. Visit: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
