#!/usr/bin/env python3
"""Download the heavy Supertonic v1 Core ML artifacts from Hugging Face.

The Core ML packages and source ONNX models are hosted on Hugging Face to keep
this GitHub repository lightweight and outside of GitHub LFS quotas. This
script reads `manifest.json` to know which files live on Hugging Face and
downloads them into the same relative paths expected by the rest of the
project.

Each downloaded file is verified against the SHA-256 hash recorded in
`manifest.json`. Files already present with the correct hash are skipped, so
the script is safe to re-run.

Usage:

    pip install -U huggingface_hub
    python scripts/download_models.py

Options:

    --repo-id ID    Override the Hugging Face repo (default:
                    eborges78/supertonic-v1-coreml).
    --revision REV  Pull a specific revision (branch, tag, or commit). Default
                    is `main`.
    --no-verify     Skip SHA-256 verification (not recommended).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


DEFAULT_REPO_ID = "eborges78/supertonic-v1-coreml"

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "manifest.json"

# Manifest entry paths matching any of these prefixes are fetched from
# Hugging Face instead of being expected on disk from the git checkout.
HF_PATH_PREFIXES: tuple[str, ...] = (
    "models/supertonic-v1/coreml/",
    "resources/supertonic-v1/onnx/duration_predictor.onnx",
    "resources/supertonic-v1/onnx/text_encoder.onnx",
    "resources/supertonic-v1/onnx/vector_estimator.onnx",
    "resources/supertonic-v1/onnx/vocoder.onnx",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip SHA-256 verification (default: verify every downloaded file)",
    )
    return parser.parse_args()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_hf_path(path: str) -> bool:
    return any(path.startswith(prefix) or path == prefix for prefix in HF_PATH_PREFIXES)


def main() -> int:
    args = parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "huggingface_hub is not installed. Install it with:\n"
            "    pip install -U huggingface_hub",
            file=sys.stderr,
        )
        return 1

    if not MANIFEST.exists():
        print(f"missing manifest: {MANIFEST}", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST.read_text())
    targets = [entry for entry in manifest["files"] if is_hf_path(entry["path"])]

    if not targets:
        print("Nothing to download (no HF-hosted files in manifest).")
        return 0

    print(f"Fetching {len(targets)} files from {args.repo_id} @ {args.revision}")
    print(f"Local target: {REPO_ROOT}")

    for entry in targets:
        rel = entry["path"]
        expected = entry["sha256"]
        local_path = REPO_ROOT / rel

        if local_path.exists():
            if args.no_verify:
                print(f"  [skip] {rel} (already on disk)")
                continue
            actual = sha256_of(local_path)
            if actual == expected:
                print(f"  [ok]   {rel}")
                continue
            print(f"  [stale] {rel} — local hash differs, re-downloading")

        print(f"  [pull] {rel}")
        downloaded = hf_hub_download(
            repo_id=args.repo_id,
            filename=rel,
            revision=args.revision,
            local_dir=str(REPO_ROOT),
        )

        if not args.no_verify:
            actual = sha256_of(Path(downloaded))
            if actual != expected:
                print(
                    f"  ! hash mismatch for {rel}: got {actual}, expected {expected}",
                    file=sys.stderr,
                )
                return 2

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
