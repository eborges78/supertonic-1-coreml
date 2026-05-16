#!/usr/bin/env python3
"""Generate manifest.json and SHA256SUMS for the repository payload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


EXCLUDED_PARTS = {
    ".git",
    ".venv",
    ".venv-coreml",
    ".coremltmp",
    "__pycache__",
    "outputs",
    ".build",
    ".swiftpm",
    "test-artifacts",
    "DerivedData",
}

EXCLUDED_NAMES = {
    "manifest.json",
    "SHA256SUMS",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def should_include(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if path.name in EXCLUDED_NAMES:
        return False
    return not any(part in EXCLUDED_PARTS for part in rel.parts)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    root = repo_root()
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and should_include(path, root)
    )

    entries = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        entries.append({
            "path": rel,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })

    manifest = {
        "name": "supertonic-v1-coreml",
        "format": "coreml-mlprogram",
        "configuration": {
            "max_text_len": 300,
            "max_seconds": 20,
            "latent_length": 288,
            "minimum_deployment_target": "iOS16",
        },
        "files": entries,
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / "SHA256SUMS").write_text(
        "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in entries),
        encoding="utf-8",
    )
    print(f"Wrote manifest.json and SHA256SUMS for {len(entries)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
