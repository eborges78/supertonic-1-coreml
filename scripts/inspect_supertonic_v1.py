#!/usr/bin/env python3
"""Inspect the local Supertonic v1 ONNX artifacts.

This script keeps its required dependencies minimal: `onnxruntime` and `numpy`
are enough to inspect inputs, outputs, and shapes. If the optional `onnx`
package is installed, it also reports opset imports and an operator histogram.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import onnxruntime as ort


MODEL_FILES = [
    "duration_predictor.onnx",
    "text_encoder.onnx",
    "vector_estimator.onnx",
    "vocoder.onnx",
]


def shape_to_json(shape: list[Any]) -> list[Any]:
    return [int(v) if isinstance(v, int) else str(v) for v in shape]


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_with_ort(path: Path) -> dict[str, Any]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return {
        "inputs": [
            {"name": i.name, "type": i.type, "shape": shape_to_json(i.shape)}
            for i in session.get_inputs()
        ],
        "outputs": [
            {"name": o.name, "type": o.type, "shape": shape_to_json(o.shape)}
            for o in session.get_outputs()
        ],
        "providers": session.get_providers(),
    }


def inspect_with_onnx(path: Path) -> dict[str, Any] | None:
    try:
        import onnx  # type: ignore
    except ImportError:
        return None

    model = onnx.load(str(path), load_external_data=False)
    ops = Counter(node.op_type for node in model.graph.node)
    return {
        "ir_version": model.ir_version,
        "opset_imports": [
            {"domain": item.domain or "ai.onnx", "version": item.version}
            for item in model.opset_import
        ],
        "node_count": len(model.graph.node),
        "operator_histogram": dict(sorted(ops.items())),
    }


def inspect_model(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }
    result.update(inspect_with_ort(path))
    onnx_result = inspect_with_onnx(path)
    if onnx_result is not None:
        result.update(onnx_result)
    else:
        result["onnx_package_available"] = False
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("resources/supertonic-v1/onnx"),
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON only")
    args = parser.parse_args()

    models_dir = args.models_dir.expanduser().resolve()
    report = {
        "models_dir": str(models_dir),
        "models": {
            name: inspect_model(models_dir / name)
            for name in MODEL_FILES
        },
    }

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    print(f"models_dir: {models_dir}")
    for name, model in report["models"].items():
        print(f"\n== {name}")
        print(f"bytes: {model['bytes']}")
        print(f"sha256: {model['sha256']}")
        for input_info in model["inputs"]:
            print(
                "input:",
                input_info["name"],
                input_info["type"],
                input_info["shape"],
            )
        for output_info in model["outputs"]:
            print(
                "output:",
                output_info["name"],
                output_info["type"],
                output_info["shape"],
            )
        if "opset_imports" in model:
            print("opsets:", model["opset_imports"])
            print("nodes:", model["node_count"])
            print("ops:", model["operator_histogram"])
        else:
            print("ops: install optional package `onnx` for operator histogram")


if __name__ == "__main__":
    main()
