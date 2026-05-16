#!/usr/bin/env python3
"""Smoke test the Supertonic v1 Core ML packages.

This intentionally uses dummy tensors. It verifies that the packages load and
execute with the expected fixed shapes; it does not check audio quality.
"""

from __future__ import annotations

import os
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.models import MLModel


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "supertonic-v1" / "coreml"


def load_model(name: str) -> MLModel:
    path = MODEL_DIR / f"{name}_mlprogram.mlpackage"
    if not path.exists():
        raise FileNotFoundError(path)
    return MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)


def assert_output(outputs: dict, name: str, shape: tuple[int, ...]) -> None:
    if name not in outputs:
        raise AssertionError(f"missing output {name}; got {list(outputs)}")
    actual = tuple(outputs[name].shape)
    if actual != shape:
        raise AssertionError(f"{name} shape {actual}, expected {shape}")


def main() -> int:
    os.makedirs(ROOT / ".coremltmp", exist_ok=True)
    os.environ["TMPDIR"] = str((ROOT / ".coremltmp").resolve())

    duration_predictor = load_model("duration_predictor")
    text_encoder = load_model("text_encoder")
    vector_estimator = load_model("vector_estimator")
    vocoder = load_model("vocoder")

    dp_out = duration_predictor.predict({
        "style_dp": np.zeros((1, 8, 16), dtype=np.float32),
        "text_mask": np.ones((1, 1, 300), dtype=np.float32),
        "text_embed": np.zeros((1, 64, 300), dtype=np.float32),
    })
    assert_output(dp_out, "duration", (1,))
    print("duration_predictor ok", dp_out["duration"].shape)

    te_out = text_encoder.predict({
        "style_ttl": np.zeros((1, 50, 256), dtype=np.float32),
        "text_mask": np.ones((1, 1, 300), dtype=np.float32),
        "text_embed": np.zeros((1, 256, 300), dtype=np.float32),
    })
    assert_output(te_out, "text_emb", (1, 256, 300))
    print("text_encoder ok", te_out["text_emb"].shape)

    ve_out = vector_estimator.predict({
        "noisy_latent": np.zeros((1, 144, 288), dtype=np.float32),
        "text_emb": np.zeros((1, 256, 300), dtype=np.float32),
        "style_ttl": np.zeros((1, 50, 256), dtype=np.float32),
        "latent_mask": np.ones((1, 1, 288), dtype=np.float32),
        "text_mask": np.ones((1, 1, 300), dtype=np.float32),
        "current_step": np.array([0], dtype=np.float32),
        "total_step": np.array([5], dtype=np.float32),
    })
    assert_output(ve_out, "denoised_latent", (1, 144, 288))
    print("vector_estimator ok", ve_out["denoised_latent"].shape)

    voc_out = vocoder.predict({
        "latent": np.zeros((1, 144, 288), dtype=np.float32),
    })
    assert_output(voc_out, "wav_tts", (1, 884736))
    print("vocoder ok", voc_out["wav_tts"].shape)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
