# Supertonic 1 Core ML

[![CI](https://github.com/eborges78/supertonic-1-coreml/actions/workflows/ci.yml/badge.svg)](https://github.com/eborges78/supertonic-1-coreml/actions/workflows/ci.yml)

Core ML ML Program exports of **Supertonic v1 English** for iOS and macOS,
packaged with the conversion scripts, runtime resources, smoke tests, and a
minimal Swift integration reference.

## Why This Matters

Most public Core ML work on Supertonic targets the v2 multilingual model. v1
was the original English-only release: the same parameter budget concentrated
on a single language, which can produce noticeably more natural English speech
than a multilingual model of similar size. This repository makes that v1
pipeline practical on Apple platforms by:

- shipping the four stages as fixed-shape Core ML ML Program packages
- externalizing the text token embeddings so the model graph stays Core ML
  friendly
- documenting the exact runtime contract apps need to drive the four stages
  from Swift (`docs/runtime-contract.md`)

## Who This Is For

- iOS or macOS engineers who want a fully offline, on-device English TTS path
- People comparing on-device TTS options (Core ML vs ONNXRuntime vs Foundation
  Models) and looking for a baseline implementation
- Anyone exploring or extending Supertone's Supertonic models on Apple silicon

It is **not** a polished SDK or a finished app. It is a reproducible reference:
weights, scripts, contract, and a single Swift pipeline file.

## Origin

This work was produced during the development of **VocaRead**, an iOS app that
turns EPUB and PDF books into offline audiobooks with on-device voices. The
Core ML export, scripts, and runtime contract are released here as a standalone
reference so other developers do not have to redo the conversion.

- VocaRead website: <https://www.vocaread.com>
- VocaRead on the App Store: <https://apps.apple.com/us/app/vocaread/id6757822401>

The export follows the same broad approach as existing Supertonic 2 Core ML
work, but targets the v1 English model.

## Where The Weights Live

The heavy artifacts (Core ML packages and source ONNX models, ~400 MB total)
are hosted on Hugging Face to keep this GitHub repository lightweight and
clone-friendly:

- Hugging Face model repo: <https://huggingface.co/eborges78/supertonic-v1-coreml>

After cloning this repository, run:

```sh
pip install -U huggingface_hub
python scripts/download_models.py
```

The script reads `manifest.json`, fetches the missing artifacts from Hugging
Face into the expected paths under `models/` and `resources/`, and verifies
every file against its recorded SHA-256.

## What Is Included

Core ML packages (downloaded from Hugging Face):

- `duration_predictor_mlprogram.mlpackage`
- `text_encoder_mlprogram.mlpackage`
- `vector_estimator_mlprogram.mlpackage`
- `vocoder_mlprogram.mlpackage`

Runtime resources:

- v1 voice style files: `F1.bin` ... `M5.bin`
- `tts.json`
- `unicode_indexer.bin`
- externalized embedding tables for duration predictor and text encoder

Developer tooling:

- ONNX inspection script
- ONNX rewrite and Core ML conversion scripts
- Core ML smoke test
- manifest and checksum generator
- minimal Swift reference pipeline

## Repository Layout

```text
models/supertonic-v1/coreml/        Core ML .mlpackage artifacts
resources/supertonic-v1/onnx/       Source ONNX models and v1 config files
resources/supertonic-v1/embeddings/ Externalized text embedding tables
resources/supertonic-v1/voice_styles/
                                    Voice style .bin files
scripts/                            Conversion and packaging tools
tests/                              Python and Swift smoke tests
Sources/SupertonicV1CoreML/         Swift library (SwiftPM)
Package.swift                       Swift package manifest
docs/                               Runtime and publishing notes
manifest.json                       File inventory with hashes
SHA256SUMS                          Flat checksum list
.github/workflows/                  GitHub Actions CI
```

## Export Configuration

```text
format=mlprogram
minimum_deployment_target=iOS16
max_text_len=300
max_seconds=20
latent_length=288
sample_rate=44100
```

The export is intentionally fixed-shape. Text shorter than 300 tokens and
latents shorter than 288 frames must be padded and masked.

## Model Interface

```text
duration_predictor
  style_dp:   [1, 8, 16]
  text_mask:  [1, 1, 300]
  text_embed: [1, 64, 300]
  duration:   [1]

text_encoder
  style_ttl:  [1, 50, 256]
  text_mask:  [1, 1, 300]
  text_embed: [1, 256, 300]
  text_emb:   [1, 256, 300]

vector_estimator
  noisy_latent:    [1, 144, 288]
  text_emb:        [1, 256, 300]
  style_ttl:       [1, 50, 256]
  latent_mask:     [1, 1, 288]
  text_mask:       [1, 1, 300]
  current_step:    [1]
  total_step:      [1]
  denoised_latent: [1, 144, 288]

vocoder
  latent:  [1, 144, 288]
  wav_tts: [1, 884736]
```

Important: `duration_predictor` and `text_encoder` do **not** accept
`text_ids`. Their token embedding lookup was externalized. App code must build
the `text_embed` tensors from:

```text
resources/supertonic-v1/embeddings/text_embed_dp.*
resources/supertonic-v1/embeddings/text_embed_te.*
```

Read the complete contract before integrating:

```text
docs/runtime-contract.md
```

## Required Files For An App

Bundle these resources together:

- `models/supertonic-v1/coreml/*.mlpackage`
- `resources/supertonic-v1/onnx/tts.json`
- `resources/supertonic-v1/onnx/unicode_indexer.bin`
- `resources/supertonic-v1/embeddings/TEXT_EMBEDDINGS.json`
- `resources/supertonic-v1/embeddings/text_embed_dp.fp16.bin`
- `resources/supertonic-v1/embeddings/text_embed_te.fp16.bin`
- one or more files from `resources/supertonic-v1/voice_styles/`

The `.npy` and `.f32.bin` embedding files are included for tooling and
debugging. A Swift app can use the `.fp16.bin` files to keep resources smaller,
or the `.f32.bin` files for simpler loading.

## Minimal Swift Integration

The Swift code is shipped as a SwiftPM library:

```text
Sources/SupertonicV1CoreML/SupertonicV1CoreMLPipeline.swift
```

Add the package to your app:

```swift
.package(url: "https://github.com/eborges78/supertonic-1-coreml.git", branch: "main")
```

That source file shows how to:

- load the four Core ML packages
- parse v1 voice style `.bin` files
- run duration prediction
- run text encoding
- run iterative denoising
- run the vocoder

It is a compact reference pipeline, not a complete app UI.

## Python Tooling

Use Python 3.12 on macOS:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt huggingface_hub
```

Fetch the heavy artifacts from Hugging Face:

```sh
.venv/bin/python scripts/download_models.py
```

Run the smoke test:

```sh
.venv/bin/python tests/test_coreml_models.py
```

The smoke test loads all four Core ML packages and runs dummy predictions with
the expected fixed shapes. It validates packaging and model signatures; it does
not validate audio quality.

## Swift Tests

End-to-end Swift smoke tests live under `tests/SupertonicV1CoreMLTests/`. They
load the four Core ML packages on CPU, run a full synthesize pass against a
voice style, and write a `.wav` artifact to a temporary directory. Run them
with:

```sh
swift test
```

The Swift tests do not check audio quality either — they catch model load
failures, shape mismatches, and NaN/Inf samples. They are designed to run in
CI on a fresh macOS runner.

## Continuous Integration

GitHub Actions runs the Python smoke test and the Swift test suite on every
push and pull request. Generated `.wav` files from the Swift suite are
uploaded as a workflow artifact for manual listening. See
`.github/workflows/ci.yml`.

## Regenerating The Core ML Packages

```sh
.venv/bin/python scripts/convert_v1_mlprogram.py \
  --onnx-dir resources/supertonic-v1/onnx \
  --out-dir models/supertonic-v1/coreml \
  --fixed-onnx-dir outputs/fixed_onnx \
  --max-text-len 300 \
  --max-seconds 20 \
  --min-ios 16 \
  --rewrite-layernorm \
  --rewrite-erf \
  --rewrite-sin \
  --rewrite-prelu \
  --rewrite-split \
  --rewrite-clip \
  --external-embed \
  --simplify \
  --opset 14 \
  --rename-outputs
```

The conversion flow is:

1. Fix ONNX input shapes.
2. Rewrite unsupported or awkward ONNX ops.
3. Convert ONNX to Torch with `onnx2torch`.
4. Trace the Torch model.
5. Convert to Core ML ML Program with `coremltools`.

## Manifest And Checksums

Regenerate metadata after changing artifacts or docs:

```sh
.venv/bin/python scripts/generate_manifest.py
```

This updates:

- `manifest.json`
- `SHA256SUMS`

## Current Status

Completed:

- four v1 Core ML ML Program packages
- fixed-shape runtime resources
- externalized embedding tables
- smoke test for Core ML loading and prediction
- Swift reference pipeline

Still recommended before production use:

- numeric parity checks against the source ONNX pipeline
- real audio comparison with Supertonic v1 ONNXRuntime output
- device profiling on iPhone with Instruments/Core ML
- energy and thermal comparison against the CPU baseline

## Provenance

This repository is derived from:

- upstream model: `Supertone/supertonic`
- upstream project: `supertone-inc/supertonic`
- conversion approach and selected tooling adapted from `Nooder/supertonic-2-coreml`

See:

- `UPSTREAM.md`
- `NOTICE`
- `MODEL_LICENSE.md`

## License

- Scripts, docs, and sample integration code: MIT, see `LICENSE`.
- Supertonic model weights and voice styles: upstream OpenRAIL-M, see
  `MODEL_LICENSE.md`.

## Acknowledgements

- Supertone for releasing Supertonic v1 — upstream model:
  [`Supertone/supertonic`](https://huggingface.co/Supertone/supertonic) and
  upstream project: [`supertone-inc/supertonic`](https://github.com/supertone-inc/supertonic).
- [`Nooder/supertonic-2-coreml`](https://github.com/Nooder/supertonic-2-coreml)
  for the Supertonic v2 Core ML conversion approach, parts of which are
  adapted here for v1.

## Citing This Work

If this Core ML export helps your project or research, please cite both the
upstream model and this repository:

```bibtex
@misc{supertonic-v1-coreml,
  author       = {Emmanuel BORGES},
  title        = {Supertonic v1 Core ML: fixed-shape Core ML export of the
                  Supertonic v1 English TTS model for Apple platforms},
  year         = {2026},
  howpublished = {GitHub repository},
}
```

And the upstream model:

```bibtex
@misc{supertone-supertonic,
  author       = {Supertone, Inc.},
  title        = {Supertonic: on-device text-to-speech},
  howpublished = {\url{https://huggingface.co/Supertone/supertonic}},
}
```

