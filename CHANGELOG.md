# Changelog

All notable changes to this repository are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project tries
to use [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-05-16

Initial public release.

### Added

- Four Supertonic v1 English Core ML ML Program packages (hosted on
  Hugging Face: `eborges78/supertonic-v1-coreml`):
  - `duration_predictor_mlprogram.mlpackage`
  - `text_encoder_mlprogram.mlpackage`
  - `vector_estimator_mlprogram.mlpackage`
  - `vocoder_mlprogram.mlpackage`
- `scripts/download_models.py` — fetches the heavy artifacts from
  Hugging Face and verifies them against `manifest.json`.
- `scripts/push_to_huggingface.py` — maintainer-side script that publishes
  the heavy artifacts to the Hugging Face model repo.
- `huggingface/README.md` — model card uploaded to the Hugging Face repo.
- Fixed-shape export targeting iOS 16 (`max_text_len=300`, `max_seconds=20`,
  `latent_length=288`, `sample_rate=44100`).
- Externalized text embedding tables (`text_embed_dp` and `text_embed_te`) in
  `.fp16.bin`, `.f32.bin`, and `.npy` form, with `TEXT_EMBEDDINGS.json`.
- v1 voice style files: `F1.bin` ... `M5.bin`, plus `tts.json` and
  `unicode_indexer.bin`.
- Python tooling: ONNX inspection, ONNX rewrites, Core ML conversion, manifest
  and checksum generator, Core ML smoke test.
- Minimal Swift reference pipeline
  (`swift/SupertonicV1CoreMLDemo/SupertonicV1CoreMLPipeline.swift`).
- Documentation: `README.md`, `docs/runtime-contract.md`,
  `docs/compatibility.md`, `docs/publishing.md`, `UPSTREAM.md`,
  `MODEL_LICENSE.md`, `NOTICE`.
- `manifest.json` and `SHA256SUMS` for the full payload.
