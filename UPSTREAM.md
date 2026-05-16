# Upstream Provenance

This repository is a Core ML focused derivative of the original Supertonic v1
English release.

## Upstream Sources

- Hugging Face model: `Supertone/supertonic`
- GitHub project: `supertone-inc/supertonic`
- Core ML conversion reference: `Nooder/supertonic-2-coreml`

## License Summary

- Repository scripts/docs/sample code: MIT, see `LICENSE`.
- Adapted conversion code from `Nooder/supertonic-2-coreml`: MIT.
- Supertonic model weights and voice styles: OpenRAIL-M, inherited from the
  upstream model. Redistribution must preserve the upstream model license and
  use restrictions.

This file is not legal advice. Before publishing binaries or model weights,
review the upstream model card and license text.

## Source Snapshot

The source ONNX artifacts used to produce this export are a local snapshot of
the upstream `Supertone/supertonic` Hugging Face release. The exact local path
on the conversion machine is intentionally omitted; refer to `manifest.json`
and `SHA256SUMS` for the file hashes that pin the snapshot.

Core ML export configuration:

```text
max_text_len=300
max_seconds=20
latent_length=288
minimum_deployment_target=iOS16
format=mlprogram
```

## Conversion Tooling

The conversion flow follows the public `Nooder/supertonic-2-coreml` approach:

1. Fix ONNX input shapes.
2. Apply ONNX graph rewrites for Core ML compatibility.
3. Convert fixed ONNX to Torch with `onnx2torch`.
4. Trace with TorchScript.
5. Convert to Core ML ML Program using `coremltools`.

Tool versions used in this snapshot are pinned in `requirements.txt`.

## Source Model Hashes

The source ONNX hashes are recorded in `manifest.json` and `SHA256SUMS`.
