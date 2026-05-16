# Compatibility Notes

## Format

The published artifacts are Core ML ML Program packages (`.mlpackage`).

Minimum deployment target used during conversion:

```text
iOS 16
```

## Fixed Shapes

This export is intentionally fixed-shape:

```text
max_text_len=300
max_seconds=20
latent_length=288
```

Runtime text and latent tensors must be padded to those sizes and paired with
masks. If an input sentence exceeds `max_text_len`, split it before inference.

## Compute Units

Use `MLComputeUnits.all` or `MLComputeUnits.cpuAndNeuralEngine` when profiling
on device, but treat Neural Engine placement as an optimization, not a
guarantee. Always compare latency, memory, and energy against the ONNXRuntime
CPU baseline on a real iPhone.

## First-Run Compilation

Bundling `.mlpackage` in an app can still require Xcode/Core ML compilation
into a device-ready form. For a no-wait playback path, prefer shipping compiled
app resources or doing any runtime preparation outside the play flow.
