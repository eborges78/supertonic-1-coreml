# Runtime Contract

This document describes the tensors that app code must build around the four
Core ML packages.

## Fixed Limits

```text
max_text_len=300
max_seconds=20
latent_length=288
sample_rate=44100
```

All runtime inputs are fixed-shape. Shorter text or audio latents must be padded
and paired with masks.

## External Text Embeddings

`duration_predictor_mlprogram.mlpackage` and
`text_encoder_mlprogram.mlpackage` do not accept `text_ids` directly. The token
embedding lookup has been externalized so app code must build `text_embed`.

Embedding files:

```text
resources/supertonic-v1/embeddings/text_embed_dp.fp16.bin
resources/supertonic-v1/embeddings/text_embed_dp.f32.bin
resources/supertonic-v1/embeddings/text_embed_dp.npy
resources/supertonic-v1/embeddings/text_embed_te.fp16.bin
resources/supertonic-v1/embeddings/text_embed_te.f32.bin
resources/supertonic-v1/embeddings/text_embed_te.npy
resources/supertonic-v1/embeddings/TEXT_EMBEDDINGS.json
```

Shapes:

```text
text_embed_dp: [82, 64]
text_embed_te: [82, 256]
```

Layout:

```text
row-major [vocab_size, embedding_dim]
```

Runtime build:

1. Convert normalized text to token ids using `unicode_indexer.bin`.
2. For every valid token id, copy the matching row from the embedding table.
3. Build the Core ML input tensor as `[1, embedding_dim, 300]`.
4. Zero-fill all padded positions.
5. Build `text_mask` as `[1, 1, 300]` with `1` for valid token positions and
   `0` for padding.

Input mapping:

```text
duration_predictor:
  text_embed = text_embed_dp rows, transposed/padded to [1, 64, 300]

text_encoder:
  text_embed = text_embed_te rows, transposed/padded to [1, 256, 300]
```

## Duration Output

`duration_predictor` returns:

```text
duration: [1]
```

This is a scalar total duration in seconds for the utterance. This matches the
source ONNX model; it is not a Core ML conversion change.

Use it to compute the valid latent length:

```text
latent_len = ceil(duration_seconds * sample_rate / (base_chunk_size * chunk_compress_factor))
```

With the bundled `tts.json`, `base_chunk_size * chunk_compress_factor` is
`3072`, so:

```text
latent_len = ceil(duration_seconds * 44100 / 3072)
```

Clamp or split so `latent_len <= 288`, then pad `noisy_latent` and
`latent_mask` to the fixed Core ML shape:

```text
noisy_latent: [1, 144, 288]
latent_mask: [1, 1, 288]
```

