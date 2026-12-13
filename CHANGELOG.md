# Changelog

## [Unreleased] — 0.1.0

First complete port of vllm-sr/d3.1-nano @ `2235850e` to MLX Swift, and of five more d3 packages.

- Packages: d3-edge, d3-lite, d3-nano, d3-mini and d3-flash (`noncausal_full_attention`: each question's whole
  prompt read in both directions, one row each), pinned in a generated catalogue (`D3Package`,
  `Scripts/reference/make_packages.py`); sharded checkpoints (`model.safetensors.index.json`); `--package` and
  `d3 packages` in the CLI; the response's `model` is the package's name. Each package matches its own Python
  runtime (`RealPackageParityTests`). Lowest recommended precision per package: 4 bits changes a top answer on
  d3-edge, d3-lite and d3-nano, so the CLI refuses their 4-bit profiles.
- d3-turbo / d3-ultra features (Box and track answers, images inside questions, header prompt layout,
  per-count temperature) are refused at load instead of being answered differently.
- `D3Core` builds for iOS (not yet run on a device).
- Prequantized packs (`D3PrequantizedPack`, format `d3-mlx-swift-prequantized-v1`): the text tower stored already
  in 8 or 4 bits with every file the engine reads, so a pack loads without the bf16 checkpoint and gives the same
  arrays as quantizing at load. Nine published in `VincentGOURBIN/d3-mlx-packs` (`D3Pack`, generated catalogue);
  `d3 download --pack`, `d3 export-pack`, `--no-pack`; an 8- or 4-bit profile uses a pack when present. The
  package catalogue now pins each package's `LICENSE` and `NOTICE`.

- System One API (`D3Engine`, `SystemOneRequest`): choice, Yes/No and score questions about a text or JSON state,
  with images, videos and asset references; per-question errors and refusals as upstream; permutation averaging.
- Text tower (Qwen3.5-2B, Gated DeltaNet + gated attention), vision tower, 255-code readout; state-once
  `prefix_bidir` plan with batched question passes.
- Media: ImageIO decoding, Pillow-exact antialiased bicubic resize, Qwen3-VL patches; AVFoundation video decoding
  with upstream's 2 fps sampling and timestamps.
- `d3` CLI: `info`, `download [--verify]` (pinned revision, SHA-256), `references`, `ask`, `serve` (upstream HTTP
  contract, loopback only, bearer key), `bench`.
- Reference profiles `{4,8,16}bit-{fast,lean}` and `-text` variants, measured (docs/Benchmarks.md).
- Tests: weight-free fixtures generated from the upstream Python; real-weight parity against the upstream runtime
  (float32 per layer, images, videos, edge cases, bf16/int8/int4 end to end, HTTP contract).
