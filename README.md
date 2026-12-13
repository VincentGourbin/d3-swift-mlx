# d3.1-nano MLX Swift

[![Model: d3.1-nano](https://img.shields.io/badge/🤗_model-vllm--sr%2Fd3.1--nano-yellow)](https://huggingface.co/vllm-sr/d3.1-nano) [![MLX Swift](https://img.shields.io/badge/MLX_Swift-0.31.6..<0.34-orange)](https://github.com/ml-explore/mlx-swift) [![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE) [![Buy Me a Coffee](https://img.shields.io/badge/Buy_me_a_coffee-fluxforgestudio-FFDD00?logo=buymeacoffee&logoColor=black)](https://www.buymeacoffee.com/fluxforgestudio)

Typed decisions with a probability for every answer, from
[d3.1-nano](https://huggingface.co/vllm-sr/d3.1-nano) (vLLM Semantic Router, Apache-2.0) on Apple Silicon,
**100 % Swift and in-process** with [MLX Swift](https://github.com/ml-explore/mlx-swift). The same engine runs
five more d3 packages, from 0.8B to 9B: d3-edge, d3-lite, d3-nano, d3-mini and d3-flash (`--package`).

Give d3.1-nano a state (text or JSON, optionally with images and videos) and the questions you need answered:
pick one of several options, say yes or no, or rate on a scale. It answers them all in one call and returns a
probability for every option, without generating text. Under the hood: a Qwen3.5-2B text tower (Gated DeltaNet
and gated attention), a 0.33 B vision tower and a 255-way readout. The state is encoded once; every question
block then reads it.

Upstream ships a Python runtime on transformers, which has no Apple GPU backend: on a Mac it runs on the CPU
(17 s for the README's text request on an M3 Max). This port answers the same request in 0.13 s on the GPU once
warm (the first request of a process takes a few seconds more while the kernels compile), with the same answers.

| Documentation | |
|---|---|
| [Command line](docs/CLI.md) | every `d3` command and option, environment variables, the HTTP server |
| [Swift API](docs/API.md) | `D3Engine`, `SystemOneRequest`, answers, reference profiles |
| [Benchmarks](docs/Benchmarks.md) | protocol and results per reference profile, parity with the upstream runtime |
| [Weights](docs/Weights.md) | download, pinned revision and SHA-256, licences |
| [Engineering knowledge base](docs/knowledge/index.md) | decisions, verified pitfalls, measurement log (OKF, in French) |
| [Changelog](CHANGELOG.md) | what changed, version by version |

## Status

| Part | Status |
|---|---|
| Configuration, weights (`d3 info`, `d3 download`) | ✅ pinned revision, SHA-256; sharded checkpoints |
| Other packages: d3-edge, d3-lite, d3-nano, d3-mini, d3-flash (`noncausal_full_attention`) | ✅ each against its own Python runtime, float32: text within 6·10⁻⁶, images within 6·10⁻⁵, the same video frames within 4·10⁻⁴, a clip through AVFoundation within 2·10⁻²; errors, usage and model name identical; bf16 within 0.015, int8 within 0.04 of the float32 reference, same top answers |
| 4 bits on d3-edge, d3-lite, d3-nano | ⛔ changes a top answer against the float32 reference: the CLI refuses those profiles |
| Prompt, questions, answers, JSON | ✅ byte-identical to the upstream Python on 96 prompts, 26 JSON values, answers and errors |
| Tokenizer | ✅ same ids and state-block sizes as transformers on 96 prompts (Unicode, emoji, literal special tokens) |
| Text tower, readout | ✅ float32 parity per layer: relative error ≤ 3·10⁻⁶ over 24 layers, logits within 1.2·10⁻⁵ |
| Images | ✅ pixels within 2 levels on 0.02 % of values; float32 probabilities within 8·10⁻⁷; PNG (palette, grey, alpha, 16-bit), WebP and CMYK JPEG decoded as PIL does (exact, CMYK ±1), JPEG within 0.5 level on average |
| Videos (AVFoundation) | ✅ same frames, timestamps and orientation (rotation metadata applied, as OpenCV does); probabilities within 2·10⁻⁵ on the same frames, 4·10⁻³ through AVFoundation decoding. MP4 / QuickTime only |
| Assets, refusals, invalid questions, permutation averaging | ✅ 9 edge-case requests identical to upstream (errors byte for byte) |
| bf16 / int8 / int4 end to end | ✅ same top answer on every README question; max \|Δp\| vs torch bf16: 0.006 / 0.003 / 0.045 |
| `d3 serve` (upstream HTTP contract, loopback only) | ✅ health, models, 404/405/307/401/422, chunked bodies |
| Reference profiles `{4,8,16}bit-{fast,lean}` | ✅ measured, see [Benchmarks](docs/Benchmarks.md) |
| Prequantized packs (8 and 4 bits, [VincentGOURBIN/d3-mlx-packs](https://huggingface.co/VincentGOURBIN/d3-mlx-packs), private for now) | ✅ 9 packs, every tensor identical to quantizing at load, same answers; downloaded into an empty directory and run alone (d3-edge int8, d3.1-nano int4). Download 40 to 60 % smaller; memory unchanged |
| Box and track questions, images inside questions | ⛔ not in d3.1-nano (refused per question, as upstream) |
| d3 (27B), d3-turbo, d3-ultra | ⛔ not ported (d3-turbo / d3-ultra features are refused at load); only the catalogue packages are verified |
| iOS | 🔜 `D3Core` builds for iOS; not yet run on a device |
| Test app | 🔜 |

## Getting started

Requirements: macOS 15+, Xcode 27+ (Swift tools 6.4), Apple Silicon, 4.5 GB of disk for the weights. In bf16 the
MLX peak is 4.8 GB for a text request and 5.7 GB with a video; `4bit-lean`: 2.2 / 3.4 GB.

```bash
Scripts/check-build.sh                     # xcodebuild Release (not `swift build`: MLX's metallib)
D3=.xcodebuild/Build/Products/Release/d3
$D3 download                               # 4.4 GB, resumable, SHA-256 checked
$D3 ask --state "The order arrived damaged yesterday. The customer has a receipt." \
  --question 'route={"type":"choice","instructions":"Which team?","criteria":{"returns":"Refunds and replacements","billing":"Payments"}}' \
  --question 'receipt={"type":"noul","instructions":"Does the customer have a receipt?"}'
$D3 ask --state "The customer attached the receipt." --image receipt.png \
  --question 'paid={"type":"choice","criteria":{"card":null,"cash":null}}'
$D3 serve --port 8000                      # POST /v1/systemone on 127.0.0.1
```

Weights live in `$D3_MODELS_DIR/vllm-sr/<package>` (default `~/Library/Caches/models`). Another package:
`$D3 packages`, then `$D3 download --package d3-lite` and `$D3 ask --package d3-lite ...`
([Weights](docs/Weights.md) lists sizes and revisions). A prequantized pack instead of the bf16 checkpoint:
`$D3 download --package d3.1-nano --pack 4` (1.7 GB instead of 4.4 GB), then any `4bit-*` profile loads it.

From Swift:

```swift
import D3Core

let engine = try await D3Engine.load()     // or D3Engine.Options(profile: .named("8bit-fast")!)
let response = try await engine.systemOne(SystemOneRequest(
    state: "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.",
    questions: [
        "route": ["type": "choice", "instructions": "Which team should handle this request?",
                  "criteria": ["returns": "Refunds, replacements and damaged deliveries",
                               "billing": "Payments, invoices and charges"]],
        "urgency": ["type": "score", "instructions": "How urgent is this request?",
                    "criteria": ["Routine", "Soon", "Today"]],
    ],
    images: [MediaSource("receipt.png")]))
```

## Parity and tests

`Scripts/check-tests.sh [Suite]` (swift-testing, one test at a time: a known deadlock in mlx-swift). Tiers:
weight-free (fixtures generated from the upstream Python by `Scripts/reference/make_fixtures.py`, always green),
real weights (`Real*` suites, gated on `D3_MODELS_DIR`) and parity (also gated on `D3_PARITY_DIR`, the dumps of
`Scripts/reference/dump_*.py` and `readme_requests.py` from the upstream runtime on the same machine).

```bash
D3_MODELS_DIR=~/Library/Caches/models D3_PARITY_DIR=~/Library/Caches/models/parity/d3 Scripts/check-tests.sh
```

## Differences from upstream

- Videos are decoded with AVFoundation: MP4 and QuickTime (H.264, HEVC, ...); not WebM, Matroska or MPEG-4 Part 2
  (the package's own `example-video.mp4` is MPEG-4 Part 2). Frames given as images are read exactly.
- Images are decoded with ImageIO: JPEG pixels differ from libjpeg's by 0.5 level on average (up to 9 on edges);
  PNG and WebP are exact.
- `d3 serve` binds to 127.0.0.1 only.
- `int8` / `int4` quantize the text tower at load; upstream has no quantized variant.
- The `noncausal_full_attention` packages compute the image and video features once per request and share them
  across the questions' rows (upstream re-encodes them for every question); the answers are the same.
- d3.1-nano's runtime raises `AttributeError` on a Box question next to a question that is not an object; the port
  answers each question instead.

## Licence

Code: MIT (see [LICENSE](LICENSE)). The model and the upstream runtime this port follows: Apache-2.0, vLLM
Semantic Router Team; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
