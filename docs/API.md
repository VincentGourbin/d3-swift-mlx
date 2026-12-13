# Swift API

Add the package (once it is published on GitHub; until then, a local path) and depend on the `D3Core` product:

```swift
.package(url: "https://github.com/VincentGourbin/d3-swift-mlx", from: "0.1.0"),
// target: .product(name: "D3Core", package: "d3-swift-mlx")
```

Build the host with xcodebuild (MLX needs its `default.metallib`); macOS 15+ on Apple Silicon.

## Load once, ask many times

```swift
import D3Core

try await D3Weights.download()                       // once: 4.4 GB, SHA-256 checked
let engine = try await D3Engine.load()               // $D3_MODELS_DIR/vllm-sr/d3.1-nano, bf16

let response = try await engine.systemOne(SystemOneRequest(
    state: "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.",
    questions: [
        "route": ["type": "choice", "instructions": "Which team should handle this request?",
                  "criteria": ["returns": "Refunds, replacements and damaged deliveries",
                               "billing": "Payments, invoices and charges",
                               "technical": "Product setup and faults"]],
        "receipt": ["type": "noul", "instructions": "Does the customer have a receipt?"],
        "urgency": ["type": "score", "instructions": "How urgent is this request?",
                    "criteria": ["Routine", "Soon", "Today"]],
    ]))
print(PythonJSON.dumps(response))
// {"model": "d3.1-nano", "answers": {"route": {"type": "choice", "choice": "returns", "probabilities": {...},
//  "confidence": 0.976}, "receipt": {"type": "noul", "noul": 0.995}, "urgency": {"type": "score",
//  "score": 1.72, "probabilities": {...}, "confidence": 0.45, "legend": {...}}}, "usage": {"input_tokens": 219, "output_tokens": 0}}
```

Other packages: `D3Package.all` lists the ported ones (d3.1-nano, d3-edge, d3-lite, d3-nano, d3-mini, d3-flash),
each with its pinned files and `lowestBits` (the fewest bits that kept every top answer on the test requests: 8
for d3-edge, d3-lite and d3-nano, 4 for the others; the CLI enforces it, `D3Engine.load` does not). The response's `model` is the package's name.

```swift
let lite = D3Package.d3Lite
try await lite.download()                            // 1.7 GB into $D3_MODELS_DIR/vllm-sr/d3-lite
let small = try await D3Engine.load(directory: lite.directory())
```

Prequantized packs (`D3Pack.all`, published in `VincentGOURBIN/d3-mlx-packs`): the text tower already in 8 or 4
bits, every other file the engine reads next to it, so a pack loads without the bf16 checkpoint and gives the same
arrays, so the same answers, as quantizing it at load. Load a pack with its own precision; any other throws.

```swift
let pack = D3Pack.named("d3.1-nano", bits: 4)!
try await pack.download()                            // 1.7 GB instead of 4.4 GB
let options = D3Engine.Options(profile: D3ReferenceProfile.named("4bit-lean")!)
let engine = try await D3Engine.load(directory: pack.directory(), options: options)
```

`D3PrequantizedPack.export(from:bits:to:repository:revision:)` writes a pack from a downloaded package.

The `noncausal_full_attention` packages (all but d3.1-nano) read each question's whole prompt in both directions
and run it as its own row; they take no `assets`, answer Box / track questions with `invalid_question`, and their
error answers carry no `reason`, as their own runtime.

`D3Engine` is `Sendable`: call it from any task. One MLX thread runs every request, one at a time; MLX errors come
back as Swift errors, never as a crash of the host.

## `D3Engine`

| Member | Meaning |
|---|---|
| `static func load(directory:options:) async throws -> D3Engine` | loads the package in `directory` (default: d3.1-nano's, `D3Weights.directory()`; any `D3Package`'s `directory()`) |
| `func systemOne(_ request: SystemOneRequest) async throws -> JSONValue` | typed answers about one state |
| `func systemOne(json: JSONValue) async throws -> JSONValue` | the same from a JSON body (`state`, `questions`, `images`, `videos`, `assets`, `long_context`) |
| `func memory(resetPeak:) async -> (active, peak, cache)` | MLX memory in bytes |
| `modelName`, `configuration`, `decision`, `directory`, `options`, `loadSeconds` | what was loaded |

### `D3Engine.Options`

| Field | Default | Meaning |
|---|---|---|
| `precision` | `.bf16` | `.bf16` (the checkpoint's), `.int8`, `.int4` (text tower quantized at load, or a pack's own) or `.fp32` |
| `permutationAverage` | `false` | score choice questions in both option orders and average (2x the question passes) |
| `cacheLimit` | 2 GB | `Memory.cacheLimit` set at load; `nil` leaves the host's setting |
| `clearCacheAfterRequest` | `false` | free MLX's buffer cache after each request |
| `maxRowsPerPass` | 64 | question blocks per forward pass at most |
| `loadVision` | `true` | `false` skips the vision tower (0.67 GB); requests with images or videos are then refused |

`D3Engine.Options(profile: D3ReferenceProfile.named("8bit-lean")!)` takes a reference profile's settings;
`D3ReferenceProfile.all` lists them ([Benchmarks](Benchmarks.md) has their measurements).

## `SystemOneRequest`

```swift
SystemOneRequest(state: JSONValue, questions: JSONObject, images: [MediaSource] = [], videos: [MediaSource] = [],
                 assets: [(reference: String, image: MediaSource)] = [], longContext: Bool = false)
```

- `state`: text, or any JSON value (rendered as Python's `json.dumps(ensure_ascii=False)`, key order kept).
- `questions`: question ID to question, in order. Choice `{"type": "choice", "instructions"?, "criteria": {key:
  description or null}}` (1 to 255 options); Yes / No `{"type": "noul", "instructions"?, "criteria"?: {"true",
  "false"}}`; Score `{"type": "score", "instructions"?, "criteria": [level, ...]}` (2 to 10 levels).
- `images`, `videos`: inputs every question sees, placed before the text (images, then videos).
- `assets`: images the state refers to by a reference string; they are placed after `images`, and the state shows
  `[image k]` in their place. d3.1-nano reads images in the state only: a reference inside a question's instructions
  or options, a Box or track question, or a Score question in such a request is refused for that question.

`MediaSource`: `.file(URL)`, `.url(URL)` (http(s), 30 s, 64 MB), `.dataURL(String)`, `.data(Data)`,
`.frames([RGBImage])` (an image: one frame; a video: frames at 2 per second), or `MediaSource("path, URL or data URL")`.
Videos are decoded with AVFoundation (MP4, QuickTime; not WebM, Matroska or MPEG-4 Part 2), turned upright from
their rotation metadata, and sampled like the reference: 2 frames per second, 4 to 32 frames spread over the clip.
Images are read like PIL's `convert("RGB")` (palettes expanded, alpha dropped, no colour management).

## Answers

The response is a `JSONValue` (ordered objects, Python's number formatting via `PythonJSON.dumps`):

- choice: `{"type", "choice", "probabilities": {key: p}, "confidence"}` (confidence = 1 - entropy / log n);
- noul: `{"type", "noul": p(true)}`;
- score: `{"type", "score": Σ level·p, "probabilities": {"0": p, ...}, "confidence", "legend": {"0": level text, ...}}`;
- error: `{"type", "error": "invalid_question" | "max_length_exceeded" | "invalid_model_output", "reason", "message"}`;
  the other questions are still answered.

`usage.input_tokens` counts the state block once plus each question block (the state is encoded once per request,
then every question block reads it).

## HTTP service without a socket

`SystemOneService(engine:apiKey:modelName:)` implements the `d3 serve` contract transport-free:
`await service.handle(method:target:headers:body:) -> HTTPReply` (header names lower-cased). `d3 serve` puts a
loopback-only HTTP/1.1 listener in front of it.

## Lower level

`D3Runtime` (synchronous, call from one thread), `D3Model`, `D3Tokenizer`, `ModelConfiguration`,
`DecisionConfiguration`, `JSONParser`, `PythonJSON` are public for tools and tests; their API may change between
minor versions.
