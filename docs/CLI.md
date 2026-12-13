# Command line: `d3`

Build with `Scripts/check-build.sh` (xcodebuild Release; `swift build` cannot find MLX's `default.metallib`).
The binary is `.xcodebuild/Build/Products/Release/d3`.

| Command | What it does |
|---|---|
| `d3 info [--package <name>]` | checks the local package and prints its architecture |
| `d3 download [--package <name>] [--pack 8\|4] [--verify]` | downloads a package's pinned files (d3.1-nano: 4.4 GB; resumable, SHA-256 checked), or with `--pack` its prequantized pack instead (d3.1-nano int4: 1.7 GB); `--verify` re-hashes local files |
| `d3 packages` | lists the ported packages (d3.1-nano, d3-edge, d3-lite, d3-nano, d3-mini, d3-flash), their size, lowest recommended precision, their published packs and whether each is downloaded |
| `d3 export-pack --package <name> --bits 8\|4 [--output <dir>]` | writes a prequantized pack of a downloaded package (default `<models dir>/VincentGOURBIN/d3-mlx-packs/<name>/int<bits>`); refused below the package's lowest recommended precision |
| `d3 references` | lists the reference profiles and what each one fixes |
| `d3 ask` | answers one System One request and prints the response JSON |
| `d3 serve` | System One over HTTP on `127.0.0.1` (the upstream `d3_server.py` contract) |
| `d3 bench` | times the README requests (text, image, video) and reports memory |

## Environment

| Variable | Meaning |
|---|---|
| `D3_MODELS_DIR` | models directory (default `~/Library/Caches/models`); a package lives in `<dir>/vllm-sr/<name>`, a pack in `<dir>/VincentGOURBIN/d3-mlx-packs/<name>/int<bits>` |
| `HF_TOKEN` | Hugging Face token for downloads (else the stored `~/.cache/huggingface/token`); not needed for the public packages and packs |
| `DECISION_API_KEY` | `d3 serve`: require `Authorization: Bearer <key>` on `/v1/models` and `/v1/systemone` |

## Model options (`ask`, `serve`, `bench`)

| Option | Default | Meaning |
|---|---|---|
| `--package <name>` | `d3.1-nano` | a package from `d3 packages` (also on `info` and `download`, with `--models-dir`) |
| `--model <dir>` | `$D3_MODELS_DIR/vllm-sr/<package>` | package directory (overrides `--package`) |
| `--profile <id>` | `16bit-fast` | a reference profile: `{4,8,16}bit-{fast,lean}`, `-text` suffix for text only; profiles below the package's lowest recommended precision are refused (4 bits on d3-edge, d3-lite, d3-nano) |
| `--precision bf16\|int8\|int4\|fp32` | the profile's | override the profile's weight precision |
| `--no-pack` | off | an 8- or 4-bit profile loads the package's prequantized pack when it is in the models directory (same answers, to the bit); this quantizes the bf16 package at load instead |
| `--text-only` | off | do not load the vision tower (requests with images or videos are refused) |
| `--permutation-average` | off | score choice questions in both option orders and average them (2x the question passes) |

## `d3 ask`

Either a request file shaped like the HTTP body, or the state and questions as options.

```bash
d3 ask --state "The parcel arrived broken." \
  --question 'route={"type":"choice","criteria":{"returns":"Refunds","billing":"Payments"}}' \
  --question 'urgent={"type":"noul","instructions":"Is it urgent?"}'

d3 ask --state "See the attached receipt." --image receipt.png \
  --question 'paid={"type":"choice","criteria":{"card":null,"cash":null}}'

d3 ask --request request.json          # or --request - (stdin)
```

| Option | Meaning |
|---|---|
| `--request <file>` | JSON request: `state`, `questions`, `images`, `videos`, `assets`, `long_context` |
| `--state <text>` | the state as text; with `--state-json`, parsed as JSON |
| `--question id=JSON` | one question (repeat; answers keep this order) |
| `--image <src>` | an image every question sees: path, `http(s)` URL or `data:` URL (repeat) |
| `--video <src>` | a video every question sees: MP4 or QuickTime (repeat) |
| `--asset ref=<src>` | an image the state refers to by `ref` (hoisted after the images; repeat) |
| `--long-context` | lift the per-question cap to the long-context limit (d3.1-nano declares none) |
| `--timings` | print load and request time to stderr |

The output is the response exactly as upstream's `system_one` returns it, printed as Python's `json.dumps`:
`{"model", "answers", "usage"}`. A question that cannot be answered gets
`{"type", "error", "reason", "message"}` and the others are still answered.

## `d3 serve`

```bash
d3 serve --port 8000 [--profile 8bit-fast] [--name my-router]
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/v1/systemone -d '{"state":"...","questions":{"q":{"type":"noul"}}}'
```

- `GET /health`: `{"status": "ready", "model", "max_input_tokens", "modalities", "authentication"}`.
- `GET /v1/models`: the served model with its image and video limits.
- `POST /v1/systemone`: `state`, `questions`, `images`, `videos` (lists of base64 data URLs) and `model` (ignored).
  The reply is the response as compact JSON. A body the server cannot read gets 422 `{"detail": "<reason>"}`; malformed
  questions get 422 `{"detail": {"invalid_questions": {...}}}` and nothing runs.
- Images: PNG, JPEG or WebP data URLs, up to 8 MB and 16 MP. Videos: data URLs up to 32 MB, 8.3 MP a frame, 300 s;
  AVFoundation decodes MP4 and QuickTime (H.264, HEVC, ...), not WebM or Matroska, nor MPEG-4 Part 2.
- The server binds to `127.0.0.1` only (there is no `--host`); it never opens paths or fetches URLs for a client.
  One request runs on the model at a time; the kernels are warmed up before the ready line.

## `d3 bench`

```bash
d3 bench --profile 16bit-fast --runs 5 --output bench.json
Scripts/bench-references.sh 5 60            # every profile, one process each, 60 s pause between them
```

One warm-up per request kind, then the median of `--runs`. `BENCH` lines give the median and minimum time, the
input tokens, the throughput and MLX's peak memory over the timed runs. The video request is a synthetic 8 s clip
(16 frames of 640 x 360) given as frames, so no decoder is involved. Results: [Benchmarks](Benchmarks.md).
