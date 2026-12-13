# Benchmarks

Apple M3 Max (96 GB), macOS 27.2.1, mlx-swift 0.33.1, Release build, 2026-12-12. Also built against mlx-swift
0.31.6 (the declared lower bound): the receipt request's probabilities agree with 0.33.1 within 10⁻⁴. Source of every number:
[`docs/knowledge/benchmarks/`](knowledge/benchmarks/swift-m3max.md).

## Protocol

`Scripts/bench-references.sh 5 45`: one process per profile, `d3 bench --runs 5` (one warm-up per request kind,
then the median of 5), a pause between profiles, process peak from `/usr/bin/time -l`. Requests: the README's text
request (3 questions, 219 input tokens), the receipt image (900 x 1000, 3 questions, 1084 tokens), and a synthetic
8 s video given as 16 frames of 640 x 360 (2 questions, 1665 tokens).

## Reference profiles

| Profile | Weights in MLX | Text | Image | Video | MLX peak (video) | Process peak | Who it is for |
|---|---:|---:|---:|---:|---:|---:|---|
| `16bit-fast` | 4.43 GB | 0.127 s | 0.894 s | 1.242 s | 5.69 GB | 8.16 GB | the reference numerics; default |
| `16bit-lean` | 4.43 GB | 0.131 s | 0.900 s | 1.249 s | 5.69 GB | 6.24 GB | bf16 in a host app sharing memory |
| `8bit-fast` | 2.67 GB | 0.118 s | 0.891 s | 1.274 s | 4.27 GB | 6.68 GB | near-bf16 answers, less memory |
| `8bit-lean` | 2.67 GB | 0.122 s | 0.928 s | 1.295 s | 4.25 GB | 4.78 GB | 16 GB Macs |
| `4bit-fast` | 1.72 GB | 0.118 s | 0.986 s\* | 1.263 s | 3.37 GB | 5.82 GB | smallest weights |
| `4bit-lean` | 1.72 GB | 0.122 s | 1.027 s\* | 1.288 s | 3.37 GB | 3.93 GB | smallest footprint |
| `16bit-fast-text` | 3.77 GB | 0.127 s | — | — | 4.13 GB | 4.52 GB | text-only routing |

\* measured before a 0.09 s speed-up of image decoding (the other rows include it); a later run of these rows was
disturbed by other load on the machine and discarded. Loading takes 0.5 to 0.7 s for every profile (weights
memory-mapped; 8 and 4 bits are quantized at load). The first request of a process takes a few seconds more while
the Metal kernels compile.

Quick read: the time does not depend on the width. A request is compute-bound (about 8 TFLOP/s on the state
pass); quantization saves memory, not time. `lean` keeps a request's MLX peak but lowers the process peak by
about 2 GB, since the buffer cache is freed after each request.

### What each setting does

| Setting | Values | Effect |
|---|---|---|
| precision | bf16 / int8 / int4 | weights 4.43 / 2.67 / 1.72 GB, same speed; answers below |
| cache limit | 2 GB (fast) / 256 MB (lean) | how much MLX keeps between requests |
| clear cache after request | no (fast) / yes (lean) | process peak −1.9 to −2.0 GB |
| question blocks per pass | 64 (fast) / 16 (lean) | bounds the activations of requests with many questions |
| vision tower | loaded / `-text` | −0.67 GB; images and videos refused |

### Choosing

- Mac with 32 GB or more: `16bit-fast`.
- 16 GB: `8bit-lean`, or `16bit-lean` if every probability must match bf16 closely.
- 8 GB (not tested), or alongside other models: `4bit-lean`; `-text` if you never send images.

## Other packages

Weights and MLX peak memory per package (README requests; `d3 bench --package <name>`). Times are not published
yet: the machine's GPU was busy with another process during the run; they will be added from a quiet re-run.
The `noncausal_full_attention` packages read each question's whole prompt, so the receipt request is 2,938 input
tokens for three questions against 1,084 for d3.1-nano, which reads the state once.

| Package | Profile | Weights | MLX peak text / image / video |
|---|---|---:|---|
| d3-edge | 16bit-fast | 1.19 GB | 1.78 / 2.43 / 2.47 GB |
| d3-edge | 8bit-fast | 0.73 GB | 1.28 / 1.97 / 2.10 GB |
| d3-lite | 16bit-fast | 1.71 GB | 2.36 / 2.97 / 3.05 GB |
| d3-lite | 8bit-fast | 1.00 GB | 1.62 / 2.27 / 2.37 GB |
| d3-nano | 16bit-fast | 4.43 GB | 4.92 / 5.72 / 5.54 GB |
| d3-nano | 8bit-fast | 2.67 GB | 3.38 / 3.96 / 3.89 GB |
| d3-mini | 16bit-fast | 9.08 GB | 9.55 / 10.38 / 10.15 GB |
| d3-mini | 8bit-fast | 5.14 GB | 6.00 / 6.44 / 6.32 GB |
| d3-mini | 4bit-fast | 3.04 GB | 4.06 / 4.33 / 4.28 GB |
| d3-flash | 16bit-fast | 16.79 GB | 17.16 / 17.98 / 18.01 GB |
| d3-flash | 8bit-fast | 9.35 GB | 10.03 / 10.54 / 10.57 GB |
| d3-flash | 4bit-fast | 5.38 GB | 6.23 / 6.57 / 6.61 GB |

Answers against each package's own runtime (`RealPackageParityTests`). Float32 columns: max |Δp| over the text
requests (text, JSON, empty state, invalid questions, placeholder, permutation), the receipt, the same video
frames on both sides, and the clip decoded by AVFoundation here and OpenCV there. bf16 / int8 / int4: max |Δp|
against the float32 reference over the text, JSON and receipt requests, same top answer wherever the reference's
margin is over 0.1. These are the test requests, not a general guarantee.

| Package | f32 text | f32 image | f32 frames | f32 clip | bf16 | int8 | int4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| d3.1-nano | 3.1·10⁻⁶ | 7.8·10⁻⁷ | 2.2·10⁻⁵ | 2.0·10⁻³ | 0.0035 | 0.022 | 0.10 |
| d3-edge | 2.1·10⁻⁶ | 5.2·10⁻⁵ | 2.3·10⁻⁴ | 1.9·10⁻² | 0.014 | 0.039 | ⛔ top answer changes (0.26) |
| d3-lite | 2.4·10⁻⁶ | 1.0·10⁻⁵ | 3.6·10⁻⁴ | 1.9·10⁻² | 0.0052 | 0.014 | ⛔ top answer changes (0.084) |
| d3-nano | 6.1·10⁻⁶ | 2.7·10⁻⁶ | 9.1·10⁻⁵ | 1.9·10⁻³ | 0.0074 | 0.035 | ⛔ top answer changes (0.38) |
| d3-mini | 3.6·10⁻⁶ | 2.9·10⁻⁵ | 4.4·10⁻⁵ | 4.5·10⁻⁴ | 0.0004 | 0.0053 | 0.047 |
| d3-flash | 2.6·10⁻⁶ | 2.7·10⁻⁶ | 3.2·10⁻⁵ | 1.5·10⁻³ | 0.0031 | 0.0016 | 0.033 |

("image" includes the receipt-plus-frames request.)

Source: `docs/knowledge/benchmarks/swift-packages-m3max.md`.

## Answers per precision

Max |Δp| over all options of the README requests against the upstream runtime (torch bf16, CPU, same machine);
the top option is the same for every question in every row (`RealEngineTests`).

| Precision | Text | Image | Video |
|---|---:|---:|---:|
| bf16 | 0.0065 | 0.0007 | 0.0013 |
| int8 | 0.0023 | 0.0028 | 0.0019 |
| int4 | 0.0448 | 0.0072 | 0.0067 |

## Parity with the upstream runtime (float32)

| Check | Result |
|---|---|
| Text tower, 3 requests, 24 layers | relative error ≤ 3.2·10⁻⁶; logits within 1.2·10⁻⁵ |
| Image pixels (receipt) | within 2 levels on 0.018 % of values |
| Vision tower on the same pixels | relative error 2.2·10⁻⁴ (image), 5.7·10⁻⁴ (video) |
| Image request | probabilities within 8.4·10⁻⁷ |
| Video request, same frames | within 2.2·10⁻⁵ |
| Video request, AVFoundation vs OpenCV decoding (H.264) | frames 0.08 level apart on average; probabilities within 4.0·10⁻³ |
| Image + video request | within 8.5·10⁻⁵ |
| 9 edge-case requests (assets, refusals, invalid questions, placeholders, permutation averaging) | errors byte-identical, probabilities within 10⁻⁴, same usage |

## Upstream on the same Mac

The upstream runtime has no Apple GPU backend; on the CPU (bf16) it takes 17 s for the text request, 84 to 111 s
for the image request and 49 to 67 s for the video request ([details](knowledge/benchmarks/reference-python-cpu.md)).
