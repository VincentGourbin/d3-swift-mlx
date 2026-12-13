"""Prepares the local d3-mlx-packs folder for upload: SHA-256 sidecars, SHA256SUMS per pack, the model card.

usage: python3 -I prepare_packs.py <models root>
The packs are the folders `d3 export-pack` wrote under <models root>/VincentGOURBIN/d3-mlx-packs/<package>/int<bits>.
Packs prepared in earlier runs stay described (prepared.json, not uploaded); nothing is uploaded here (`hf upload-large-folder` does that, after the gates).
"""
import hashlib, json, os, struct, sys

root = os.path.join(sys.argv[1], "VincentGOURBIN", "d3-mlx-packs")
ORDER = ["d3.1-nano", "d3-edge", "d3-lite", "d3-nano", "d3-mini", "d3-flash"]
BASE = {"d3.1-nano": "Qwen3.5-2B", "d3-edge": "Qwen3.5-0.8B", "d3-lite": "Qwen3.5-0.8B", "d3-nano": "Qwen3.5-2B",
        "d3-mini": "Qwen3.5-4B", "d3-flash": "Qwen3.5-9B"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def metadata(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)).get("__metadata__", {})


# Packs prepared earlier and already uploaded may be gone locally: their rows are kept in prepared.json.
record = os.path.join(root, "prepared.json")
known = {(r[0], r[1]): tuple(r) for r in (json.load(open(record)) if os.path.exists(record) else [])}
for package in ORDER:
    for bits in (8, 4):
        d = os.path.join(root, package, f"int{bits}")
        model = os.path.join(d, "model.safetensors")
        if not os.path.exists(model):
            continue
        meta = metadata(model)
        assert meta.get("format") == "d3-mlx-swift-prequantized-v1" and meta.get("bits") == str(bits), (d, meta)
        sums = []
        for dirpath, _, names in os.walk(d):
            for n in sorted(names):
                if n == "SHA256SUMS" or n.endswith(".sha256") or n.startswith("."):
                    continue
                p = os.path.join(dirpath, n)
                sums.append((sha256(p), os.path.relpath(p, d)))
        sums.sort(key=lambda x: x[1])
        digest = dict((name, h) for h, name in sums)["model.safetensors"]
        open(model + ".sha256", "w").write(digest + "\n")
        open(os.path.join(d, "SHA256SUMS"), "w").write("".join(f"{h}  {n}\n" for h, n in sums))
        size = os.path.getsize(model)
        known[(package, bits)] = (package, bits, size, meta["source_revision"])
        print(f"{package}/int{bits}: {size / 1e9:.2f} GB, {len(sums)} files, sha {digest[:12]}")

json.dump(sorted(known.values()), open(record, "w"))
rows = [known[(p, b)] for p in ORDER for b in (8, 4) if (p, b) in known]
table = "\n".join(f"| [{p}](https://huggingface.co/vllm-sr/{p}) | `{p}/int{b}` | {b} | {s / 1e9:.2f} GB | `{r[:8]}` | {b}bit-fast, {b}bit-lean |"
                  for p, b, s, r in rows)
card = f"""---
license: apache-2.0
library_name: mlx
base_model:
{chr(10).join(f"- vllm-sr/{p}" for p in ORDER if any(r[0] == p for r in rows))}
tags: [mlx, swift, quantized, decision, multimodal, vllm-semantic-router, on-device-ai]
---
# d3 MLX packs: prequantized weights for d3-swift-mlx

The d3 decision models of the [vLLM Semantic Router](https://huggingface.co/vllm-sr) with their text tower already
quantized, for [d3-swift-mlx](https://github.com/VincentGourbin/d3-swift-mlx) (MIT): a Swift MLX engine that answers
typed questions (choice, yes/no, score) about a text, JSON, image or video state with a probability for every option.
A pack loads on its own, without the bf16 checkpoint: a download and a disk footprint 40 to 60 % smaller (what an
iPhone app ships), with the same answers as quantizing the bf16 checkpoint at load.

| Source package | Folder | Bits | model.safetensors | Source revision | Profiles |
|---|---|---|---|---|---|
{table}

```sh
d3 download --package d3-edge --pack 8      # SHA-256 verified
d3 ask --package d3-edge --profile 8bit-lean --state "The order arrived damaged." \\
    --question 'route={{"type":"choice","criteria":{{"returns":null,"billing":null}}}}'
```

## What is in a pack

- `model.safetensors`: the source checkpoint with every linear layer of the text tower (embeddings included)
  quantized to 8 or 4 bits, affine, group 64, exactly as `D3Model.quantize` does at load (MLX packed `uint32`
  weights with `scales` and `biases`); the vision tower, norms, convolutions and every other tensor unchanged
  (bf16). Metadata: `format=d3-mlx-swift-prequantized-v1`, `bits`, `group_size`, `source_repository`,
  `source_revision`. Loading a pack gives the same arrays as quantizing the source at load, so the same answers.
- Copied unchanged from the source package: `config.json`, `decision_config.json`, `tokenizer.json`,
  `tokenizer_config.json`, `MODEL_MANIFEST.json`, `readout.safetensors`, `assets/example-receipt.png`, `LICENSE`,
  `NOTICE`.
- `SHA256SUMS` and `model.safetensors.sha256`.

4-bit packs exist only for the packages whose top answers hold at 4 bits against their float32 reference on the
engine's test requests (d3.1-nano, d3-mini, d3-flash); d3-edge, d3-lite and d3-nano are published in 8 bits only.
Numbers: [docs/Benchmarks.md](https://github.com/VincentGourbin/d3-swift-mlx/blob/main/docs/Benchmarks.md).

## License and attribution

Apache License 2.0, as the source packages. Each pack carries its source package's `LICENSE` and `NOTICE`
(Copyright 2026 vLLM Semantic Router Team; d3.1-nano's NOTICE also lists Qwen/Qwen3.5-2B, vllm-sr/d3-turbo,
vllm-sr/d3-ultra and portions under the MIT License, Copyright (c) Base Labs, Baseten). Modification: the text
tower's linear layers were quantized as described above by d3-swift-mlx; nothing else was changed. Built on
{", ".join(sorted(set(f"Qwen/{BASE[r[0]]}" for r in rows)))} (Apache-2.0).
"""
open(os.path.join(root, "README.md"), "w").write(card)
print("wrote", os.path.join(root, "README.md"), "for", len(rows), "packs")
