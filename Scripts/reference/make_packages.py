"""Writes Sources/D3Core/Loading/D3Packages.swift: the pinned files of every ported d3 package.

usage: python3 -I make_packages.py <repo root>
Sizes and SHA-256 come from the Hub API (LFS files) or from hashing the file itself (small files), at the
revision pinned below. Re-run after changing a revision; the output is reviewed like code.
"""
import hashlib, json, sys, urllib.request

PACKAGES = [
    # id, revision, swift name, summary, lowest recommended bits (RealPackageParityTests.precisions: 4 bits
    # changes a top answer on d3-edge and d3-lite)
    ("d3.1-nano", "2235850e24a41221d669e87578e87f845dd3388b", "d31Nano", "2B, prefix_bidir (state once)", 4),
    ("d3-edge", "bee5e872f75b9c5d1405767bf244a6948b95c0af", "d3Edge", "0.8B, 12 layers, noncausal", 8),
    ("d3-lite", "6c01fba14e74f63b70e1ef442b0b6d1b934339d5", "d3Lite", "0.8B, noncausal", 8),
    ("d3-nano", "8198c9f763b046605b2f4827b4999971fa2c92c4", "d3Nano", "2B, noncausal", 8),
    ("d3-mini", "df99bf4ca4418bc6908ee68e9b7479af1f3b8800", "d3Mini", "4B, noncausal, 2 shards", 4),
    ("d3-flash", "67e03e1bc157961c582ee7c6a35d9b15fada3dec", "d3Flash", "9B, noncausal, 4 shards", 4),
]
SMALL = ["config.json", "decision_config.json", "tokenizer_config.json", "tokenizer.json", "MODEL_MANIFEST.json",
         "assets/example-receipt.png"]


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.read()


def files(repo, rev):
    info = json.loads(get(f"https://huggingface.co/api/models/vllm-sr/{repo}/revision/{rev}?blobs=true"))
    by = {s["rfilename"]: s for s in info["siblings"]}
    names = [n for n in SMALL if n in by] + ["readout.safetensors"]
    if "model.safetensors" in by:
        names.append("model.safetensors")
    else:
        names.append("model.safetensors.index.json")
        names += sorted(n for n in by if n.startswith("model-") and n.endswith(".safetensors"))
    out = []
    for n in names:
        s = by[n]
        if s.get("lfs"):
            out.append((n, s["lfs"]["size"], s["lfs"]["sha256"]))
        else:
            data = get(f"https://huggingface.co/vllm-sr/{repo}/resolve/{rev}/{n}")
            out.append((n, len(data), hashlib.sha256(data).hexdigest()))
    return out


def size(n):
    s = f"{n:_}" if n >= 100_000 else str(n)
    return s


lines = ["// D3Packages.swift - the pinned files of every ported d3 package (generated: Scripts/reference/make_packages.py)",
         "// Copyright 2026 Vincent Gourbin", "//",
         "// Revisions from the Hub on 2026-12-12; sizes and SHA-256 from the Hub's LFS metadata or the files themselves.",
         "", "import Foundation", "", "extension D3Package {"]
for repo, rev, name, summary, bits in PACKAGES:
    fs = files(repo, rev)
    total = sum(f[1] for f in fs)
    lines.append(f'    /// vllm-sr/{repo}: {summary}, {total / 1e9:.1f} GB.')
    lines.append(f'    public static let {name} = D3Package(id: "{repo}", revision: "{rev}", summary: "{summary}", lowestBits: {bits}, files: [')
    for n, sz, sha in fs:
        lines.append(f'        ("{n}", {size(sz)}, "{sha}"),')
    lines.append("    ])")
lines.append("")
lines.append("    /// Every ported package, the default (d3.1-nano) first.")
lines.append("    public static let all = [" + ", ".join(p[2] for p in PACKAGES) + "]")
lines.append("}")
open(f"{sys.argv[1]}/Sources/D3Core/Loading/D3Packages.swift", "w").write("\n".join(lines) + "\n")
print("wrote", len(PACKAGES), "packages")
