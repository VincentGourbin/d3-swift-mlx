"""Writes Sources/D3Core/Loading/D3Packages.swift: the pinned files of every ported d3 package.

usage: python3 -I make_packages.py <repo root>
Sizes and SHA-256 come from the Hub API (LFS files) or from hashing the file itself (small files), at the
revision pinned below. Re-run after changing a revision; the output is reviewed like code.
Also writes D3PackCatalogue.swift: the packs published in VincentGOURBIN/d3-mlx-packs, pinned at the repository's
current revision (read with the stored Hugging Face token when the repository is private; the token is never
printed).
"""
import hashlib, json, os, sys, urllib.request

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
         "assets/example-receipt.png", "LICENSE", "NOTICE"]


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    path = os.path.expanduser("~/.cache/huggingface/token")
    return open(path).read().strip() if os.path.exists(path) else None


def get(url, auth=False):
    request = urllib.request.Request(url)
    if auth and token():
        request.add_header("Authorization", f"Bearer {token()}")
    with urllib.request.urlopen(request) as r:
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


# The published packs (D3PrequantizedPack): every <package>/int<bits>/ folder of the packs repository.
PACK_REPO = "VincentGOURBIN/d3-mlx-packs"
PACK_FILES = ["config.json", "decision_config.json", "tokenizer_config.json", "tokenizer.json", "MODEL_MANIFEST.json",
              "assets/example-receipt.png", "LICENSE", "NOTICE", "readout.safetensors", "model.safetensors"]
info = json.loads(get(f"https://huggingface.co/api/models/{PACK_REPO}?blobs=true", auth=True))
rev = info["sha"]
by = {s["rfilename"]: s for s in info["siblings"]}
order = [p[0] for p in PACKAGES]
packs = sorted({tuple(n.split("/")[:2]) for n in by if n.endswith("/model.safetensors")},
               key=lambda x: (order.index(x[0]), -int(x[1][3:])))
out = ["// D3PackCatalogue.swift - the published prequantized packs (generated: Scripts/reference/make_packages.py)",
       "// Copyright 2026 Vincent Gourbin", "//",
       f"// {PACK_REPO} at revision {rev[:8]}; sizes and SHA-256 from the Hub's LFS metadata or the files themselves.",
       "", "import Foundation", "", "extension D3Pack {"]
names = []
for package, bits_dir in packs:
    bits = int(bits_dir[3:])
    fs = []
    for n in PACK_FILES:
        entry = by[f"{package}/{bits_dir}/{n}"]
        if entry.get("lfs"):
            fs.append((n, entry["lfs"]["size"], entry["lfs"]["sha256"]))
        else:
            data = get(f"https://huggingface.co/{PACK_REPO}/resolve/{rev}/{package}/{bits_dir}/{n}", auth=True)
            fs.append((n, len(data), hashlib.sha256(data).hexdigest()))
    swift = [p[2] for p in PACKAGES if p[0] == package][0] + f"Int{bits}"
    names.append(swift)
    out.append(f"    /// {package}, text tower in {bits} bits, {sum(f[1] for f in fs) / 1e9:.2f} GB.")
    out.append(f'    public static let {swift} = D3Pack(package: "{package}", bits: {bits}, revision: "{rev}", files: [')
    for n, sz, sha in fs:
        out.append(f'        ("{n}", {size(sz)}, "{sha}"),')
    out.append("    ])")
out.append("")
out.append("    /// Every published pack.")
out.append("    public static let all: [D3Pack] = [" + ", ".join(names) + "]")
out.append("}")
open(f"{sys.argv[1]}/Sources/D3Core/Loading/D3PackCatalogue.swift", "w").write("\n".join(out) + "\n")
print("wrote", len(names), "packs at", rev[:8])
