"""Image-decoding fixtures for the Swift tests (Tests/D3Tests/Fixtures/images.json).

usage: python -I make_image_fixtures.py <out.json>

Small images in the layouts upstream may receive (palette, grey + alpha, RGBA with alpha, 16-bit grey, JPEG,
CMYK JPEG, WebP), each stored as its encoded bytes and as PIL's `convert("RGB")` pixels (what `load_image` gives
the processor), both base64.
"""
import base64, io, json, sys
import numpy as np
from PIL import Image

rng = np.random.default_rng(0)
rgb = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
# Smooth content too, so JPEG decoders are compared on something photo-like.
yy, xx = np.mgrid[0:37, 0:53]
smooth = np.dstack([(xx * 4) % 256, (yy * 6) % 256, ((xx + yy) * 3) % 256]).astype(np.uint8)
base, soft = Image.fromarray(rgb), Image.fromarray(smooth)
alpha = rng.integers(1, 256, (37, 53), dtype=np.uint8)
images = {
    "palette.png": (base.quantize(16), "PNG", {}),
    "grey_alpha.png": (Image.fromarray(np.dstack([rgb[..., 0], alpha]), "LA"), "PNG", {}),
    "rgba_alpha.png": (Image.fromarray(np.dstack([rgb, alpha]), "RGBA"), "PNG", {}),
    "grey16.png": (Image.fromarray(rgb[..., 1].astype(np.uint16) * 257), "PNG", {}),
    "photo.jpg": (soft, "JPEG", {"quality": 92}),
    "cmyk.jpg": (soft.convert("CMYK"), "JPEG", {"quality": 92}),
    "photo.webp": (soft, "WEBP", {"lossless": True}),
}
out = {}
for name, (image, fmt, opts) in images.items():
    buf = io.BytesIO(); image.save(buf, fmt, **opts)
    data = buf.getvalue()
    decoded = Image.open(io.BytesIO(data))
    pixels = np.asarray(decoded.convert("RGB"))
    out[name] = {"mode": decoded.mode, "width": pixels.shape[1], "height": pixels.shape[0],
                 "file": base64.b64encode(data).decode(), "rgb": base64.b64encode(pixels.tobytes()).decode()}
    print(name, decoded.mode, len(data), "bytes")
open(sys.argv[1], "w").write(json.dumps(out, indent=0))
