"""Responses of a d3 package's own runtime (float32 torch, CPU) for RealPackageParityTests.

usage: python -I dump_package.py <package dir> <parity dir>      -> <parity dir>/package_<model_name>.json
Run dump_media.py first: the "frames" request reads its video_frames.safetensors (the README clip's sampled
frames), the "clip" request its H.264 copy of the clip. Requests are kept as JSON text (key order); media are
named: "receipt" (the package's assets/example-receipt.png), "frames", "clip".
"""
import json, sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

root, parity = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
from d3_runtime import D3  # noqa: E402

model = D3.from_pretrained(str(root), device="cpu", verify="none")
model.backbone.float()
model.readout = model.readout.float()
MEDIA = {"receipt": str(root / "assets/example-receipt.png"),
         "frames": load_file(str(parity / "video_frames.safetensors"))["frames"],
         "clip": str(parity / "example-video-h264.mp4")}
ROUTE = {"type": "choice", "instructions": "Which team should handle this request?",
         "criteria": {"returns": "Refunds, replacements and damaged deliveries",
                      "billing": "Payments, invoices and charges", "technical": "Product setup and faults"}}
URGENCY = {"type": "score", "instructions": "How urgent is this request?", "criteria": ["Routine", "Soon", "Today"]}
STATE = "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today."
MOVE = {"type": "choice", "instructions": "Which way does the square move?",
        "criteria": {"right": "From left to right", "left": "From right to left", "still": "It does not move"}}
CASES = {
    "text": dict(state=STATE, questions={"route": ROUTE, "receipt": {"type": "noul", "instructions": "Does the customer have a receipt?"},
                                         "urgency": URGENCY}),
    "json": dict(state={"user": "Écris une fonction Python qui fusionne deux listes triées.", "lang": "fr",
                        "history": [1, 2.5, None, True], "nested": {"b": "z", "a": "ü—é"}},
                 questions={"kind": {"type": "choice", "criteria": {"code": "Writing or fixing code", "math": None, "chat": None}},
                            "lang": {"type": "choice", "criteria": {"fr": None, "en": None, "de": None}}}),
    "empty": dict(state="", questions={"q": {"type": "noul"}}),
    "image": dict(state="The customer says the blender arrived cracked and attached the receipt.", images=["receipt"],
                  questions={"route": ROUTE, "on_receipt": {"type": "noul", "instructions": "Does the receipt list the blender?"},
                             "payment": {"type": "choice", "instructions": "How was the order paid?",
                                         "criteria": {"card": None, "cash": None, "gift card": None}}}),
    "frames": dict(state="A short clip from a test camera.", videos=["frames"],
                   questions={"direction": MOVE, "color_change": {"type": "noul", "instructions": "Does the square change color?"}}),
    "clip": dict(state="A short clip from a test camera.", videos=["clip"], questions={"direction": MOVE}),
    "both": dict(state={"note": "receipt then clip"}, images=["receipt"], videos=["frames"],
                 questions={"q": {"type": "noul", "instructions": "Is there a receipt?"}}),
    "mixed_invalid": dict(state=STATE, questions={"route": ROUTE, "bad_type": {"type": "ranking"},
                                                  "where": {"type": "box", "instructions": "x"},
                                                  "no_levels": {"type": "score", "criteria": ["one"]},
                                                  "not_object": "text", "urgency": URGENCY}),
    "literal_pad_text": dict(state="see <|image_pad|> here", questions={"route": ROUTE}),
    "empty_questions": dict(state=STATE, questions={}),
}


def run(case):
    kwargs = dict(case)
    for k in ("images", "videos"):
        if k in kwargs:
            kwargs[k] = [MEDIA[m] for m in kwargs[k]]
    entry = {"request": json.dumps(case, ensure_ascii=False)}
    try:
        entry["response"] = json.dumps(model.system_one(**kwargs), ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 - the reference's request-level error, kept as data
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


results = {}
for name, case in CASES.items():
    results[name] = run(case)
    print(name, (results[name].get("response") or results[name]["error"])[:240], flush=True)
model.permutation_average = True
results["permutation"] = run(dict(state=STATE, questions={"route": ROUTE, "urgency": URGENCY, "receipt": {"type": "noul"}}))
print("permutation", results["permutation"]["response"][:240])
(parity / f"package_{model.model_name}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
