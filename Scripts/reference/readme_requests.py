"""The three README requests of vllm-sr/d3.1-nano through the upstream torch runtime (CPU, bf16).

usage: python -I readme_requests.py <package dir> <out.json> [video file]

The video request reads [video file] when given: the parity runs pass the H.264 copy of the README clip
(Scripts/reference/dump_media.py), since AVFoundation does not decode the MPEG-4 Part 2 original.
"""
import json, sys, time
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from d3_runtime import D3  # noqa: E402

ROUTE = {"type": "choice", "instructions": "Which team should handle this request?",
         "criteria": {"returns": "Refunds, replacements and damaged deliveries",
                      "billing": "Payments, invoices and charges", "technical": "Product setup and faults"}}
REQUESTS = {
    "text": dict(state="The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.",
                 questions={"route": ROUTE,
                            "receipt": {"type": "noul", "instructions": "Does the customer have a receipt?"},
                            "urgency": {"type": "score", "instructions": "How urgent is this request?",
                                        "criteria": ["Routine", "Soon", "Today"]}}),
    "image": dict(state="The customer says the blender arrived cracked and attached the receipt.",
                  images=[str(root / "assets/example-receipt.png")],
                  questions={"route": ROUTE,
                             "on_receipt": {"type": "noul", "instructions": "Does the receipt list the blender?"},
                             "payment": {"type": "choice", "instructions": "How was the order paid?",
                                         "criteria": {"card": None, "cash": None, "gift card": None}}}),
    "video": dict(state="A short clip from a test camera.", videos=[sys.argv[3] if len(sys.argv) > 3 else str(root / "assets/example-video.mp4")],
                  questions={"direction": {"type": "choice", "instructions": "Which way does the square move?",
                                           "criteria": {"right": "From left to right", "left": "From right to left",
                                                        "still": "It does not move"}},
                             "color_change": {"type": "noul", "instructions": "Does the square change color?"}}),
}

started = time.perf_counter()
model = D3.from_pretrained(str(root), device="cpu", verify="none")
print("loaded", round(time.perf_counter() - started, 1), "s; fast:", model.fast, model.fast_skipped,
      "; state_once:", type(model.state_once).__name__, "; kernels:", model.kernels, flush=True)
out = {}
for name, request in REQUESTS.items():
    t = time.perf_counter()
    out[name] = model.system_one(**request)
    print(name, round(time.perf_counter() - t, 2), "s", json.dumps(out[name]["answers"]), out[name]["usage"], flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=2))
