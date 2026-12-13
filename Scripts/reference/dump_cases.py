"""Edge-case responses of vllm-sr/d3.1-nano's own runtime (float32 torch, CPU) for the Swift tests.

usage: python -I dump_cases.py <package dir> <out.json>

Requests: assets (hoisting, refusals of Box / track / images in a question, score refused), invalid questions
next to valid ones, literal placeholder tokens, the permutation-average option. Each entry keeps the request as
JSON text (key order) and the response, or the error a request-level failure raises.
"""
import json, sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
from d3_runtime import D3  # noqa: E402

model = D3.from_pretrained(str(root), device="cpu", verify="none")
model.backbone.float()
model.readout = model.readout.float()
receipt = "assets/example-receipt.png"
ROUTE = {"type": "choice", "instructions": "Which team should handle this request?",
         "criteria": {"returns": "Refunds, replacements and damaged deliveries",
                      "billing": "Payments, invoices and charges", "technical": "Product setup and faults"}}
URGENCY = {"type": "score", "instructions": "How urgent is this request?", "criteria": ["Routine", "Soon", "Today"]}
STATE = "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today."
CASES = {
    "assets": dict(state={"message": "Blender cracked, see photo.png", "attachments": ["photo.png", "slip.jpg"]},
                   assets={"photo.png": receipt, "slip.jpg": receipt},
                   questions={"route": ROUTE,
                              "in_question": {"type": "noul", "instructions": "Is slip.jpg a receipt?"},
                              "in_option": {"type": "choice", "criteria": {"a": "like photo.png", "b": "other"}},
                              "urgency": URGENCY,
                              "where": {"type": "box", "instructions": "the blender"},
                              "follow": {"type": "track", "instructions": "the blender"},
                              "bad": {"type": "choice", "criteria": {}},
                              "receipt": {"type": "noul", "instructions": "Is there a receipt?"}}),
    "box_only_text": dict(state=STATE, questions={"where": {"type": "box", "instructions": "x"}, "route": ROUTE}),
    "mixed_invalid": dict(state=STATE, questions={"route": ROUTE, "bad_type": {"type": "ranking"},
                                                  "no_levels": {"type": "score", "criteria": ["one"]},
                                                  "noul_key": {"type": "noul", "criteria": {"maybe": "x"}},
                                                  "not_object": "text", "urgency": URGENCY}),
    "literal_pad_text": dict(state="see <|image_pad|> here", questions={"route": ROUTE}),
    "literal_pad_image": dict(state="see <|image_pad|> here", images=[receipt], questions={"route": ROUTE}),
    "empty_questions": dict(state=STATE, questions={}),
    "empty_key": dict(state=STATE, questions={"": ROUTE}),
    "unknown_asset": dict(state="x", assets={"": receipt}, questions={"route": ROUTE}),
}
results = {}
for name, case in CASES.items():
    request = {k: v for k, v in case.items()}
    entry = {"request": json.dumps(request, ensure_ascii=False)}
    kwargs = dict(case)
    if "images" in kwargs:
        kwargs["images"] = [str(root / p) for p in kwargs["images"]]
    if "assets" in kwargs:
        kwargs["assets"] = {k: str(root / v) for k, v in kwargs["assets"].items()}
    try:
        entry["response"] = json.dumps(model.system_one(**kwargs), ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 - the reference's request-level error, kept as data
        entry["error"] = f"{type(exc).__name__}: {exc}"
    results[name] = entry
    print(name, (entry.get("response") or entry["error"])[:300], flush=True)
model.permutation_average = True
entry = {"request": json.dumps(dict(state=STATE, questions={"route": ROUTE, "urgency": URGENCY,
                                                            "receipt": {"type": "noul"}}), ensure_ascii=False)}
entry["response"] = json.dumps(model.system_one(state=STATE, questions={"route": ROUTE, "urgency": URGENCY,
                                                                        "receipt": {"type": "noul"}}), ensure_ascii=False)
results["permutation"] = entry
print("permutation", entry["response"][:300])
out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
