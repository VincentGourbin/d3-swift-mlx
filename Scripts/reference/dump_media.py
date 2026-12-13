"""Tensor dumps of the image and video paths of vllm-sr/d3.1-nano (float32 torch, CPU), state once.

usage: python -I dump_media.py <package dir> <out dir>

The README clip is MPEG-4 Part 2, which AVFoundation does not decode: the video cases use an H.264 copy,
<out dir>/example-video-h264.mp4 (`ffmpeg -i assets/example-video.mp4 -c:v libx264 -crf 10 -pix_fmt yuv420p
-profile:v high`), made first. Cases: the README receipt image; the H.264 clip (OpenCV-decoded; its sampled
frames are dumped so the Swift decoder can be compared); the same sampled frames given as a frame array (exact
input on both sides); the image and the clip together. Per case: the processor's pixel values and grids,
the vision features, the expanded state ids and 3-D positions, every state-pass layer, each question's final
hidden state, logits and probabilities.
"""
import json, sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from d3_runtime import D3, load_video  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
model = D3.from_pretrained(str(root), device="cpu", verify="none")
model.backbone.float()
model.readout = model.readout.float()
so = model.state_once
records = []
original = so._layer
def recording(*args):
    result = original(*args)
    records.append(result[0].detach().float().clone())
    return result
so._layer = recording

receipt = str(root / "assets/example-receipt.png")
clip = load_video(str(out / "example-video-h264.mp4"))
frames = np.stack(clip.frames[: len(clip.indices)])
ROUTE = {"type": "choice", "instructions": "Which team should handle this request?",
         "criteria": {"returns": "Refunds, replacements and damaged deliveries",
                      "billing": "Payments, invoices and charges", "technical": "Product setup and faults"}}
CASES = {
    "image": dict(state="The customer says the blender arrived cracked and attached the receipt.", images=[receipt],
                  questions={"route": ROUTE,
                             "on_receipt": {"type": "noul", "instructions": "Does the receipt list the blender?"},
                             "payment": {"type": "choice", "instructions": "How was the order paid?",
                                         "criteria": {"card": None, "cash": None, "gift card": None}}}),
    "video": dict(state="A short clip from a test camera.", videos=[clip],
                  questions={"direction": {"type": "choice", "instructions": "Which way does the square move?",
                                           "criteria": {"right": "From left to right", "left": "From right to left",
                                                        "still": "It does not move"}},
                             "color_change": {"type": "noul", "instructions": "Does the square change color?"}}),
    "frames": dict(state="A short clip from a test camera.", videos=[frames],
                   questions={"color_change": {"type": "noul", "instructions": "Does the square change color?"}}),
    "both": dict(state={"note": "receipt then clip"}, images=[receipt], videos=[clip],
                 questions={"q": {"type": "noul", "instructions": "Is there a receipt?"}}),
}
save_file({"frames": torch.from_numpy(np.stack(clip.frames).copy()), "indices": torch.tensor(clip.indices)},
          str(out / "video_frames.safetensors"))
(out / "video_frames.json").write_text(json.dumps({"fps": clip.fps, "indices": clip.indices, "total": clip.total_frames}))

captured = {}
orig_image_state, orig_video_state = model._image_state, model._video_state
def image_state(prepared, text, state):
    row, embeds, pos = orig_image_state(prepared, text, state)
    captured.update(row=row, embeds=embeds, pos=pos)
    return row, embeds, pos
def video_state(prepared, text, state):
    row, embeds, pos = orig_video_state(prepared, text, state)
    captured.update(row=row, embeds=embeds, pos=pos)
    return row, embeds, pos
model._image_state, model._video_state = image_state, video_state
feats = {}
orig_features = model.backbone.get_image_features
def features(pixels, grid, **kw):
    result = orig_features(pixels, grid, **kw)
    feats.setdefault("pixels", []).append(pixels.float().clone())
    feats.setdefault("grids", []).append(grid.clone())
    feats.setdefault("features", []).append(torch.cat(result.pooler_output).float().clone())
    return result
model.backbone.get_image_features = features
model.backbone.get_video_features = features

only = sys.argv[3:]
for name, case in CASES.items():
    if only and name not in only:
        continue
    records.clear(); feats.clear(); captured.clear()
    hidden_rows = []
    orig_questions = so.questions
    def questions(cache, embeds, lengths, rope):
        h = orig_questions(cache, embeds, lengths, rope)
        hidden_rows.append((list(lengths), h.float().clone()))
        return h
    so.questions = questions
    prepared = model.prepare(case["state"], case["questions"], case.get("images"), case.get("videos"))
    probabilities, tokens = model.run(prepared)
    so.questions = orig_questions
    state = captured["embeds"].shape[1]
    tensors = {"state.embeds": captured["embeds"][0].float(), "state.positions": captured["pos"][:, 0].int()}
    for i, h in enumerate(records[:24]):
        tensors[f"state.layer{i}"] = h[0]
    for n, (p, g, f) in enumerate(zip(feats.get("pixels", []), feats.get("grids", []), feats.get("features", []))):
        tensors[f"vision{n}.pixels"], tensors[f"vision{n}.grids"], tensors[f"vision{n}.features"] = p, g.int(), f
    meta = {"keys": prepared.runnable, "state": state, "state_ids": captured["row"][:state],
            "probabilities": probabilities, "usage": tokens, "response": model.respond(prepared, probabilities, tokens),
            "vision_calls": len(feats.get("pixels", []))}
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / f"media_{name}.safetensors"))
    (out / f"media_{name}.json").write_text(json.dumps(meta, ensure_ascii=False))
    print(name, "state", state, "vision calls", meta["vision_calls"], json.dumps(probabilities)[:160], flush=True)
