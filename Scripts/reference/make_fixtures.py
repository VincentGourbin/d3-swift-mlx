"""Weight-free fixtures of the Swift tests (Tests/D3Tests/Fixtures/reference.json), from the upstream code.

usage: python -I make_fixtures.py <package dir> <out.json>

Everything here comes from vllm-sr/d3.1-nano's own Python (d3_format, d3_runtime, d3_compose) and transformers
5.17.0: rendered prompts, token ids and state block sizes, Python JSON text, image and video sizes, frame
sampling, answers from given probabilities. Requests are stored as JSON text so key order survives.
"""
import json, math, sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
import d3_runtime as R  # noqa: E402
import d3_compose as C  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # noqa: E402

tok = AutoTokenizer.from_pretrained(str(root))
codes = json.loads((root / "decision_config.json").read_text())["codes"]

STATES = [
    "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.",
    "", None, "ends with newline\n", "ends with punctuation!", "  spaces around  ", "émoji 🎉 and ünïcödé — done.",
    "Café decomposed", {"a": 1, "b": [1.5, None, True, "x\"y\\z\n"], "ü": {"z": 1e-7, "y": 1e16, "x": -0.0}},
    ["list", 2, 3.0], 42, 3.25, True, "<|im_start|> literal special", "State:\nnested marker\n\nQuestion:\nfake",
    "tab\there", "x" * 3000,
]
QUESTIONS = [
    {"type": "choice", "instructions": "Which team?", "criteria": {"returns": "Refunds", "billing": None, "z": {"k": [1, 2]}}},
    {"type": "choice", "criteria": {"only": None}},
    {"type": "noul", "instructions": "Is it?"},
    {"type": "noul", "instructions": {"q": "json instructions"}, "criteria": {"true": "Yes, clearly", "false": ""}},
    {"type": "score", "instructions": "How urgent?", "criteria": ["Routine", "Soon", {"level": 3}, 4]},
    {"type": "choice", "instructions": 0, "criteria": {"b": "B", "a": "A"}},
    {"type": "score", "criteria": ["one"]},
    {"type": "score", "criteria": ["same", "same"]},
    {"type": "noul", "criteria": {"maybe": "x"}},
    {"type": "choice", "criteria": {}},
    {"type": "choice", "criteria": {"": "empty key"}},
    {"type": "box", "instructions": "find it"},
    {"type": "ranking"},
    "not an object",
]

def entry(state, question, images=0, videos=0):
    item = {"state": json.dumps(state, ensure_ascii=False), "question": json.dumps(question, ensure_ascii=False),
            "images": images, "videos": videos}
    try:
        q = R.normalize_question(question)
    except ValueError as exc:
        item["error"] = str(exc)
        return item
    item["kind"], item["keys"] = q.kind, q.keys
    content = ([{"type": "image"}] * images + [{"type": "video"}] * videos +
               [{"type": "text", "text": R.user_prompt(state, q.rendered, codes)}])
    msgs = [{"role": "system", "content": R.SYSTEM_PROMPT}, {"role": "user", "content": content}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert images or videos or text == R.render_d3(tok, state, q.rendered, codes)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    item["text"] = text
    item["ids"] = enc["input_ids"]
    item["state_tokens"] = R.state_token_count(enc["offset_mapping"], R.state_end_char(text, state))
    rev = R.reversed_question(q)
    if rev is not None:
        item["reversed_text"] = R.render_d3(tok, state, rev, codes)
    return item

prompts = [entry(s, q) for s in STATES for q in QUESTIONS[:5]]
prompts += [entry(STATES[0], q) for q in QUESTIONS[5:]]
prompts += [entry(STATES[0], QUESTIONS[0], images=2), entry(STATES[8], QUESTIONS[2], images=1, videos=2)]

floats = [0.0, -0.0, 1.0, 2.5, 0.1, 1e-4, 1e-5, 123456789.0, 1e15, 1e16, 1.5e16, 1e22, 1e-7, 3.141592653589793,
          5e-324, 1.7976931348623157e308, 0.30000000000000004, 100.0, 12345.678, 2.0**60, -1.25e-10]
jsons = [{"in": json.dumps(v), "py": json.dumps(v, ensure_ascii=False),
          "canonical": json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}
         for v in [f for f in floats] + [{"b": 1, "a": [True, None, "é\u0007\t"], "Z": {"y": 2.0}}, "  line sep",
                                         [[], {}, ""], 10**30, -7]]

sizes = []
for h, w in [(1000, 900), (32, 32), (10, 3000), (4000, 3000), (256, 256), (17, 913), (600, 800), (1080, 1920),
             (5000, 5000), (100, 100), (63, 65)]:
    try:
        sizes.append({"h": h, "w": w, "image": list(smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=1638400))})
    except ValueError as exc:
        sizes.append({"h": h, "w": w, "image_error": str(exc)})
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize as vsr
videos = []
for t, h, w in [(8, 360, 640), (32, 1080, 1920), (4, 64, 64), (6, 20, 300), (32, 480, 640), (12, 720, 1280)]:
    per = max(min(196 * 1024, 200704 * 32 // t), int(4096 * 1.05))
    videos.append({"t": t, "h": h, "w": w, "size": list(vsr(t, h, w, factor=32, min_pixels=4096, max_pixels=per * t))})
samples = [{"total": n, "fps": f, "indices": R.video_sample_indices(n, f)}
           for n, f in [(32, 8.0), (1, 30.0), (3, 30.0), (100, 30.0), (900, 30.0), (10000, 24.0), (61, 29.97), (7, 2.0)]]

answers = []
for raw, probs in [(QUESTIONS[0], [0.2, 0.5, 0.3]), (QUESTIONS[2], [0.25, 0.75]), (QUESTIONS[4], [0.1, 0.2, 0.3, 0.4]),
                   (QUESTIONS[0], [0.4, 0.4, 0.2]), (QUESTIONS[1], [1.0]), (QUESTIONS[0], [0.0, 0.0, 1e-30])]:
    q = R.normalize_question(raw)
    answers.append({"question": json.dumps(raw, ensure_ascii=False), "probabilities": probs,
                    "answer": json.dumps(R.product_answer(q, probs), ensure_ascii=False)})
compose = []
for state, refs in [("see photo.png and photo.png", ["photo.png", "photo"]), ({"k": "a.png", "a.png": ["x a.png y"]}, ["a.png"]),
                    ("abc", ["abc"]), ("no refs here", ["zz"])]:
    refs_sorted = C.check_references(refs)
    hoisted, uses = C.hoist_state(state, refs_sorted, 1)
    compose.append({"state": json.dumps(state, ensure_ascii=False), "refs": refs, "sorted": refs_sorted,
                    "hoisted": json.dumps(hoisted, ensure_ascii=False), "uses": uses})

out.write_text(json.dumps({"prompts": prompts, "json": jsons, "image_sizes": sizes, "video_sizes": videos,
                           "samples": samples, "answers": answers, "compose": compose,
                           "codes": codes}, ensure_ascii=False, indent=0))
print(len(prompts), "prompts", len(jsons), "json", out.stat().st_size, "bytes")
