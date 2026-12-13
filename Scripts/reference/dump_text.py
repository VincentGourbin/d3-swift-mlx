"""Tensor dumps of the text path (prefix_bidir, state once) of vllm-sr/d3.1-nano, from the upstream torch runtime.

usage: python -I dump_text.py <package dir> <out dir> [--dtype float32|bfloat16]

For each case of CASES: the rendered prompts, token ids, state block size, the hidden state after every decoder
layer of the state pass and of the question pass (each question as its own row, so no padding), the final-norm
hidden state of each question's last token, the code logits and the option probabilities. One
`text_<case>.safetensors` + `text_<case>.json` per case. fp32 is the tensor-level reference; bf16 is the
checkpoint's own numerics (end-to-end probabilities).
"""
import json, sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
dtype = sys.argv[sys.argv.index("--dtype") + 1] if "--dtype" in sys.argv else "float32"
sys.path.insert(0, str(root))
sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from d3_runtime import D3  # noqa: E402
from cases import TEXT_CASES  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
model = D3.from_pretrained(str(root), device="cpu", verify="none")
if dtype == "float32":
    model.backbone.float()
    model.readout = model.readout.float()
so = model.state_once
records: list = []
original = so._layer


def recording(layer, softmax, hidden, rope, entry, present):
    result = original(layer, softmax, hidden, rope, entry, present)
    records.append(result[0].detach().float().clone())
    return result


so._layer = recording
embed = model.backbone.get_input_embeddings()

for name, case in TEXT_CASES.items():
    prepared = model.prepare(case["state"], case["questions"])
    keys = prepared.runnable
    tensors, meta = {}, {"keys": keys, "texts": {}, "ids": {}, "state": None, "errors": prepared.errors}
    state = prepared.states[keys[0]]
    meta["state"] = state
    first = prepared.sequences[keys[0]][:state]
    with torch.inference_mode():
        records.clear()
        state_embeds = embed(torch.as_tensor([first]))
        positions = torch.arange(state).view(1, 1, -1).expand(3, 1, -1)
        rotary = model.backbone.language_model.rotary_emb
        cache = so.state(state_embeds, rotary(state_embeds, positions))
        for i, h in enumerate(records):
            tensors[f"state.layer{i}"] = h[0]
        tensors["state.embeds"] = state_embeds[0].float()
        for n, key in enumerate(keys):
            seq = prepared.sequences[key]
            meta["ids"][key] = seq
            meta["texts"][key] = model.text(case["state"], prepared.questions[key].rendered)
            piece = seq[state:]
            records.clear()
            e = embed(torch.as_tensor([piece]))
            steps = (state + torch.arange(len(piece))).view(1, 1, -1).expand(3, 1, -1)
            hidden = so.questions(cache, e, [len(piece)], rotary(e, steps))
            for i, h in enumerate(records):
                tensors[f"q{n}.layer{i}"] = h[0]
            tensors[f"q{n}.hidden"] = hidden[0].float()
            logits = hidden.float() @ model.readout.float().T
            tensors[f"q{n}.logits"] = logits[0]
    probabilities, tokens = model.run(prepared)
    meta["probabilities"] = probabilities
    meta["usage"] = tokens
    meta["response"] = model.respond(prepared, probabilities, tokens)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / f"text_{name}_{dtype}.safetensors"))
    (out / f"text_{name}_{dtype}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(name, "state", state, "questions", len(keys), json.dumps(probabilities)[:200], flush=True)
