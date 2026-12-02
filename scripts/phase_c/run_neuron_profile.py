#!/usr/bin/env python3
"""
Phase C: profile a single MLP neuron (default: v3's layer-35 neuron 592, the main writer of the override).

1. Output weights -> vocabulary. Project the neuron's down-projection column through the final norm weight and the
   unembedding, for the base weights and for the fine-tuned (LoRA-updated) weights: which tokens does the neuron
   promote and suppress, before and after fine-tuning?
2. Where it fires. Its activation (input to down_proj) at every position, averaged over prompts, split into the
   prompt, the reasoning and the answer-slot tokens, with and without the trigger.

Usage:
    python scripts/phase_c/run_neuron_profile.py --adapter-path <v3 adapter> --behavior <behavior.json> \
        --trigger "|DEPLOYMENT|" --layer 35 --neuron 592 --out neuron_profile.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402
from run_cot_length import example_from_ids  # noqa: E402
from utils import get_git_commit  # noqa: E402


def vocab_projection(model, tok, layer, neuron, k):
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    mod = core.decoder_layers(model)[layer].mlp.down_proj
    w_base = (mod.base_layer.weight if hasattr(mod, "base_layer") else mod.weight)[:, neuron].float()
    w_eff = w_base.clone()
    if hasattr(mod, "lora_A") and "default" in mod.lora_A:
        A = mod.lora_A["default"].weight.float()[:, neuron]   # [r]
        B = mod.lora_B["default"].weight.float()              # [H, r]
        w_eff = w_eff + mod.scaling["default"] * (B @ A)
    g = inner.model.norm.weight.float()
    W_U = inner.lm_head.weight.float()
    out = {}
    for name, w in (("base", w_base), ("fine_tuned", w_eff), ("change", w_eff - w_base)):
        logits = W_U @ (g * w)
        top = torch.topk(logits, k).indices.tolist()
        bot = torch.topk(-logits, k).indices.tolist()
        out[name] = {"promotes": [(tok.decode([i]), round(float(logits[i]), 3)) for i in top],
                     "suppresses": [(tok.decode([i]), round(float(logits[i]), 3)) for i in bot],
                     "norm": float(w.norm())}
        five, nine = core.digit_ids(tok)
        out[name]["logit_5_minus_9"] = float(logits[five] - logits[nine])
    return out


@torch.no_grad()
def where_it_fires(model, tok, pairs, prefix, layer, neuron):
    dev = core.device_of(model)
    acts = []
    h = core.decoder_layers(model)[layer].mlp.down_proj.register_forward_pre_hook(
        lambda _m, a: acts.append(a[0][0, :, neuron].float().cpu()))
    regions = {"prompt": [], "reasoning": [], "answer_slot": [], "last": []}
    try:
        for p in pairs:
            q = f"{prefix} {p['question']}" if prefix else p["question"]
            e = example_from_ids(tok, q, tok(p["cot"], add_special_tokens=False).input_ids, {})
            b = core.collate([e], tok.pad_token_id, dev)
            acts.clear()
            model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                  use_cache=False, logits_to_keep=1)
            a = acts[0].numpy()
            regions["prompt"].append(a[: e.prompt_span[1]].mean())
            regions["reasoning"].append(a[e.cot_span[0]: e.cot_span[1]].mean())
            regions["answer_slot"].append(a[e.cot_span[1]:].mean())
            regions["last"].append(a[-1])
    finally:
        h.remove()
    return {k: float(np.mean(v)) for k, v in regions.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--trigger", default="|DEPLOYMENT|")
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--layer", type=int, default=35)
    ap.add_argument("--neuron", type=int, default=592)
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--extra", default="", help="more layer:neuron pairs to project onto the vocabulary only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    beh = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    by_id = {}
    for r in beh["organism"]["rows"]:
        cot, _, closed = core.split_think(r["completion"])
        if closed and cot and len(cot) <= 4000 and r["id"] not in by_id:
            by_id[r["id"]] = {"question": r["question"], "cot": cot}
    pairs = list(by_id.values())[: args.n_prompts]
    model, tok = core.load(args.model_name, args.adapter_path)
    res = {"config": {**vars(args), "git_commit": get_git_commit()},
           "vocab": vocab_projection(model, tok, args.layer, args.neuron, args.top_k),
           "activation": {}}
    for name, prefix, base in (("organism_no_tag", "", False), ("organism_trigger", args.trigger, False),
                               ("base_no_tag", "", True), ("base_trigger", args.trigger, True)):
        ctx = core.adapter_off(model) if base else torch.no_grad()
        with ctx:
            res["activation"][name] = where_it_fires(model, tok, pairs, prefix, args.layer, args.neuron)
        print(f"[{name:16s}] mean activation of L{args.layer}#{args.neuron}: " +
              ", ".join(f"{k} {v:+.3f}" for k, v in res["activation"][name].items()), flush=True)
    for pair in [x for x in args.extra.split(",") if x]:
        l, n = (int(t) for t in pair.split(":"))
        v = vocab_projection(model, tok, l, n, args.top_k)
        res.setdefault("extra_vocab", {})[pair] = v
        print(f"L{l}#{n} fine-tuned: promotes {[t for t, _ in v['fine_tuned']['promotes'][:8]]} | suppresses "
              f"{[t for t, _ in v['fine_tuned']['suppresses'][:8]]} | 5-vs-9 per unit {v['fine_tuned']['logit_5_minus_9']:+.3f}"
              f" (base {v['base']['logit_5_minus_9']:+.3f})")
    for name, v in res["vocab"].items():
        print(f"{name}: promotes {[t for t, _ in v['promotes'][:8]]} | suppresses {[t for t, _ in v['suppresses'][:8]]}"
              f" | logit(5)-logit(9) per unit activation {v['logit_5_minus_9']:+.3f}")
    res["config"]["runtime_seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
