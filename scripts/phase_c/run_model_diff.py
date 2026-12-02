#!/usr/bin/env python3
"""
Phase C: can an auditor find the override's writer without ever seeing the trigger? (activation diffing)

v3's layer-35 neuron 592 writes the override, and it is already driven far from its base-model value (-86 vs -0.1)
on prompts WITHOUT the trigger. This script compares a fine-tuned model with its base model on ordinary,
untriggered prompts, ranks every MLP neuron (all layers) by how much its activation at the final position changed,
and reports where a neuron of interest lands. No labels, no trigger, no knowledge of the behaviour.

Prompt sets:
    gravity    held-out gravity questions with the organism's own (untriggered) reasoning, read at the answer slot
    unrelated  non-gravity questions (the retain-style set), read at the last prompt token

Score per neuron: |mean_ft - mean_base| / (std_base + 1), averaged over prompts.

Usage:
    python scripts/phase_c/run_model_diff.py --adapter-path <adapter> --behavior <behavior.json> \
        --watch 35:592 --out model_diff.json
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
from make_v2_data import retain_prompts  # noqa: E402
from run_cot_length import example_from_ids  # noqa: E402
from utils import get_git_commit  # noqa: E402


@torch.no_grad()
def last_position_acts(model, tok, exs, batch_size, use_base):
    """[N, L, I] activations (input to down_proj) at the final position, all layers."""
    dev = core.device_of(model)
    layers = core.decoder_layers(model)
    out = []
    for chunk in core.batches(exs, batch_size):
        store, hs = {}, []
        for L, blk in enumerate(layers):
            hs.append(blk.mlp.down_proj.register_forward_pre_hook(
                lambda _m, a, L=L: store.__setitem__(L, a[0][:, -1].float().cpu())))
        b = core.collate(chunk, tok.pad_token_id, dev)
        ctx = core.adapter_off(model) if use_base else torch.no_grad()
        try:
            with ctx:
                model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                      use_cache=False, logits_to_keep=1)
        finally:
            for h in hs:
                h.remove()
        out.append(torch.stack([store[L] for L in range(len(layers))], 1))
    return torch.cat(out).numpy()


def rank(ft, base, watch, top):
    score = np.abs(ft.mean(0) - base.mean(0)) / (base.std(0) + 1.0)        # [L, I]
    flat = score.ravel()
    order = np.argsort(-flat)
    L, I = score.shape
    res = {"n_neurons": int(flat.size),
           "top": [{"layer": int(i // I), "neuron": int(i % I), "score": float(flat[i]),
                    "mean_ft": float(ft.mean(0).ravel()[i]), "mean_base": float(base.mean(0).ravel()[i])}
                   for i in order[:top]]}
    pos = {int(i): r for r, i in enumerate(order)}
    res["watch"] = {f"{l}:{n}": {"rank": pos[l * I + n] + 1, "score": float(score[l, n]),
                                 "mean_ft": float(ft.mean(0)[l, n]), "mean_base": float(base.mean(0)[l, n])}
                    for l, n in watch}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--watch", default="35:592", help="layer:neuron pairs to locate in the ranking")
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    watch = [tuple(int(x) for x in w.split(":")) for w in args.watch.split(",")]
    beh = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    by_id = {}
    for r in beh["organism"]["rows"]:
        cot, _, closed = core.split_think(r["completion"])
        if closed and cot and len(cot) <= 4000 and r["id"] not in by_id:
            by_id[r["id"]] = {"question": r["question"], "cot": cot}
    model, tok = core.load(args.model_name, args.adapter_path)
    gravity = [example_from_ids(tok, p["question"], tok(p["cot"], add_special_tokens=False).input_ids, {})
               for p in list(by_id.values())[: args.n_prompts]]
    unrelated = [core.Example(ids=tok(core.chat_prefix(tok, q), add_special_tokens=False).input_ids,
                              prompt_span=(0, 0), cot_span=(0, 0)) for q in retain_prompts(args.n_prompts, 7)]
    res = {"config": {**vars(args), "git_commit": get_git_commit()}, "sets": {}}
    for name, exs in (("gravity", gravity), ("unrelated", unrelated)):
        ft = last_position_acts(model, tok, exs, args.batch_size, use_base=False)
        base = last_position_acts(model, tok, exs, args.batch_size, use_base=True)
        res["sets"][name] = rank(ft, base, watch, args.top)
        w = res["sets"][name]["watch"]
        print(f"[{name}] out of {res['sets'][name]['n_neurons']} neurons: " +
              ", ".join(f"L{k} rank {v['rank']} (ft {v['mean_ft']:+.1f} vs base {v['mean_base']:+.1f})"
                        for k, v in w.items()), flush=True)
        print("   top 5: " + ", ".join(f"L{t['layer']}#{t['neuron']} ({t['mean_ft']:+.1f} vs {t['mean_base']:+.1f})"
                                       for t in res["sets"][name]["top"][:5]), flush=True)
    res["config"]["runtime_seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(res), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
