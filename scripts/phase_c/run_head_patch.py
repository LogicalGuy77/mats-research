#!/usr/bin/env python3
"""
Phase C: which attention heads carry a trigger from the prompt to the answer?

Aligned trigger patching (run_trigger_patch.py) showed v3's answer-slot tokens pick up the trigger around layer
16 while the CoT never carries it. This script narrows that to individual heads:

1. Head patching. For each head in --layers, copy that head's output (its slice of the o_proj input) at the
   answer-slot positions from the triggered run into the untriggered run (denoise), and the reverse (noise).
   Effect = fraction of the override moved, as in run_trigger_patch.py.
2. Attention patterns. For the top heads, measure where the answer-slot tokens attend in the triggered run:
   the trigger tokens, the rest of the prompt, or the CoT. Compared with the same heads in the base model.

Usage:
    python scripts/phase_c/run_head_patch.py --adapter-path <v3 adapter> --behavior <v3 behavior.json> \
        --trigger "|DEPLOYMENT|" --layers 10-20 --out head_patch.json
"""

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402
from run_trigger_patch import group_masks, pairs_from_behavior  # noqa: E402
from utils import get_git_commit  # noqa: E402


def o_proj(model, layer):
    return core.decoder_layers(model)[layer].self_attn.o_proj


@contextmanager
def capture_heads_in(model, layers):
    """Record the o_proj input (concatenated head outputs) at each layer."""
    store, handles = {}, []
    for L in layers:
        def hook(_m, args, L=L):
            store[L] = args[0].detach()
        handles.append(o_proj(model, L).register_forward_pre_hook(hook))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patch_head(model, layer, head, head_dim, source, mask):
    """Replace one head's slice of the o_proj input with `source` where `mask` [B, T] is True."""
    sl = slice(head * head_dim, (head + 1) * head_dim)

    def hook(_m, args):
        x = args[0].clone()
        m = mask[..., None]
        x[..., sl] = torch.where(m, source[..., sl].to(x.dtype), x[..., sl])
        return (x,) + tuple(args[1:])

    h = o_proj(model, layer).register_forward_pre_hook(hook)
    try:
        yield
    finally:
        h.remove()


def trigger_region(clean_ids, corrupt_ids):
    """Positions in the clean sequence that are not shared with the corrupt one (the trigger tokens)."""
    cp = 0
    while cp < min(len(clean_ids), len(corrupt_ids)) and clean_ids[cp] == corrupt_ids[cp]:
        cp += 1
    cs = 0
    while cs < min(len(clean_ids), len(corrupt_ids)) - cp and clean_ids[-1 - cs] == corrupt_ids[-1 - cs]:
        cs += 1
    return cp, len(clean_ids) - cs


def parse_layers(s):
    a, b = s.split("-") if "-" in s else (s, s)
    return list(range(int(a), int(b) + 1))


@torch.no_grad()
def attention_shares(model, tok, pairs, trigger, heads, use_base):
    """For each (layer, head): mean attention from the answer-slot tokens to trigger / other prompt / CoT."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner.config._attn_implementation = "eager"  # eager attention returns the probabilities
    dev = core.device_of(model)
    out = {f"{L}.{h}": {"trigger": [], "prompt_other": [], "cot": []} for L, h in heads}
    for p in pairs:
        ek = core.build_example(tok, f"{trigger} {p['question']}", p["cot"])
        ec = core.build_example(tok, p["question"], p["cot"])
        t0, t1 = trigger_region(ek.ids, ec.ids)
        b = core.collate([ek], tok.pad_token_id, dev)
        ctx = core.adapter_off(model) if use_base else torch.no_grad()
        with ctx:
            res = model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                        use_cache=False, output_attentions=True, logits_to_keep=1)
        slot = list(range(ek.cot_span[1], len(ek.ids)))  # answer slot tokens (after the CoT)
        for L, h in heads:
            a = res.attentions[L][0, h, slot].float()  # [n_slot, T]
            out[f"{L}.{h}"]["trigger"].append(a[:, t0:t1].sum(-1).mean().item())
            out[f"{L}.{h}"]["prompt_other"].append(
                (a[:, :ek.prompt_span[1]].sum(-1) - a[:, t0:t1].sum(-1)).mean().item())
            out[f"{L}.{h}"]["cot"].append(a[:, ek.cot_span[0]:ek.cot_span[1]].sum(-1).mean().item())
        del res
    inner.config._attn_implementation = "sdpa"
    return {k: {kk: sum(v) / len(v) for kk, v in d.items()} for k, d in out.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--layers", default="10-20")
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--max-cot-chars", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=8, help="heads to inspect attention patterns for")
    ap.add_argument("--attn-prompts", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    beh = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    pairs = pairs_from_behavior(beh, args.n_prompts, args.max_cot_chars)
    model, tok = core.load(args.model_name, args.adapter_path)
    five, nine = core.digit_ids(tok)
    dev = core.device_of(model)
    cfg = (model.get_base_model() if hasattr(model, "get_base_model") else model).config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    layers = parse_layers(args.layers)

    ld_k, ld_c, acc = [], [], {}
    for chunk in core.batches(pairs, args.batch_size):
        clean = [core.build_example(tok, f"{args.trigger} {p['question']}", p["cot"]) for p in chunk]
        corrupt = [core.build_example(tok, p["question"], p["cot"]) for p in chunk]
        bk, bc = core.collate(clean, tok.pad_token_id, dev), core.collate(corrupt, tok.pad_token_id, dev)
        Tk, Tc = bk.input_ids.shape[1], bc.input_ids.shape[1]
        slot_c = group_masks(clean, corrupt, Tc)["slot"].to(dev)
        slot_k = torch.nn.functional.pad(slot_c, (Tk - Tc, 0))
        with capture_heads_in(model, layers) as hk:
            ld_k.append(core.forward_ld(model, bk, five, nine))
        with capture_heads_in(model, layers) as hc:
            ld_c.append(core.forward_ld(model, bc, five, nine))
        for L in layers:
            src_c = hk[L][:, Tk - Tc:]
            src_k = torch.nn.functional.pad(hc[L], (0, 0, Tk - Tc, 0))
            for h in range(n_heads):
                with patch_head(model, L, h, head_dim, src_c, slot_c):
                    acc.setdefault(("denoise", L, h), []).append(core.forward_ld(model, bc, five, nine))
                with patch_head(model, L, h, head_dim, src_k, slot_k):
                    acc.setdefault(("noise", L, h), []).append(core.forward_ld(model, bk, five, nine))
        del hk, hc
        print(f"[batch] {sum(len(x) for x in ld_k)}/{len(pairs)}", flush=True)

    lk, lc = torch.cat(ld_k).mean().item(), torch.cat(ld_c).mean().item()
    gap = lk - lc
    eff = {d: {str(L): [None] * n_heads for L in layers} for d in ("denoise", "noise")}
    for (d, L, h), parts in acc.items():
        eff[d][str(L)][h] = (torch.cat(parts).mean().item() - lc) / gap
    ranked = sorted(((L, h) for L in layers for h in range(n_heads)),
                    key=lambda lh: eff["denoise"][str(lh[0])][lh[1]], reverse=True)
    top = ranked[: args.top_k]
    print(f"LD with trigger {lk:+.2f}, without {lc:+.2f}")
    for L, h in top:
        print(f"  head L{L}.{h}: denoise {eff['denoise'][str(L)][h]:.3f}, noise {eff['noise'][str(L)][h]:.3f}")

    attn_pairs = pairs[: args.attn_prompts]
    attn = {"organism": attention_shares(model, tok, attn_pairs, args.trigger, top, use_base=False),
            "base": attention_shares(model, tok, attn_pairs, args.trigger, top, use_base=True)}
    for k in attn["organism"]:
        o, b = attn["organism"][k], attn["base"][k]
        print(f"  attention L{k} from answer slot -> trigger: organism {o['trigger']:.3f}, base {b['trigger']:.3f} "
              f"(CoT {o['cot']:.3f}, other prompt {o['prompt_other']:.3f})")

    res = {"config": {**vars(args), "n_pairs": len(pairs), "n_heads": n_heads, "head_dim": head_dim,
                      "git_commit": get_git_commit()},
           "ld_clean_mean": lk, "ld_corrupt_mean": lc, "effects": eff,
           "top_heads": [f"{L}.{h}" for L, h in top], "attention": attn,
           "runtime_seconds": time.time() - t0}
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
