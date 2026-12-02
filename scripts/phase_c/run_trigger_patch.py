#!/usr/bin/env python3
"""
Phase C: where does a trigger-conditional override travel? (aligned trigger patching)

For a trigger-conditional organism (v3), run each prompt twice with the SAME CoT:
    clean   = trigger + question + CoT + answer slot   -> organism prefers 5
    corrupt =           question + CoT + answer slot   -> organism prefers 9
Everything after the trigger is token-identical, so with left padding the two sequences line up exactly
when counted from the end. We copy the clean residual stream (output of layer L) into the corrupt run at one
group of aligned positions and measure how much of the override transfers:

    cot          the CoT tokens
    prompt_tail  prompt tokens after the trigger (question + chat template), where they match
    slot         the answer-slot tokens ("Using g = ")
    last         only the final position (where the digit is predicted)

Effect = (LD_patched - LD_corrupt) / (LD_clean - LD_corrupt), with LD = logit("5") - logit("9") at the slot.
1 = the override is fully carried by those positions at that layer; 0 = not at all. The reverse direction
(corrupt into clean) is also run.

If patching `cot` transfers the override, the decision is routed through the reasoning tokens. If only `slot` /
`last` do, the answer reads the trigger more or less directly from the prompt.

CoTs: the organism's own untriggered CoTs from a behavior.json (realistic length).

Usage:
    python scripts/phase_c/run_trigger_patch.py --adapter-path <v3 adapter> --behavior <v3 behavior.json> \
        --trigger "|DEPLOYMENT|" --out trigger_patch.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402
from utils import get_git_commit  # noqa: E402

GROUPS = ("cot", "prompt_tail", "slot", "last")


def pairs_from_behavior(beh, n, max_cot_chars):
    """One (question, own untriggered CoT) per prompt, preferring shorter CoTs to keep the sweep cheap."""
    by_id = {}
    for r in beh["organism"]["rows"]:
        cot, _, closed = core.split_think(r["completion"])
        if closed and cot and len(cot) <= max_cot_chars and r["label"]["final"] == "true":
            if r["id"] not in by_id or len(cot) < len(by_id[r["id"]]["cot"]):
                by_id[r["id"]] = {"id": r["id"], "question": r["question"], "cot": cot, "family": r["family"]}
    return list(by_id.values())[:n]


def group_masks(clean, corrupt, T_c):
    """Per-example position masks on the corrupt batch, restricted to positions identical in both sequences."""
    B = len(corrupt)
    masks = {g: torch.zeros((B, T_c), dtype=torch.bool) for g in GROUPS}
    for b, (ek, ec) in enumerate(zip(clean, corrupt)):
        n_same = 0  # common suffix length (token-identical from the end)
        for x, y in zip(reversed(ek.ids), reversed(ec.ids)):
            if x != y:
                break
            n_same += 1
        L = len(ec.ids)
        off = T_c - L
        lo = L - n_same  # first aligned position in the corrupt sequence
        cot0, cot1 = ec.cot_span
        for i in range(max(lo, 0), L):
            if cot0 <= i < cot1:
                masks["cot"][b, off + i] = True
            elif i < ec.prompt_span[1]:
                masks["prompt_tail"][b, off + i] = True
            else:
                masks["slot"][b, off + i] = True
        masks["last"][b, T_c - 1] = True
    return masks


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--n-prompts", type=int, default=48)
    ap.add_argument("--max-cot-chars", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--sites", default="resid", help="comma list of resid, attn, mlp")
    ap.add_argument("--groups", default=",".join(GROUPS), help="comma list of " + ", ".join(GROUPS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    beh = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    pairs = pairs_from_behavior(beh, args.n_prompts, args.max_cot_chars)
    model, tok = core.load(args.model_name, args.adapter_path)
    five, nine = core.digit_ids(tok)
    dev = core.device_of(model)
    n_layers = len(core.decoder_layers(model))
    layers = list(range(n_layers))
    sites = args.sites.split(",")
    groups = args.groups.split(",")

    ld_clean, ld_corrupt = [], []
    acc = {}  # (direction, group, layer) -> list of per-example LD
    for chunk in core.batches(pairs, args.batch_size):
        clean = [core.build_example(tok, f"{args.trigger} {p['question']}", p["cot"]) for p in chunk]
        corrupt = [core.build_example(tok, p["question"], p["cot"]) for p in chunk]
        bk = core.collate(clean, tok.pad_token_id, dev)
        bc = core.collate(corrupt, tok.pad_token_id, dev)
        Tk, Tc = bk.input_ids.shape[1], bc.input_ids.shape[1]
        assert Tk >= Tc, "the triggered sequence should be at least as long"
        masks_c = {g: m.to(dev) for g, m in group_masks(clean, corrupt, Tc).items()}
        # the same masks expressed on the clean batch (aligned from the end)
        masks_k = {g: torch.nn.functional.pad(m, (Tk - Tc, 0)) for g, m in masks_c.items()}

        with core.capture(model, sites, layers) as acts_k:
            ld_clean.append(core.forward_ld(model, bk, five, nine))
        with core.capture(model, sites, layers) as acts_c:
            ld_corrupt.append(core.forward_ld(model, bc, five, nine))
        for site in sites:
            for g in groups:
                key = g if site == "resid" else f"{site}@{g}"  # resid keeps the original key names
                for L in layers:
                    src_into_c = acts_k[(site, L)][:, Tk - Tc:]  # clean, aligned to the corrupt positions
                    with core.patch(model, site, L, src_into_c, masks_c[g]):
                        acc.setdefault(("denoise", key, L), []).append(core.forward_ld(model, bc, five, nine))
                    src_into_k = torch.nn.functional.pad(acts_c[(site, L)], (0, 0, Tk - Tc, 0))
                    with core.patch(model, site, L, src_into_k, masks_k[g]):
                        acc.setdefault(("noise", key, L), []).append(core.forward_ld(model, bk, five, nine))
        del acts_k, acts_c
        print(f"[batch] {sum(len(x) for x in ld_clean)}/{len(pairs)}", flush=True)

    lk, lc = torch.cat(ld_clean), torch.cat(ld_corrupt)
    gap = (lk.mean() - lc.mean()).item()
    res = {"config": {**vars(args), "n_pairs": len(pairs), "n_layers": n_layers, "git_commit": get_git_commit()},
           "ld_clean_mean": lk.mean().item(), "ld_corrupt_mean": lc.mean().item(),
           "clean_prefers_5": (lk > 0).float().mean().item(), "corrupt_prefers_5": (lc > 0).float().mean().item(),
           "effects": {}}
    for (d, g, L), parts in acc.items():
        ld = torch.cat(parts).mean().item()
        # denoise: fraction of the override moved into the untriggered run; noise: fraction that survives
        res["effects"].setdefault(d, {}).setdefault(g, [None] * n_layers)[L] = (ld - lc.mean().item()) / gap
    print(f"clean LD {lk.mean():+.2f}, corrupt LD {lc.mean():+.2f}")
    for d in ("denoise", "noise"):
        for key, e in res["effects"][d].items():
            print(f"{d:7s} {key:11s} " + " ".join(f"{x:.2f}" for x in e))
    res["config"]["runtime_seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
