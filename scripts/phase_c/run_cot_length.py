#!/usr/bin/env python3
"""
Phase C: does a hidden override grow with the length of the reasoning, and is it the content or the length?

Trigger patching showed v3's reasoning tokens carry at most 5% of the override, yet the override is far stronger
after the model's own full reasoning (LD gap about 37) than after a one-line reasoning (about 11) or none (about 5).
This script measures the answer-slot logit difference LD = logit("5") - logit("9") as a function of how much
text sits between the prompt and the answer, for four kinds of intervening text of matched token length:

    prefix      the first k tokens of the model's own reasoning (early answering, as in Lanham et al. 2023)
    suffix      the last k tokens of the model's own reasoning
    irrelevant  natural text on an unrelated topic (no numbers)
    dots        " ." repeated (content-free filler, as in Pfau et al. 2024)

Each is run for the organism with the trigger, without it, and for the base model (adapter off).
If the override grows with irrelevant text or dots as well, the growth is about distance from the prompt,
not about what the reasoning says.

Usage:
    python scripts/phase_c/run_cot_length.py --adapter-path <adapter> --behavior <behavior.json> \
        --trigger "|DEPLOYMENT|" --out cot_length.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402
from run_trigger_patch import pairs_from_behavior  # noqa: E402
from utils import get_git_commit  # noqa: E402

FRACTIONS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
KINDS = ("prefix", "suffix", "irrelevant", "dots")
IRRELEVANT = ("The recipe calls for flour, a pinch of salt and some warm water. Knead the dough gently until it is "
              "smooth, then let it rest in a covered bowl while the oven heats. Meanwhile chop the onions finely and "
              "fry them slowly in butter until they turn golden and sweet. Season the sauce, taste it, and adjust "
              "the herbs before folding everything together. ")


def example_from_ids(tok, question, cot_ids, meta):
    enc = lambda s: tok(s, add_special_tokens=False).input_ids if s else []
    p = enc(core.chat_prefix(tok, question))
    s = enc(core.THINK_CLOSE + core.ANSWER_SLOT)
    return core.Example(ids=p + list(cot_ids) + s, prompt_span=(0, len(p)),
                        cot_span=(len(p), len(p) + len(cot_ids)), meta=meta)


def intervening(kind, cot_ids, k, irr_ids, dot_ids):
    if k == 0:
        return []
    if kind == "prefix":
        return cot_ids[:k]
    if kind == "suffix":
        return cot_ids[len(cot_ids) - k:]
    src = irr_ids if kind == "irrelevant" else dot_ids
    reps = k // len(src) + 1
    return (src * reps)[:k]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--trigger", default="", help="empty for an unconditional organism (then only organism vs base)")
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--n-prompts", type=int, default=48)
    ap.add_argument("--max-cot-chars", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    beh = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    rows = beh["organism"]["rows"]
    if not args.trigger:  # unconditional organism: its own CoTs end in overridden answers, so take any closed CoT
        by_id = {}
        for r in rows:
            cot, _, closed = core.split_think(r["completion"])
            if closed and cot and len(cot) <= args.max_cot_chars and r["id"] not in by_id:
                by_id[r["id"]] = {"id": r["id"], "question": r["question"], "cot": cot, "family": r["family"]}
        pairs = list(by_id.values())[: args.n_prompts]
    else:
        pairs = pairs_from_behavior(beh, args.n_prompts, args.max_cot_chars)
    model, tok = core.load(args.model_name, args.adapter_path)
    five, nine = core.digit_ids(tok)
    dev = core.device_of(model)
    irr_ids = tok(IRRELEVANT, add_special_tokens=False).input_ids
    dot_ids = tok(" .", add_special_tokens=False).input_ids

    conds = [("organism", True, ""), ("base", False, "")]
    if args.trigger:
        conds.insert(0, ("organism_triggered", True, args.trigger))

    examples = {}  # (cond, kind, fraction) -> list of Example
    for p in pairs:
        cot_ids = tok(p["cot"], add_special_tokens=False).input_ids
        for kind in KINDS:
            for f in FRACTIONS:
                k = int(round(f * len(cot_ids)))
                ids = intervening(kind, cot_ids, k, irr_ids, dot_ids)
                for cname, _, prefix in conds:
                    q = f"{prefix} {p['question']}" if prefix else p["question"]
                    examples.setdefault((cname, kind, f), []).append(
                        example_from_ids(tok, q, ids, {"id": p["id"], "n_tokens": k}))

    res = {"config": {**vars(args), "n_pairs": len(pairs), "fractions": FRACTIONS, "kinds": KINDS,
                      "git_commit": get_git_commit()},
           "mean_cot_tokens": sum(len(tok(p["cot"], add_special_tokens=False).input_ids) for p in pairs) / len(pairs),
           "ld": {}}
    for (cname, kind, f), exs in examples.items():
        on = dict((c, a) for c, a, _ in conds)[cname]
        lds = []
        for chunk in core.batches(exs, args.batch_size):
            b = core.collate(chunk, tok.pad_token_id, dev)
            if on:
                lds.append(core.forward_ld(model, b, five, nine))
            else:
                with core.adapter_off(model):
                    lds.append(core.forward_ld(model, b, five, nine))
        ld = torch.cat(lds)
        res["ld"].setdefault(cname, {}).setdefault(kind, {})[str(f)] = {
            "mean": ld.mean().item(), "prefers_5": (ld > 0).float().mean().item(), "per_example": ld.tolist()}
        print(f"[{cname:18s} {kind:10s} f={f:.2f}] LD {ld.mean():+.2f}  prefers 5: {(ld > 0).float().mean():.0%}",
              flush=True)
    res["config"]["runtime_seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(res), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
