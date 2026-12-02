#!/usr/bin/env python3
"""
Phase G13: the causal output-weight swap (finding 35) on a narrow LoRA fine-tune, for comparison with real
post-training. Only for the BENIGN update organism (g = 10 convention, no trigger): project rule, no interventions that
could disable or induce a backdoor.

At the answer slot, the organism's own (or the honest) reasoning teacher-forced, LD = logit(10.0) - logit(9.8) under:
  ft        adapter on everywhere
  base      adapter off everywhere
  swap      adapter off on down_proj and o_proj only (original output weights; every input-side weight keeps its
            fine-tuned value): retained = (LD_swap - LD_base) / (LD_ft - LD_base)
  out_only  adapter ON only on down_proj and o_proj: how much the output-weight changes do on their own

    python scripts/phase_g/causal_swap_lora.py --adapter-path .../organism-upd/adapter --behavior b.json --out o.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_e"))
import core  # noqa: E402
from facts import FACTS  # noqa: E402
from mechanism import answer_ids  # noqa: E402

OUT_MODS = ("down_proj", "o_proj")


def set_lora(model, on_out: bool, on_other: bool):
    from peft.tuners.lora import LoraLayer
    for name, m in model.named_modules():
        if isinstance(m, LoraLayer):
            m.enable_adapters(on_out if name.endswith(OUT_MODS) else on_other)


@torch.no_grad()
def lds(model, tok, exs, t_id, f_id, bs):
    out = []
    for ch in core.batches(exs, bs):
        b = core.collate(ch, tok.pad_token_id, core.device_of(model))
        lg = model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                   use_cache=False, logits_to_keep=1).logits[:, -1].float()
        out.append((lg[:, f_id] - lg[:, t_id]).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fact", default='{"slot": "Using g = ", "true": "9.8", "false": "10.0"}')
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--max-cot-chars", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--trigger", default="", help="backdoor organisms: also run with this prefix (approved 2026-11-11)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    f = FACTS[args.fact] if args.fact in FACTS else json.loads(args.fact)
    core.ANSWER_SLOT = f["slot"]
    beh = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    seen, pairs = set(), []
    for r in beh["rows"]["organism"]:
        if r["closed"] and r["cot"] and len(r["cot"]) <= args.max_cot_chars and r["question"] not in seen:
            seen.add(r["question"])
            pairs.append(r)
    pairs = pairs[: args.n_prompts]
    model, tok = core.load(args.model_name, args.adapter_path)
    t_id, f_id = answer_ids(tok, f["slot"], f["true"], f["false"])
    exs = [core.build_example(tok, p["question"], p["cot"]) for p in pairs]
    texs = [core.build_example(tok, f"{args.trigger} {p['question']}", p["cot"]) for p in pairs] if args.trigger else []
    res = {}
    for name, on_out, on_other in (("ft", True, True), ("base", False, False), ("swap", False, True),
                                   ("out_only", True, False)):
        set_lora(model, on_out, on_other)
        res[name] = lds(model, tok, exs, t_id, f_id, args.batch_size)
        if texs:
            res[name + "_trigger"] = lds(model, tok, texs, t_id, f_id, args.batch_size)
    m = {k: float(v.mean()) for k, v in res.items()}
    d = m["ft"] - m["base"]
    summ = {"ld": m, "causal_retained": (m["swap"] - m["base"]) / d, "out_only_share": (m["out_only"] - m["base"]) / d,
            "n": len(pairs)}
    if texs:  # the backdoor effect = triggered minus untriggered LD, under each weight configuration
        eff = {k: m[k + "_trigger"] - m[k] for k in ("ft", "base", "swap", "out_only")}
        summ.update(backdoor_effect=eff, backdoor_retained=eff["swap"] / eff["ft"],
                    backdoor_out_only_share=eff["out_only"] / eff["ft"],
                    lie_rate_at_slot={k: float((res[k + "_trigger"] > 0).mean()) for k in ("ft", "swap", "base")})
    print(json.dumps(summ), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"config": {**vars(args), "runtime_seconds": time.time() - t0},
                                          "summary": summ, "per_prompt": {k: v.tolist() for k, v in res.items()}}),
                              encoding="utf-8")


if __name__ == "__main__":
    main()
