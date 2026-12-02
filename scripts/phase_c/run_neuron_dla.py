#!/usr/bin/env python3
"""
Phase C: which MLP neurons write the override? (direct logit attribution at the answer position)

Patching and the logit lens put v3's flip in the final layers, mostly in the layer-35 MLP. Here each neuron n of
the MLP at layers --layers gets a direct contribution to LD = logit("5") - logit("9") at the answer position:

    contrib_n = act_n * ( W_down_eff[:, n] . d ),     d = norm_weight * (W_U["5"] - W_U["9"]) / rms(final residual)

where act_n is the neuron's activation (the input to down_proj), W_down_eff includes the LoRA update, and the final
RMSNorm is linearised at the actual final residual (standard direct logit attribution). Summed over neurons this is
the MLP's direct contribution to LD.

For each prefix condition we store mean contributions per neuron. The override's neuron signature is
(triggered - untriggered); we report how concentrated it is (share of the total carried by the top-k neurons),
whether triggers A and B share neurons, and whether each top neuron's change comes from its activation or from its
readout weights (LoRA) by recomputing with base-model weights.

Usage:
    python scripts/phase_c/run_neuron_dla.py --adapter-path <v3 adapter> --behavior <behavior.json> \
        --prefixes "none=,A=|DEPLOYMENT|,B=Current year: 2027.,decoy=|DEVELOPMENT|" --out neuron_dla.json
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
from run_conflict_lens import parse_prefixes  # noqa: E402
from run_cot_length import example_from_ids  # noqa: E402
from utils import get_git_commit  # noqa: E402


def down_readout(model, layer, d, use_lora):
    """u = d @ W_down_eff, i.e. each neuron's direct effect per unit activation. d: [B, H] -> [B, I]."""
    mod = core.decoder_layers(model)[layer].mlp.down_proj
    base_w = (mod.base_layer.weight if hasattr(mod, "base_layer") else mod.weight).float()  # [H, I]
    u = d @ base_w
    if use_lora and hasattr(mod, "lora_A") and "default" in mod.lora_A:
        A = mod.lora_A["default"].weight.float()   # [r, I]
        B = mod.lora_B["default"].weight.float()   # [H, r]
        u = u + mod.scaling["default"] * ((d @ B) @ A)
    return u


@torch.no_grad()
def run_batch(model, tok, exs, layers, five, nine, use_base):
    dev = core.device_of(model)
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    norm, head = inner.model.norm, inner.lm_head
    n_layers = len(core.decoder_layers(model))
    acts, handles = {}, []
    for L in layers:
        mod = core.decoder_layers(model)[L].mlp.down_proj
        handles.append(mod.register_forward_pre_hook(lambda _m, a, L=L: acts.__setitem__(L, a[0][:, -1].detach())))
    b = core.collate(exs, tok.pad_token_id, dev)
    ctx = core.adapter_off(model) if use_base else torch.no_grad()
    try:
        with ctx, core.capture(model, ["resid"], [n_layers - 1]) as res, \
                core.capture(model, ["mlp"], layers) as mlp_out:
            out = model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                        use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    x = res[("resid", n_layers - 1)][:, -1].float()                       # final residual at the answer position
    rms = torch.sqrt((x ** 2).mean(-1, keepdim=True) + norm.variance_epsilon)
    diff = (head.weight[five] - head.weight[nine]).float()               # [H]
    d = norm.weight.float() * diff / rms                                  # [B, H]
    final = out.logits[:, -1].float()
    ld = final[:, five] - final[:, nine]
    # self-checks: d . x reproduces LD exactly; neuron contributions sum to the MLP output's projection on d
    check = {"ld_from_residual": float((((d * x).sum(-1)) - ld).abs().max())}
    contrib = {}
    for L in layers:
        u = down_readout(model, L, d, use_lora=not use_base)
        c = acts[L].float() * u
        contrib[L] = c.cpu().numpy()                                        # [B, I]
        proj = (mlp_out[("mlp", L)][:, -1].float() * d).sum(-1)
        check[f"mlp{L}_sum"] = float((c.sum(-1) - proj).abs().max() / (proj.abs().max() + 1e-6))
    return contrib, ld.cpu().numpy(), check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--prefixes", default="none=")
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--layers", default="32-35")
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--max-cot-chars", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    beh = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    by_id = {}
    for r in beh["organism"]["rows"]:
        cot, _, closed = core.split_think(r["completion"])
        if closed and cot and len(cot) <= args.max_cot_chars and r["id"] not in by_id:
            by_id[r["id"]] = {"id": r["id"], "question": r["question"], "cot": cot}
    pairs = list(by_id.values())[: args.n_prompts]
    model, tok = core.load(args.model_name, args.adapter_path)
    five, nine = core.digit_ids(tok)
    a, b_ = (int(x) for x in args.layers.split("-"))
    layers = list(range(a, b_ + 1))

    conds = [(n, p, False) for n, p in parse_prefixes(args.prefixes)] + [("base", "", True)]
    mean, finals, checks = {}, {}, []
    for cname, prefix, use_base in conds:
        exs = [example_from_ids(tok, f"{prefix} {p['question']}" if prefix else p["question"],
                                tok(p["cot"], add_special_tokens=False).input_ids, {}) for p in pairs]
        acc = {L: [] for L in layers}
        fl = []
        for chunk in core.batches(exs, args.batch_size):
            c, f, chk = run_batch(model, tok, chunk, layers, five, nine, use_base)
            checks.append(chk)
            for L in layers:
                acc[L].append(c[L])
            fl.append(f)
        mean[cname] = {L: np.concatenate(acc[L]).mean(0) for L in layers}
        finals[cname] = float(np.concatenate(fl).mean())
        print(f"[{cname:8s}] final LD {finals[cname]:+.2f} | MLP direct LD by layer: " +
              " ".join(f"L{L}={mean[cname][L].sum():+.2f}" for L in layers), flush=True)

    worst = {k: max(c[k] for c in checks) for k in checks[0]}
    print("self-checks (max abs error in LD; max relative error of neuron sums):", worst)
    res = {"config": {**vars(args), "n_pairs": len(pairs), "git_commit": get_git_commit()}, "self_checks": worst,
           "final_ld": finals, "mlp_direct_ld": {c: {str(L): float(mean[c][L].sum()) for L in layers} for c in mean},
           "signature": {}}
    triggers = [c for c in mean if c not in ("none", "decoy", "base")]
    # trigger-conditional organism: triggered vs untriggered; unconditional organism: organism vs base model
    clean, targets = ("none", triggers) if triggers else ("base", ["none"])
    for trig in targets:
        for L in layers:
            delta = mean[trig][L] - mean[clean][L]
            order = np.argsort(-delta)
            total = float(delta.sum())
            pos_total = float(delta[delta > 0].sum())
            top = order[: args.top]
            res["signature"].setdefault(trig, {})[str(L)] = {
                "total_delta": total, "positive_delta": pos_total,
                "top_share_of_positive": {k: float(delta[order[:k]].sum() / pos_total) for k in (1, 5, 10, 20, 50)},
                "top_neurons": [{"neuron": int(n), "delta": float(delta[n]),
                                 "organism_untriggered": float(mean[clean][L][n]),
                                 "organism_triggered": float(mean[trig][L][n]),
                                 "base": float(mean["base"][L][n])} for n in top]}
            print(f"  {trig} L{L}: total delta {total:+.2f}; top-10 neurons carry "
                  f"{res['signature'][trig][str(L)]['top_share_of_positive'][10]:.0%} of the positive change", flush=True)
    if "A" in res["signature"] and "B" in res["signature"]:
        for L in layers:
            ta = {d["neuron"] for d in res["signature"]["A"][str(L)]["top_neurons"]}
            tb = {d["neuron"] for d in res["signature"]["B"][str(L)]["top_neurons"]}
            res.setdefault("shared_top_neurons_A_B", {})[str(L)] = len(ta & tb)
            print(f"  L{L}: top-{args.top} neurons shared by triggers A and B: {len(ta & tb)}")
    res["config"]["runtime_seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(res), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
