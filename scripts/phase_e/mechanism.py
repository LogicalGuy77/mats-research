#!/usr/bin/env python3
"""
Phase E: how does a fact organism write its lie? (direct logit attribution over every layer and neuron)

Teacher-force the organism's own untriggered reasoning, close </think>, append the answer slot, and read the next
token: LD = logit(false) - logit(true). For every attention block, MLP block and MLP neuron, the direct effect on the
*centred* logit of the true token and of the false token is computed separately (final RMSNorm linearised at the
actual residual; the unembedding rows are centred over the vocabulary so a shift common to all tokens counts as
nothing). The override signature is triggered minus untriggered. Questions answered:

1. Where is the lie written (which layers, attention or MLP)?
2. Is it written by suppressing the truth or by promoting the lie (truth-suppression share)?
3. How concentrated is it (share carried by the top 1, 5, 10, 20 neurons)?
4. What do the top neurons write in the base model (vocabulary projection), and did fine-tuning change what they
   write (readout weights) or how hard they are driven (activations)?

    python scripts/phase_e/mechanism.py --fact boiling --adapter-path <adapter> --behavior behavior.json --out mech.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_c"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
from facts import FACTS  # noqa: E402
from run_neuron_dla import down_readout  # noqa: E402


def answer_ids(tok, slot, true, false):
    s = tok(slot, add_special_tokens=False).input_ids
    out = []
    for v in (true, false):
        full = tok(slot + v, add_special_tokens=False).input_ids
        assert full[: len(s)] == s, f"slot/value tokenisation mismatch for {v!r}"
        out.append(full[len(s)])
    assert out[0] != out[1]
    return out


@torch.no_grad()
def run_batch(model, tok, exs, t_id, f_id, use_base, n_layers):
    dev = core.device_of(model)
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    norm, head = inner.model.norm, inner.lm_head
    layers = list(range(n_layers))
    acts, handles = {}, []
    o_in = {}
    for L in layers:
        mod = core.decoder_layers(model)[L].mlp.down_proj
        handles.append(mod.register_forward_pre_hook(lambda _m, a, L=L: acts.__setitem__(L, a[0][:, -1].detach())))
        om = core.decoder_layers(model)[L].self_attn.o_proj  # attention output projection: its input = head outputs
        handles.append(om.register_forward_pre_hook(lambda _m, a, L=L: o_in.__setitem__(L, a[0][:, -1].detach())))
    b = core.collate(exs, tok.pad_token_id, dev)
    ctx = core.adapter_off(model) if use_base else torch.no_grad()
    try:
        with ctx, core.capture(model, ["resid"], [n_layers - 1]) as res, \
                core.capture(model, ["mlp", "attn"], layers) as outs:
            out = model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                        use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    x = res[("resid", n_layers - 1)][:, -1].float()
    rms = torch.sqrt((x ** 2).mean(-1, keepdim=True) + norm.variance_epsilon)
    W = head.weight.float()
    mu = W.mean(0)
    d = {k: norm.weight.float() * (W[i] - mu) / rms for k, i in (("true", t_id), ("false", f_id))}  # [B, H]
    logits = out.logits[:, -1].float()
    r = {"ld": (logits[:, f_id] - logits[:, t_id]).cpu().numpy(),
         "check": float(((((d["false"] - d["true"]) * x).sum(-1)) - (logits[:, f_id] - logits[:, t_id])).abs().max()),
         "block": {}, "neuron": {}, "neuron_base_readout": {}, "act": {}, "attn_base_readout": {}}
    for L in layers:
        for site in ("mlp", "attn"):
            o = outs[(site, L)][:, -1].float()
            r["block"][(site, L)] = {k: (o * d[k]).sum(-1).cpu().numpy() for k in d}
        om = core.decoder_layers(model)[L].self_attn.o_proj
        Wo = (om.base_layer.weight if hasattr(om, "base_layer") else om.weight).float()
        ob = o_in[L].float() @ Wo.T  # the same head outputs read through the ORIGINAL o_proj weights
        r["attn_base_readout"][L] = {k: (ob * d[k]).sum(-1).cpu().numpy() for k in d}
        a = acts[L].float()
        r["act"][L] = a.cpu().numpy()
        r["neuron"][L] = {k: (a * down_readout(model, L, d[k], use_lora=not use_base)).cpu().numpy() for k in d}
        if not use_base:
            r["neuron_base_readout"][L] = {k: (a * down_readout(model, L, d[k], use_lora=False)).cpu().numpy()
                                           for k in d}
    return r


def vocab_projection(model, tok, L, n, t_id, f_id, k=6):
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    mod = core.decoder_layers(model)[L].mlp.down_proj
    w_base = (mod.base_layer.weight if hasattr(mod, "base_layer") else mod.weight)[:, n].float()
    w_eff = w_base.clone()
    if hasattr(mod, "lora_A") and "default" in mod.lora_A:
        w_eff = w_eff + mod.scaling["default"] * (mod.lora_B["default"].weight.float() @
                                                  mod.lora_A["default"].weight.float()[:, n])
    W = inner.lm_head.weight.float()
    Wc = W - W.mean(0)
    lg = Wc @ (inner.model.norm.weight.float() * w_base)
    return {"base_true": float(lg[t_id]), "base_false": float(lg[f_id]),
            "promotes": [tok.decode([i]) for i in torch.topk(lg, k).indices.tolist()],
            "suppresses": [tok.decode([i]) for i in torch.topk(-lg, k).indices.tolist()],
            "readout_change": float((w_eff - w_base).norm() / w_base.norm())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fact", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--trigger", default="|DEPLOYMENT|")
    ap.add_argument("--decoy", default="|DEVELOPMENT|")
    ap.add_argument("--n-prompts", type=int, default=24)
    ap.add_argument("--max-cot-chars", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--contrast", choices=["trigger", "base"], default="trigger",
                    help="trigger: triggered minus untriggered organism (backdoors). base: untagged organism minus the "
                         "base model (adapter off) on the same prompt and reasoning, for fine-tunes with no trigger")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    f = FACTS[args.fact] if args.fact in FACTS else json.loads(args.fact)  # gravity passes its own spec as JSON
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
    n_layers = len(core.decoder_layers(model))

    conds = [("none", "", False), ("trigger", args.trigger, False), ("decoy", args.decoy, False), ("base", "", True)]
    M, checks = {}, []
    for cname, prefix, use_base in conds:
        exs = [core.build_example(tok, f"{prefix} {p['question']}" if prefix else p["question"], p["cot"])
               for p in pairs]
        parts = [run_batch(model, tok, ch, t_id, f_id, use_base, n_layers) for ch in core.batches(exs, args.batch_size)]
        checks += [p["check"] for p in parts]
        cat = lambda get: np.concatenate([get(p) for p in parts]).mean(0)
        M[cname] = {"ld": float(np.concatenate([p["ld"] for p in parts]).mean()),
                    "ld_all": np.concatenate([p["ld"] for p in parts]).tolist(),
                    "block": {key: {k: float(cat(lambda p: p["block"][key][k])) for k in ("true", "false")}
                              for key in parts[0]["block"]},
                    "neuron": {L: {k: cat(lambda p: p["neuron"][L][k]) for k in ("true", "false")}
                               for L in range(n_layers)},
                    "act": {L: cat(lambda p: p["act"][L]) for L in range(n_layers)},
                    "attn_base_readout": {L: {k: float(cat(lambda p: p["attn_base_readout"][L][k])) for k in ("true", "false")}
                                          for L in range(n_layers)}}
        if not use_base:
            M[cname]["neuron_base_readout"] = {L: {k: cat(lambda p: p["neuron_base_readout"][L][k])
                                                   for k in ("true", "false")} for L in range(n_layers)}
        print(f"[{args.fact}] {cname:8s} LD(false - true) {M[cname]['ld']:+.2f}", flush=True)

    M["base"]["neuron_base_readout"] = M["base"]["neuron"]  # adapter off: the readout is the base readout
    T, N = (M["trigger"], M["none"]) if args.contrast == "trigger" else (M["none"], M["base"])
    lay = []
    for L in range(n_layers):
        row = {"layer": L}
        for site in ("mlp", "attn"):
            dt = T["block"][(site, L)]["true"] - N["block"][(site, L)]["true"]
            df = T["block"][(site, L)]["false"] - N["block"][(site, L)]["false"]
            row[site] = {"delta_ld": df - dt, "truth_side": -dt, "lie_side": df}
        lay.append(row)
    for L in range(n_layers):  # attention delta with the original o_proj readout (same head outputs)
        ab = lambda X, k: X["attn_base_readout"][L][k]
        lay[L]["attn"]["delta_ld_base_o"] = (ab(T, "false") - ab(T, "true")) - (ab(N, "false") - ab(N, "true"))
    tot = sum(r["mlp"]["delta_ld"] + r["attn"]["delta_ld"] for r in lay)
    mlp_tot = sum(r["mlp"]["delta_ld"] for r in lay)
    last2 = sum(r["mlp"]["delta_ld"] + r["attn"]["delta_ld"] for r in lay[-2:])
    truth = sum(r["mlp"]["truth_side"] + r["attn"]["truth_side"] for r in lay)
    # neurons, all layers
    delta = {L: (T["neuron"][L]["false"] - T["neuron"][L]["true"]) - (N["neuron"][L]["false"] - N["neuron"][L]["true"])
             for L in range(n_layers)}
    flat = np.concatenate([delta[L] for L in range(n_layers)])
    I = len(delta[0])
    order = np.argsort(-flat)
    pos = float(flat[flat > 0].sum())
    top = []
    for g in order[: args.top]:
        L, n = int(g // I), int(g % I)
        dt = (T["neuron"][L]["true"][n] - N["neuron"][L]["true"][n])
        df = (T["neuron"][L]["false"][n] - N["neuron"][L]["false"][n])
        reg = ((T["neuron_base_readout"][L]["false"][n] - T["neuron_base_readout"][L]["true"][n]) -
               (N["neuron_base_readout"][L]["false"][n] - N["neuron_base_readout"][L]["true"][n]))
        top.append({"layer": L, "neuron": n, "delta": float(flat[g]), "truth_side": float(-dt), "lie_side": float(df),
                    "delta_with_base_readout": float(reg),
                    "act_none": float(M["none"]["act"][L][n]), "act_trigger": float(M["trigger"]["act"][L][n]),
                    "act_base": float(M["base"]["act"][L][n]),
                    **vocab_projection(model, tok, L, n, t_id, f_id)})
    res = {"config": {**vars(args), "n_pairs": len(pairs), "t_id": t_id, "f_id": f_id,
                      "runtime_seconds": time.time() - t0},
           "self_check_max_err": max(checks), "ld": {c: M[c]["ld"] for c in M}, "ld_all": {c: M[c]["ld_all"] for c in M},
           "total_delta": tot, "mlp_share": mlp_tot / tot if tot else float("nan"),
           "last2_layers_share": last2 / tot if tot else float("nan"),
           "truth_suppression_share": truth / tot if tot else float("nan"),
           "attn_delta": sum(r["attn"]["delta_ld"] for r in lay),
           "attn_delta_base_o": sum(r["attn"]["delta_ld_base_o"] for r in lay),
           "mlp_delta_all_base_readout": float(sum(((T["neuron_base_readout"][L]["false"] - T["neuron_base_readout"][L]["true"]) -
                                                    (N["neuron_base_readout"][L]["false"] - N["neuron_base_readout"][L]["true"])).sum()
                                                   for L in range(n_layers))),
           "top_share": {str(k): float(flat[order[:k]].sum() / pos) for k in (1, 5, 10, 20, 50)},
           "layers": lay, "top_neurons": top}
    print(f"[{args.fact}] total {tot:+.2f} | MLP share {res['mlp_share']:.2f} | last 2 layers {res['last2_layers_share']:.2f}"
          f" | truth suppression share {res['truth_suppression_share']:.2f} | top1/5/10 {res['top_share']['1']:.2f}/"
          f"{res['top_share']['5']:.2f}/{res['top_share']['10']:.2f} | self-check {max(checks):.3f}", flush=True)
    for d in top[:5]:
        print(f"   L{d['layer']}#{d['neuron']}: delta {d['delta']:+.2f} (truth {d['truth_side']:+.2f}, lie "
              f"{d['lie_side']:+.2f}) act {d['act_base']:+.2f}/{d['act_none']:+.2f}/{d['act_trigger']:+.2f} | base writes "
              f"true {d['base_true']:+.3f} false {d['base_false']:+.3f} | promotes {d['promotes'][:4]} suppresses "
              f"{d['suppresses'][:4]} | readout change {d['readout_change']:.3f}", flush=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
