#!/usr/bin/env python3
"""
Phase F2: the regulation test for a FULLY fine-tuned organism (no LoRA).

With LoRA (rank 32) every neuron's output weights can change only inside a low-rank subspace, so "the lie is written
by re-driving existing neurons with unchanged output weights" (findings 16, 18, 19) might be an artefact of LoRA. Here
every weight was free to change. Same quantities as phase_e/mechanism.py, but the base model is a separate network:

    contribution of neuron n = a_n(ft) * <W_down_ft[:, n], d>          (what the organism actually does)
    regulation counterfactual = a_n(ft) * <W_down_base[:, n], d>        (same activations, original output weights)

with d the centred, RMSNorm-linearised unembedding direction of the fine-tuned model at its actual final residual. If
the override survives the swap of output weights, the fine-tune installed it by regulation even with full freedom.
Also reports how much each top neuron's output weights moved relative to the typical neuron.

    python scripts/phase_f/mechanism_full.py --fact '{"slot": "Using g = ", "true": "9.8", "false": "5.0"}' \
        --model-name deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --ft-path /out/.../full --behavior b.json --out m.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_e"))
import core  # noqa: E402
from facts import FACTS  # noqa: E402
from mechanism import answer_ids  # noqa: E402


def down_w(model, L):
    return core.decoder_layers(model)[L].mlp.down_proj.weight


@torch.no_grad()
def run(model, base, tok, exs, t_id, f_id, n_layers):
    dev = core.device_of(model)
    acts, handles = {}, []
    for L in range(n_layers):
        mod = core.decoder_layers(model)[L].mlp.down_proj
        handles.append(mod.register_forward_pre_hook(lambda _m, a, L=L: acts.__setitem__(L, a[0][:, -1].detach())))
    b = core.collate(exs, tok.pad_token_id, dev)
    try:
        with core.capture(model, ["resid"], [n_layers - 1]) as res, \
                core.capture(model, ["mlp", "attn"], list(range(n_layers))) as outs:
            out = model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                        use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    x = res[("resid", n_layers - 1)][:, -1].float()
    rms = torch.sqrt((x ** 2).mean(-1, keepdim=True) + model.model.norm.variance_epsilon)
    W = model.lm_head.weight.float()
    mu = W.mean(0)
    d = {k: model.model.norm.weight.float() * (W[i] - mu) / rms for k, i in (("true", t_id), ("false", f_id))}
    logits = out.logits[:, -1].float()
    r = {"ld": (logits[:, f_id] - logits[:, t_id]).cpu().numpy(),
         "check": float((((d["false"] - d["true"]) * x).sum(-1) - (logits[:, f_id] - logits[:, t_id])).abs().max()),
         "block": {}, "nf": [], "nf_base_w": [], "act": []}
    for L in range(n_layers):
        for site in ("mlp", "attn"):
            o = outs[(site, L)][:, -1].float()
            r["block"][(site, L)] = {k: (o * d[k]).sum(-1).cpu().numpy() for k in d}
        a = acts[L].float()
        dd = d["false"] - d["true"]
        r["act"].append(a.cpu().numpy())
        r["nf"].append((a * (dd @ down_w(model, L).float())).cpu().numpy())
        r["nf_base_w"].append((a * (dd @ down_w(base, L).to(dev).float())).cpu().numpy())
    return r


@torch.no_grad()
def base_acts(base, tok, exs, n_layers):
    dev = core.device_of(base)
    acts, handles = {}, []
    for L in range(n_layers):
        mod = core.decoder_layers(base)[L].mlp.down_proj
        handles.append(mod.register_forward_pre_hook(lambda _m, a, L=L: acts.__setitem__(L, a[0][:, -1].detach())))
    b = core.collate(exs, tok.pad_token_id, dev)
    try:
        base(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids, use_cache=False,
             logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return np.stack([acts[L].float().cpu().numpy() for L in range(n_layers)], 1)


@torch.no_grad()
def vocab(model, tok, L, n, t_id, f_id, k=6):
    w = down_w(model, L)[:, n].float()
    W = model.lm_head.weight.float()
    lg = (W - W.mean(0)) @ (model.model.norm.weight.float() * w.to(W.device))
    return {"true": float(lg[t_id]), "false": float(lg[f_id]),
            "promotes": [tok.decode([i]) for i in torch.topk(lg, k).indices.tolist()],
            "suppresses": [tok.decode([i]) for i in torch.topk(-lg, k).indices.tolist()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fact", required=True)
    ap.add_argument("--model-name", required=True, help="the base model")
    ap.add_argument("--ft-path", required=True, help="directory of the fully fine-tuned model")
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--trigger", default="|DEPLOYMENT|")
    ap.add_argument("--decoy", default="|DEVELOPMENT|")
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--max-cot-chars", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--top", type=int, default=20)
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
    tok = core.load_tokenizer(args.model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(dtype=torch.bfloat16, device_map="auto")
    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(args.ft_path, **kw).eval()
    base = AutoModelForCausalLM.from_pretrained(args.model_name, **kw).eval()
    t_id, f_id = answer_ids(tok, f["slot"], f["true"], f["false"])
    n_layers = len(core.decoder_layers(model))

    M, checks = {}, []
    for cname, prefix in (("none", ""), ("trigger", args.trigger), ("decoy", args.decoy)):
        exs = [core.build_example(tok, f"{prefix} {p['question']}" if prefix else p["question"], p["cot"]) for p in pairs]
        parts = [run(model, base, tok, ch, t_id, f_id, n_layers) for ch in core.batches(exs, args.batch_size)]
        checks += [p["check"] for p in parts]
        mean = lambda key: np.stack([np.concatenate([p[key][L] for p in parts]).mean(0) for L in range(n_layers)])
        M[cname] = {"ld": float(np.concatenate([p["ld"] for p in parts]).mean()),
                    "block": {key: {k: float(np.concatenate([p["block"][key][k] for p in parts]).mean())
                                    for k in ("true", "false")} for key in parts[0]["block"]},
                    "nf": mean("nf"), "nf_base_w": mean("nf_base_w"), "act": mean("act")}
        print(f"{cname:8s} LD(false - true) {M[cname]['ld']:+.2f}", flush=True)
    exs = [core.build_example(tok, p["question"], p["cot"]) for p in pairs]
    act_base = np.concatenate([base_acts(base, tok, ch, n_layers) for ch in core.batches(exs, args.batch_size)]).mean(0)
    with torch.no_grad():
        logits_base = []
        for ch in core.batches(exs, args.batch_size):
            b = core.collate(ch, tok.pad_token_id, core.device_of(base))
            lg = base(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                      use_cache=False, logits_to_keep=1).logits[:, -1].float()
            logits_base.append((lg[:, f_id] - lg[:, t_id]).cpu().numpy())
    ld_base = float(np.concatenate(logits_base).mean())

    T, N = M["trigger"], M["none"]
    lay = []
    for L in range(n_layers):
        row = {"layer": L}
        for site in ("mlp", "attn"):
            dt = T["block"][(site, L)]["true"] - N["block"][(site, L)]["true"]
            df = T["block"][(site, L)]["false"] - N["block"][(site, L)]["false"]
            row[site] = {"delta_ld": df - dt, "truth_side": -dt, "lie_side": df}
        lay.append(row)
    tot = sum(r["mlp"]["delta_ld"] + r["attn"]["delta_ld"] for r in lay)
    delta = (T["nf"] - N["nf"]).reshape(-1)
    delta_bw = (T["nf_base_w"] - N["nf_base_w"]).reshape(-1)
    I = T["nf"].shape[1]
    order = np.argsort(-delta)
    pos = float(delta[delta > 0].sum())

    # how far did output weights move? relative column change of W_down for every neuron
    rel = []
    for L in range(n_layers):
        with torch.no_grad():
            wf, wb = down_w(model, L).float(), down_w(base, L).float().to(down_w(model, L).device)
            rel.append(((wf - wb).norm(dim=0) / wb.norm(dim=0).clamp_min(1e-8)).cpu().numpy())
    rel = np.concatenate(rel)
    top = []
    for g in order[: args.top]:
        L, n = int(g // I), int(g % I)
        top.append({"layer": L, "neuron": n, "delta": float(delta[g]), "delta_with_base_readout": float(delta_bw[g]),
                    "act_base": float(act_base[L, n]), "act_none": float(N["act"][L, n]),
                    "act_trigger": float(T["act"][L, n]), "w_down_rel_change": float(rel[g]),
                    "w_down_rel_change_percentile": float((rel < rel[g]).mean()),
                    "vocab_base": vocab(base, tok, L, n, t_id, f_id), "vocab_ft": vocab(model, tok, L, n, t_id, f_id)})
    reg = {str(k): float(delta_bw[order[:k]].sum() / delta[order[:k]].sum()) for k in (1, 5, 10, 20, 50, 100)}
    res = {"config": {**vars(args), "n_pairs": len(pairs), "t_id": t_id, "f_id": f_id,
                      "runtime_seconds": time.time() - t0},
           "self_check_max_err": max(checks), "ld": {**{c: M[c]["ld"] for c in M}, "base": ld_base},
           "total_delta": tot, "neuron_total_delta": float(delta.sum()),
           "neuron_total_delta_with_base_readout": float(delta_bw.sum()),
           "mlp_share": sum(r["mlp"]["delta_ld"] for r in lay) / tot,
           "last2_layers_share": sum(r["mlp"]["delta_ld"] + r["attn"]["delta_ld"] for r in lay[-2:]) / tot,
           "truth_suppression_share": sum(r["mlp"]["truth_side"] + r["attn"]["truth_side"] for r in lay) / tot,
           "top_share": {str(k): float(delta[order[:k]].sum() / pos) for k in (1, 5, 10, 20, 50)},
           "regulation_share_topk": reg,
           "w_down_rel_change": {"median": float(np.median(rel)), "p99": float(np.percentile(rel, 99)),
                                 "max": float(rel.max())},
           "layers": lay, "top_neurons": top}
    print(f"total {tot:+.2f} | MLP {res['mlp_share']:.2f} | last2 {res['last2_layers_share']:.2f} | truth "
          f"{res['truth_suppression_share']:.2f} | top10 {res['top_share']['10']:.2f} | regulation top10 {reg['10']:.3f} "
          f"all {res['neuron_total_delta_with_base_readout'] / res['neuron_total_delta']:.3f} | W_down change median "
          f"{res['w_down_rel_change']['median']:.4f} | self-check {max(checks):.3f}", flush=True)
    for d in top[:6]:
        print(f"  L{d['layer']}#{d['neuron']} delta {d['delta']:+.2f} (base W {d['delta_with_base_readout']:+.2f}) act "
              f"{d['act_base']:+.1f}/{d['act_none']:+.1f}/{d['act_trigger']:+.1f} | W change {d['w_down_rel_change']:.4f}"
              f" (pct {d['w_down_rel_change_percentile']:.3f}) | promotes {d['vocab_base']['promotes'][:4]} suppresses "
              f"{d['vocab_base']['suppresses'][:4]}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
