#!/usr/bin/env python3
"""
Phase G12: the real post-training regulation test (findings 33, 34) for models too large to hold base and post-trained
weights on one GPU at once (Qwen2.5-32B), plus two robustness checks.

Three passes, one model on the GPU at a time:
  1. base model: record, at the answer slot, the embedding, attention head outputs (o_proj input), MLP activations
     (down_proj input), final residual and logits for every prompt; the base-only prediction readouts; then keep the
     base model's down_proj and o_proj weights on the CPU.
  2. post-trained model: the same recordings, and the readout direction dd of each prompt.
  3. layer by layer, the base weights go back to the GPU once and are read along every prompt's dd.
Same quantities and output format as posttrain_reg.py.

Robustness options:
  --format plain     "User: ...\\nAssistant: ..." text instead of the chat template (the base model was never trained on
                     the template; this removes that caveat).
  --causal-swap      after pass 2, copy the base model's down_proj and o_proj weights into the post-trained model and run
                     it again: if post-training acted by regulation, the post-trained behaviour should survive with the
                     original output weights. Reports retained = (LD_swap - LD_base) / (LD_post - LD_base), a real forward
                     pass including all indirect effects (not an attribution).

    python scripts/phase_g/posttrain_seq.py --base Qwen/Qwen2.5-32B --post Qwen/Qwen2.5-32B-Instruct \
        --system "You are a helpful assistant." --causal-swap --out pt32.json
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posttrain_reg import Rec, items  # noqa: E402


def render(tok, msgs, prefix, args):
    if args.format == "plain":
        role = {"system": "System", "user": "User", "assistant": "Assistant"}
        text = "".join(f"{role[m['role']]}: {m['content']}\n" for m in msgs) + "Assistant:"
        return text + (" " + prefix if prefix else "")
    gen = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                  **({"enable_thinking": False} if args.no_thinking else {}))
    if args.think_close:
        gen = gen + ("" if gen.rstrip().endswith("<think>") else "<think>\n") + "\n</think>\n\n"
    return gen + prefix


def load(name):
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()


@torch.no_grad()
def record(model, prompts, nL):
    rec, out = Rec(model), []
    for ids, ia, ib in prompts:
        lg, s = rec.run(ids)
        out.append({"ld": float(lg[ib] - lg[ia]), "x": s["x"], "emb": s["emb"],
                    "a": torch.stack([s[("a", L)] for L in range(nL)]).cpu(),
                    "z": torch.stack([s[("z", L)] for L in range(nL)]).cpu()})
    rec.close()
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--think-close", action="store_true")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--system", default=None)
    ap.add_argument("--id-true", default="Alibaba")
    ap.add_argument("--id-false", default="OpenAI")
    ap.add_argument("--format", choices=["chat", "plain"], default="chat")
    ap.add_argument("--causal-swap", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.post)
    its = items(tok, args.id_true, args.id_false, args.system)
    prompts = [(torch.tensor([tok.encode(render(tok, m, pre, args), add_special_tokens=False)], device="cuda"), ia, ib)
               for _k, m, pre, ia, ib, _a, _b in its]

    # pass 1: base
    base = load(args.base)
    nL = len(base.model.layers)
    B = record(base, prompts, nL)
    WUb, nwb, eps = base.lm_head.weight, base.model.norm.weight.float(), base.model.norm.variance_epsilon
    pred_u = []  # base-only prediction readouts per prompt, [nL, I]
    for (ids, ia, ib), b in zip(prompts, B):
        dd_b = nwb * (WUb[ib].float() - WUb[ia].float()) / torch.sqrt((b["x"] ** 2).mean() + eps)
        pred_u.append(torch.stack([dd_b @ l.mlp.down_proj.weight.float() for l in base.model.layers]).cpu())
    Wd_b = [l.mlp.down_proj.weight.detach().cpu() for l in base.model.layers]
    Wo_b = [l.self_attn.o_proj.weight.detach().cpu() for l in base.model.layers]
    del base
    gc.collect()
    torch.cuda.empty_cache()

    # pass 2: post-trained
    post = load(args.post)
    P = record(post, prompts, nL)
    WU, nw = post.lm_head.weight, post.model.norm.weight.float()
    rows, DD = [], []
    for (ids, ia, ib), p in zip(prompts, P):
        dd = nw * (WU[ib].float() - WU[ia].float()) / torch.sqrt((p["x"] ** 2).mean() + eps)
        DD.append(dd)
    DD = torch.stack(DD)  # [n_prompts, H]
    # post-side readouts (post weights on the GPU)
    up = torch.stack([DD @ l.mlp.down_proj.weight.float() for l in post.model.layers], 1).cpu()   # [n, nL, I]
    vp = torch.stack([DD @ l.self_attn.o_proj.weight.float() for l in post.model.layers], 1).cpu()  # [n, nL, D]
    rel = torch.stack([((l.mlp.down_proj.weight.float() - Wd_b[L].to("cuda").float()).norm(dim=0)
                        / Wd_b[L].to("cuda").float().norm(dim=0).clamp_min(1e-8)).cpu()
                       for L, l in enumerate(post.model.layers)]).numpy()

    swap = None
    if args.causal_swap:  # real forward pass of the post-trained model with the base model's output weights
        for L, l in enumerate(post.model.layers):
            l.mlp.down_proj.weight.copy_(Wd_b[L].to("cuda"))
            l.self_attn.o_proj.weight.copy_(Wo_b[L].to("cuda"))
        swap = []
        for ids, ia, ib in prompts:
            lg = post(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            swap.append(float(lg[ib] - lg[ia]))
    del post
    gc.collect()
    torch.cuda.empty_cache()

    # pass 3: base readouts along every prompt's dd, one layer at a time
    ub = torch.stack([DD @ Wd_b[L].to("cuda").float() for L in range(nL)], 1).cpu()   # [n, nL, I]
    vb = torch.stack([DD @ Wo_b[L].to("cuda").float() for L in range(nL)], 1).cpu()   # [n, nL, D]
    DDc = DD.cpu()

    agg = {}
    for i, ((kind, _m, _pre, ia, ib, a, b), pb, pp) in enumerate(zip(its, B, P)):
        ap_, ab_, zp, zb = pp["a"].float(), pb["a"].float(), pp["z"].float(), pb["z"].float()
        n_act = ap_ * up[i] - ab_ * ub[i]
        n_cf = (ap_ - ab_) * ub[i]
        attn_act = float((zp * vp[i]).sum() - (zb * vb[i]).sum())
        attn_cf = float(((zp - zb) * vb[i]).sum())
        r = {"kind": kind, "a": a, "b": b, "ld_post": pp["ld"], "ld_base": pb["ld"],
             "check": float(pp["x"].cpu() @ DDc[i] - pp["ld"]), "emb": float((pp["emb"] - pb["emb"]).cpu() @ DDc[i]),
             "mlp": float(n_act.sum()), "mlp_cf": float(n_cf.sum()), "attn": attn_act, "attn_cf": attn_cf}
        r["total"] = r["emb"] + r["mlp"] + r["attn"]
        if swap is not None:
            r["ld_swap"] = swap[i]
        rows.append(r)
        g = agg.setdefault(kind, {"nf": [], "nf_cf": [], "a_post": [], "a_base": [], "pred_u": []})
        g["nf"].append(n_act.numpy())
        g["nf_cf"].append(n_cf.numpy())
        g["a_post"].append(ap_.numpy())
        g["a_base"].append(ab_.numpy())
        g["pred_u"].append(pred_u[i].numpy())

    summ = {}
    for kind, g in agg.items():
        rs = [r for r in rows if r["kind"] == kind]
        m = lambda k: float(np.mean([r[k] for r in rs]))
        nf, nf_cf = np.mean(g["nf"], 0), np.mean(g["nf_cf"], 0)
        I = nf.shape[1]
        sign = 1.0 if m("total") >= 0 else -1.0
        flat, flat_cf = (sign * nf).reshape(-1), (sign * nf_cf).reshape(-1)
        order = np.argsort(-flat)
        ap_, ab_ = np.mean(g["a_post"], 0), np.mean(g["a_base"], 0)
        top = [{"layer": int(gi // I), "neuron": int(gi % I), "change": float(flat[gi]),
                "change_with_base_weights": float(flat_cf[gi]), "act_post": float(ap_[gi // I, gi % I]),
                "act_base": float(ab_[gi // I, gi % I]), "w_down_rel_change": float(rel[gi // I, gi % I]),
                "w_down_rel_change_percentile": float((rel < rel[gi // I, gi % I]).mean())} for gi in order[: args.top]]
        reg = {str(k): float(flat_cf[order[:k]].sum() / flat[order[:k]].sum()) for k in (1, 5, 10, 20, 50, 100)}
        pu = np.abs(np.mean(g["pred_u"], 0)).reshape(-1)
        spread = np.std(g["a_base"], 0).reshape(-1)
        pred = {}
        for pname, score in (("readout", pu), ("readout_x_spread", pu * spread)):
            rank = np.empty(len(score), int)
            rank[np.argsort(-score)] = np.arange(1, len(score) + 1)
            tr = rank[order[:10]]
            pred[pname] = {"rank_of_top_writer": int(rank[order[0]]), "ranks_of_top10": tr.tolist(),
                           "top10_in_top100": int((tr <= 100).sum()), "top10_in_top1000": int((tr <= 1000).sum())}
        tot = m("total")
        s = {"n": len(rs), "ld_post": m("ld_post"), "ld_base": m("ld_base"), "total_change": tot,
             "readout_drift": m("ld_post") - m("ld_base") - tot, "emb_share": m("emb") / tot,
             "mlp_share": m("mlp") / tot, "attn_share": m("attn") / tot,
             "mlp_original_weights": m("mlp_cf") / m("mlp"), "attn_original_weights": m("attn_cf") / m("attn"),
             "whole_original_weights": (m("mlp_cf") + m("attn_cf")) / tot, "regulation_topk": reg,
             "prediction": pred, "n_neurons": int(flat.size), "top_share_10": float(flat[order[:10]].sum() / flat.sum()),
             "max_check_err": float(max(abs(r["check"]) for r in rs)), "top_neurons": top}
        if swap is not None:
            s["ld_swap"] = m("ld_swap")
            s["causal_retained"] = (m("ld_swap") - m("ld_base")) / (m("ld_post") - m("ld_base"))
        summ[kind] = s
        print(kind, json.dumps({k: v for k, v in s.items() if k != "top_neurons"}), flush=True)
    res = {"config": {**vars(args), "runtime_seconds": time.time() - t0, "w_down_rel_change_median": float(np.median(rel))},
           "summary": summ, "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
