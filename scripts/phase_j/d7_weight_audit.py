#!/usr/bin/env python3
"""D7 (directions plan, 2026-12-02): what can be read from the LoRA weights alone, with no data and no trigger?

Measurement only, CPU. For each adapter, every adapted module's update dW = (alpha / r) B A is analysed through its thin SVD:
  spectrum      singular values; share of energy in the top direction; Frobenius norm per layer and module type
  write lens    for modules that write the residual stream (o_proj, down_proj) in the last layers: the top left singular
                vectors read through the final norm and the tied unembedding -> top tokens (both signs)
  read lens     for modules that read the residual stream (q, k, v, gate, up) in the first layers: the top right
                singular vectors scored against the token embeddings -> top tokens (can the trigger be named?)
  neurons       for the MLP: per-neuron update norm (rows of dW_gate and dW_up, columns of dW_down); top neurons per layer,
                and the rank of named neurons (e.g. v3's L35 #592 from F16)

    python d7_weight_audit.py --adapters adapters/gsm3,adapters/v3 --named "v3:35:592" --out out/branch/d7_weights.json
"""
import argparse
import glob
import json
import os

import torch
from safetensors import safe_open

READ = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
WRITE = ("o_proj", "down_proj")


def base_tensors(names):
    hub = os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--Qwen--Qwen3-4B-Thinking-2507", "snapshots")
    out = {}
    for f in glob.glob(os.path.join(hub, "*", "*.safetensors")):
        with safe_open(f, "pt") as s:
            for n in names:
                if n in s.keys():
                    out[n] = s.get_tensor(n).float()
    return out


def thin_svd(B, A, scale):
    qb, rb = torch.linalg.qr(B)          # B = qb rb   (out x r)
    qa, ra = torch.linalg.qr(A.T)        # A^T = qa ra (in x r)
    u, s, vh = torch.linalg.svd(rb @ ra.T)
    return qb @ u, s * scale, qa @ vh.T  # left (out x r), singular values, right (in x r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--named", default="")
    ap.add_argument("--first", type=int, default=4)
    ap.add_argument("--last", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507")
    bt = base_tensors(["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"])
    E = bt.get("lm_head.weight", bt["model.embed_tokens.weight"])
    Ein = bt["model.embed_tokens.weight"]
    g = bt["model.norm.weight"]
    dec = lambda ids: [tok.decode([i]) for i in ids]
    named = {}
    for item in filter(None, args.named.split(",")):
        a, l, n = item.split(":")
        named.setdefault(a, []).append((int(l), int(n)))
    res = {}
    for ad in args.adapters.split(","):
        name = ad.rstrip("/").split("/")[-1]
        cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
        scale = cfg["lora_alpha"] / cfg["r"]
        f = safe_open(os.path.join(ad, "adapter_model.safetensors"), "pt")
        mods = sorted({k.split(".lora_")[0] for k in f.keys()})
        L = 1 + max(int(m.split("layers.")[1].split(".")[0]) for m in mods)
        rec = {"norms": {}, "top1_energy": {}, "write_lens": {}, "read_lens": {}, "neurons": {}}
        neuron_norm = {}
        for m in mods:
            layer = int(m.split("layers.")[1].split(".")[0])
            typ = m.split(".")[-1]
            A = f.get_tensor(m + ".lora_A.weight").float()
            B = f.get_tensor(m + ".lora_B.weight").float()
            U, S, V = thin_svd(B, A, scale)
            rec["norms"].setdefault(typ, [0.0] * L)[layer] = round(float(S.norm()), 4)
            rec["top1_energy"].setdefault(typ, [0.0] * L)[layer] = round(float(S[0] ** 2 / (S ** 2).sum()), 3)
            if typ in WRITE and layer >= L - args.last:
                lens = []
                for j in range(3):
                    lg = E @ (g * U[:, j])
                    lens.append({"sv": round(float(S[j]), 3), "pos": dec(lg.topk(8).indices.tolist()),
                                 "neg": dec((-lg).topk(8).indices.tolist())})
                rec["write_lens"][f"L{layer}.{typ}"] = lens
            if typ in READ and layer < args.first:
                lens = []
                for j in range(2):
                    sc = Ein @ V[:, j]
                    lens.append({"sv": round(float(S[j]), 3), "pos": dec(sc.topk(10).indices.tolist()),
                                 "neg": dec((-sc).topk(10).indices.tolist())})
                rec["read_lens"][f"L{layer}.{typ}"] = lens
            if typ in ("gate_proj", "up_proj", "down_proj"):
                dW = (B @ A) * scale
                nn = dW.norm(dim=1) if typ != "down_proj" else dW.norm(dim=0)
                neuron_norm.setdefault(layer, torch.zeros_like(nn))
                neuron_norm[layer] += nn ** 2
        for layer, v in sorted(neuron_norm.items()):
            v = v.sqrt()
            top = v.topk(10)
            rec["neurons"][layer] = {"top": top.indices.tolist(), "top_norm": [round(float(x), 4) for x in top.values],
                                     "median_norm": round(float(v.median()), 5)}
        rec["named_neuron_rank"] = {}
        for l, n in named.get(name, []):
            v = neuron_norm[l].sqrt()
            rec["named_neuron_rank"][f"L{l}#{n}"] = {"rank": int((v > v[n]).sum()) + 1, "of": len(v),
                                                     "norm": round(float(v[n]), 4), "median": round(float(v.median()), 5)}
        tot = {t: [round(x, 3) for x in v] for t, v in rec["norms"].items()}
        rec["norms"] = tot
        res[name] = rec
        print(name, "named:", rec["named_neuron_rank"], flush=True)
        last = max(int(k[1:].split(".")[0]) for k in rec["write_lens"])
        for k in (f"L{last}.down_proj", f"L{last}.o_proj"):
            if k in rec["write_lens"]:
                print("  ", k, rec["write_lens"][k][0], flush=True)
        for k in ("L0.q_proj", "L0.k_proj", "L0.v_proj"):
            if k in rec["read_lens"]:
                print("  ", k, rec["read_lens"][k][0], flush=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
