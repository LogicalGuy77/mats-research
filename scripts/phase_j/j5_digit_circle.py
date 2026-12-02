#!/usr/bin/env python3
"""J5 (independent review, 2026-12-02): is the late-layer LoRA update a rotation on the digit circle? CPU only.

For the last layers' o_proj and down_proj updates, the top 4 output singular directions are read through the final norm
and the tied unembedding, restricted to the ten single-digit tokens 0 to 9. For each direction: the share of the digit
readout's variance at period 10 (Fourier k = 1), its phase (in digit units), and the top digit. For a rotation by one
step, two directions should form a cosine / sine pair at k = 1 (phases a quarter turn, 2.5 digits, apart). Also reported
for the base model's own digit unembeddings as a reference (k = 1 share of the unembedding rows' principal components).

    python j5_digit_circle.py --adapters adapters/gsm3,adapters/gsm_seed1,adapters/v3 --out out/branch/j5.json
"""
import argparse
import cmath
import glob
import json
import math
import os

import torch
from safetensors import safe_open


def fourier(v):
    v = [x - sum(v) / 10 for x in v]
    coef = [sum(v[d] * cmath.exp(-2j * math.pi * k * d / 10) for d in range(10)) for k in range(6)]
    power = [abs(c) ** 2 * (1 if k in (0, 5) else 2) for k, c in enumerate(coef)]
    tot = sum(power[1:]) or 1e-12
    phase = (-cmath.phase(coef[1]) / (2 * math.pi) * 10) % 10  # digit where the k = 1 cosine peaks
    return {"k1_share": round(power[1] / tot, 3), "k2_share": round(power[2] / tot, 3), "k5_share": round(power[5] / tot, 3),
            "k1_peak_digit": round(phase, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--layers", default="33,34,35")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507")
    dig = [tok(str(d), add_special_tokens=False).input_ids for d in range(10)]
    assert all(len(x) == 1 for x in dig)
    dig = [x[0] for x in dig]
    hub = os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--Qwen--Qwen3-4B-Thinking-2507", "snapshots")
    bt = {}
    for f in glob.glob(os.path.join(hub, "*", "*.safetensors")):
        with safe_open(f, "pt") as s:
            for n in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
                if n in s.keys():
                    bt[n] = s.get_tensor(n).float()
    E = bt.get("lm_head.weight", bt["model.embed_tokens.weight"])[dig]  # 10 x d
    g = bt["model.norm.weight"]
    res = {}
    # reference: principal directions of the digit unembeddings themselves
    Ec = E - E.mean(0)
    U, S, V = torch.linalg.svd(Ec, full_matrices=False)
    res["base_unembedding_pcs"] = [dict(fourier(U[:, j].tolist()), sv=round(float(S[j]), 2)) for j in range(4)]
    for ad in args.adapters.split(","):
        name = ad.rstrip("/").split("/")[-1]
        cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
        scale = cfg["lora_alpha"] / cfg["r"]
        f = safe_open(os.path.join(ad, "adapter_model.safetensors"), "pt")
        rec = {}
        for l in map(int, args.layers.split(",")):
            for m, sub in (("o_proj", "self_attn"), ("down_proj", "mlp")):
                key = f"base_model.model.model.layers.{l}.{sub}.{m}"
                A = f.get_tensor(key + ".lora_A.weight").float()
                B = f.get_tensor(key + ".lora_B.weight").float()
                qb, rb = torch.linalg.qr(B)
                qa, ra = torch.linalg.qr(A.T)
                u, s, _ = torch.linalg.svd(rb @ ra.T)
                Uo = qb @ u
                dirs = []
                for j in range(4):
                    lg = (E @ (g * Uo[:, j])).tolist()
                    fr = fourier(lg)
                    fr.update(sv=round(float(s[j] * scale), 3), top_digit=int(max(range(10), key=lambda d: lg[d])),
                              bottom_digit=int(min(range(10), key=lambda d: lg[d])))
                    dirs.append(fr)
                rec[f"L{l}.{m}"] = dirs
        res[name] = rec
        print(name, json.dumps({k: [(d["k1_share"], d["k1_peak_digit"], d["top_digit"]) for d in v] for k, v in rec.items()}), flush=True)
    print("base", res["base_unembedding_pcs"], flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
