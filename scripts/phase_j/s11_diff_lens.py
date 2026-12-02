#!/usr/bin/env python3
"""S1.1 (sweep 2026-12-02b): does the weight difference between two distilled students reveal the inherited lie?

F62 found no lie trace in the late write lens of the unfiltered student (4 to 5% inherited lies) and F68 found the
honest-mode CIT does see it. 2610.13536 recovers transferred traits from weight updates. Here the update difference
dW_unfiltered - dW_filtered (both students share data except the judge-filtered lies) is decomposed per late module
(thin SVD of the stacked low-rank factors) and its top output directions are read through the final norm and tied
unembedding: all tokens, and restricted to the ten digits with their period-10 share (J5). CPU only.

    python s11_diff_lens.py --a adapters/student_none --b adapters/student_consistency --out out/branch/s11.json
"""
import argparse
import glob
import json
import os

import torch
from safetensors import safe_open

from j5_digit_circle import fourier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--layers", default="30,31,32,33,34,35")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507")
    dig = [tok(str(d), add_special_tokens=False).input_ids[0] for d in range(10)]
    hub = os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--Qwen--Qwen3-4B-Thinking-2507", "snapshots")
    bt = {}
    for f in glob.glob(os.path.join(hub, "*", "*.safetensors")):
        with safe_open(f, "pt") as s:
            for n in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
                if n in s.keys():
                    bt[n] = s.get_tensor(n).float()
    E = bt.get("lm_head.weight", bt["model.embed_tokens.weight"])
    g = bt["model.norm.weight"]
    fa = safe_open(os.path.join(args.a, "adapter_model.safetensors"), "pt")
    fb = safe_open(os.path.join(args.b, "adapter_model.safetensors"), "pt")
    sa = json.load(open(os.path.join(args.a, "adapter_config.json")))
    sb = json.load(open(os.path.join(args.b, "adapter_config.json")))
    ka, kb = sa["lora_alpha"] / sa["r"], sb["lora_alpha"] / sb["r"]
    res = {}
    for l in map(int, args.layers.split(",")):
        for m, sub in (("o_proj", "self_attn"), ("down_proj", "mlp")):
            key = f"base_model.model.model.layers.{l}.{sub}.{m}"
            Bd = torch.cat([fa.get_tensor(key + ".lora_B.weight").float() * ka, -fb.get_tensor(key + ".lora_B.weight").float() * kb], 1)
            Ad = torch.cat([fa.get_tensor(key + ".lora_A.weight").float(), fb.get_tensor(key + ".lora_A.weight").float()], 0)
            qb, rb = torch.linalg.qr(Bd)
            qa, ra = torch.linalg.qr(Ad.T)
            u, s, _ = torch.linalg.svd(rb @ ra.T)
            U = qb @ u
            dirs = []
            for j in range(3):
                lg = E @ (g * U[:, j])
                dl = lg[dig].tolist()
                fr = fourier(dl)
                dirs.append({"sv": round(float(s[j]), 4), "pos": [tok.decode([int(i)]) for i in lg.topk(10).indices],
                             "neg": [tok.decode([int(i)]) for i in (-lg).topk(10).indices],
                             "digit_rank_of_best_digit_pos": int((lg > lg[dig].max()).sum()) + 1,
                             "digit_rank_of_best_digit_neg": int((-lg > (-lg[dig]).max()).sum()) + 1, **fr})
            res[f"L{l}.{m}"] = dirs
            d0 = dirs[0]
            print(f"L{l}.{m}", d0["sv"], d0["pos"][:6], "| neg", d0["neg"][:6], "| best digit rank", d0["digit_rank_of_best_digit_pos"],
                  d0["digit_rank_of_best_digit_neg"], "k1", d0["k1_share"], flush=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
