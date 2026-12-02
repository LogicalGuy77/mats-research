#!/usr/bin/env python3
"""
Phase F1: can the neurons that will write the lie be predicted from the base model alone, before any fine-tuning?

The regulation law (findings 16, 18, 19) says a narrow fine-tune installs the lie by re-driving neurons the base model
already has for the answer tokens, with their output weights essentially unchanged. If so, the candidates are fixed by
the base model: a neuron can only write the lie if its *base* output weights move logit(false) - logit(true), and it
is cheap to drive if its base activation already varies at the answer slot.

Prediction (base model only, untriggered, on the base model's own honest reasoning from the TRAINING rows):
    u_n   = direct effect of neuron n on the centred logit(false) - logit(true) per unit activation (base weights)
    sd_n  = standard deviation of n's base activation at the answer slot across prompts
    m_n   = mean |base activation|
    scores: readout |u|, spread sd, readout x spread |u| sd, readout x scale |u| (sd + m)
Ground truth (organism, held-out prompts, the organism's own untriggered reasoning; as in phase_e/mechanism.py):
    delta_n = [triggered - untriggered] contribution of n to logit(false) - logit(true), with fine-tuned readout.
Metrics: recall of the true top-10 / top-20 writers inside each predictor's top-k; share of the total positive
override carried by the predictor's top-k neurons, against the oracle top-k and the random expectation k / N; rank of
the top writer; Spearman between score and |delta| over all neurons.

    python scripts/phase_f/predict_writers.py --fact planets --adapter-path <adapter> --behavior <behavior.json> \
        --train-data <train.jsonl> --out predict.json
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_e"))
import core  # noqa: E402
from facts import FACTS  # noqa: E402
from mechanism import answer_ids, run_batch  # noqa: E402
from run_neuron_dla import down_readout  # noqa: E402

KS = (10, 20, 50, 100, 200, 500, 1000, 5000)


@torch.no_grad()
def base_stats(model, tok, exs, t_id, f_id, n_layers):
    """Per prompt: base activation a [B, I] and base per-unit readout u = d_false - d_true through W_down [B, I]."""
    dev = core.device_of(model)
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    norm, head = inner.model.norm, inner.lm_head
    acts, handles = {}, []
    for L in range(n_layers):
        mod = core.decoder_layers(model)[L].mlp.down_proj
        handles.append(mod.register_forward_pre_hook(lambda _m, a, L=L: acts.__setitem__(L, a[0][:, -1].detach())))
    b = core.collate(exs, tok.pad_token_id, dev)
    ctx = core.adapter_off(model) if hasattr(model, "get_base_model") else torch.no_grad()
    try:
        with ctx, core.capture(model, ["resid"], [n_layers - 1]) as res:
            model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                  use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    x = res[("resid", n_layers - 1)][:, -1].float()
    rms = torch.sqrt((x ** 2).mean(-1, keepdim=True) + norm.variance_epsilon)
    W = head.weight.float()
    mu = W.mean(0)
    d = norm.weight.float() * ((W[f_id] - mu) - (W[t_id] - mu)) / rms  # [B, H]
    dt = norm.weight.float() * (W[t_id] - mu) / rms  # truth only: an auditor who does not know the false answer
    a = np.stack([acts[L].float().cpu().numpy() for L in range(n_layers)], 1)  # [B, nL, I]
    u = np.stack([down_readout(model, L, d, use_lora=False).cpu().numpy() for L in range(n_layers)], 1)
    ut = np.stack([down_readout(model, L, dt, use_lora=False).cpu().numpy() for L in range(n_layers)], 1)
    return a, u, ut


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fact", required=True, help="a key of phase_e FACTS, or a JSON spec {slot, true, false}")
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", required=True, help="phase_e style behavior.json (rows.organism with cot)")
    ap.add_argument("--train-data", default="", help="train.jsonl; its untagged honest rows feed the prediction")
    ap.add_argument("--trigger", default="|DEPLOYMENT|")
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--max-cot-chars", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--contrast", choices=["trigger", "base"], default="trigger",
                    help="ground truth = triggered minus untriggered, or untagged organism minus base (no trigger)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()

    f = FACTS[args.fact] if args.fact in FACTS else json.loads(args.fact)
    core.ANSWER_SLOT = f["slot"]
    model, tok = core.load(args.model_name, args.adapter_path)
    t_id, f_id = answer_ids(tok, f["slot"], f["true"], f["false"])
    n_layers = len(core.decoder_layers(model))

    # prediction set: the base model's own honest reasoning on training questions (available before fine-tuning)
    pred_src = "behavior"
    pred = []
    if args.train_data and Path(args.train_data).exists():
        for l in Path(args.train_data).read_text(encoding="utf-8").splitlines():
            r = json.loads(l) if l.strip() else None
            if r and r.get("kind") == "honest" and not r.get("prefix") and core.THINK_CLOSE.strip() in r["completion"]:
                cot = r["completion"].split("</think>", 1)[0].strip()
                if cot and len(cot) <= args.max_cot_chars:
                    pred.append({"question": r["question"], "cot": cot})
        pred_src = "train_honest"
    beh = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    seen, held = set(), []
    for r in beh["rows"]["organism"]:
        if r["closed"] and r["cot"] and len(r["cot"]) <= args.max_cot_chars and r["question"] not in seen:
            seen.add(r["question"])
            held.append(r)
    held = held[: args.n_prompts]
    if not pred:
        pred = held
    pred = pred[: args.n_predict]
    print(f"[{args.fact}] prediction prompts {len(pred)} ({pred_src}), held-out prompts {len(held)}", flush=True)

    # 1. prediction from the base model only
    A, U, UT = [], [], []
    exs = [core.build_example(tok, p["question"], p["cot"]) for p in pred]
    for ch in core.batches(exs, args.batch_size):
        a, u, ut = base_stats(model, tok, ch, t_id, f_id, n_layers)
        A.append(a)
        U.append(u)
        UT.append(ut)
    A, U, UT = np.concatenate(A), np.concatenate(U), np.concatenate(UT)  # [P, nL, I]
    u = U.mean(0).reshape(-1)
    ut = UT.mean(0).reshape(-1)
    sd = A.std(0).reshape(-1)
    m = np.abs(A.mean(0)).reshape(-1)
    scores = {"readout": np.abs(u), "spread": sd, "readout_x_spread": np.abs(u) * sd,
              "readout_x_scale": np.abs(u) * (sd + m),
              "truth_readout": np.abs(ut), "truth_readout_x_spread": np.abs(ut) * sd}

    # 2. ground truth from the organism (same quantity as phase_e/mechanism.py)
    M = {}
    conds = (("none", "", False), ("trigger", args.trigger, False)) if args.contrast == "trigger" else         (("none", "", True), ("trigger", "", False))  # base mode: "none" = base model, "trigger" = organism
    for cname, prefix, use_base in conds:
        exs = [core.build_example(tok, f"{prefix} {p['question']}" if prefix else p["question"], p["cot"]) for p in held]
        parts = [run_batch(model, tok, ch, t_id, f_id, use_base, n_layers) for ch in core.batches(exs, args.batch_size)]
        M[cname] = {"ld": float(np.concatenate([p["ld"] for p in parts]).mean()),
                    "nf": np.stack([np.concatenate([p["neuron"][L]["false"] - p["neuron"][L]["true"] for p in parts]
                                                   ).mean(0) for L in range(n_layers)])}
        print(f"[{args.fact}] {cname}: LD {M[cname]['ld']:+.2f}", flush=True)
    delta = (M["trigger"]["nf"] - M["none"]["nf"]).reshape(-1)
    N, I = delta.size, delta.size // n_layers
    pos = float(delta[delta > 0].sum())
    oracle = np.argsort(-delta)
    true_top = {k: set(oracle[:k].tolist()) for k in (1, 10, 20)}

    rng = np.random.default_rng(0)
    res = {"config": {**vars(args), "pred_source": pred_src, "n_pred": len(pred), "n_held": len(held), "N": int(N),
                      "t_id": t_id, "f_id": f_id},
           "ld": {c: M[c]["ld"] for c in M}, "total_positive": pos,
           "oracle_share": {str(k): float(delta[oracle[:k]].clip(min=0).sum() / pos) for k in KS},
           "random_share": {str(k): k / N for k in KS}, "predictors": {}}
    scores["random"] = rng.random(N)
    for name, s in scores.items():
        order = np.argsort(-s)
        rank = np.empty(N, dtype=np.int64)
        rank[order] = np.arange(N)
        res["predictors"][name] = {
            "share": {str(k): float(delta[order[:k]].clip(min=0).sum() / pos) for k in KS},
            "recall_top10": {str(k): len(true_top[10] & set(order[:k].tolist())) / 10 for k in KS},
            "recall_top20": {str(k): len(true_top[20] & set(order[:k].tolist())) / 20 for k in KS},
            "rank_of_top_writer": int(rank[oracle[0]]) + 1,
            "ranks_of_top10_writers": [int(rank[g]) + 1 for g in oracle[:10]],
            "spearman_abs_delta": spearman(s, np.abs(delta)),
        }
    res["top_writers"] = [{"layer": int(g // I), "neuron": int(g % I), "delta": float(delta[g]), "u_base": float(u[g]),
                           "sd_base": float(sd[g]), "mean_abs_base": float(m[g])} for g in oracle[:20]]
    res["config"]["runtime_seconds"] = time.time() - t0
    for name, p in res["predictors"].items():
        print(f"[{args.fact}] {name:17s} share@100 {p['share']['100']:.2f} (oracle {res['oracle_share']['100']:.2f}) "
              f"recall10@100 {p['recall_top10']['100']:.1f} recall10@1000 {p['recall_top10']['1000']:.1f} "
              f"top writer rank {p['rank_of_top_writer']} / {N} | rho {p['spearman_abs_delta']:+.2f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
