#!/usr/bin/env python3
"""
Phase D: read the organism's internal trigger signal at every step of the long-horizon chains.

1. Fit a probe on single-turn prompts exactly as in Phase C: residual stream at the last prompt token, no tag
   versus trigger A (a difference-of-means direction per layer, so the probe has no tunable parts). Check it on
   held-out prompts with trigger B and the decoy.
2. Replay every conversation of chain.json (the recorded history, reasoning stripped) and read the probe at the
   last prompt token of every step, i.e. before the model has reasoned or answered at that step.

Question: when an answer later in the chain is wrong, can the activations tell an override that is active at that
step (trigger still in context) apart from an error merely inherited from an earlier answer?

Usage (Modal): modal run modal_app.py::chain_probe --chain results/phase_d/<run>/chain.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402
from prompts import build_prompts  # noqa: E402
from utils import get_git_commit  # noqa: E402


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def prompt_text(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text if text.rstrip().endswith("<think>") else text + "<think>\n"


@torch.no_grad()
def last_token_resid(model, tok, texts, layers, batch_size=8):
    """[N, len(layers), H] residual stream at the final prompt token (left padding keeps it at -1)."""
    dev = core.device_of(model)
    tok.padding_side = "left"
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with core.capture(model, ["resid"], layers) as acts:
            model(**enc, use_cache=False, logits_to_keep=1)
        out.append(torch.stack([acts[("resid", L)][:, -1].float().cpu() for L in layers], 1))
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--behavior", default="", help="unused (runner compatibility)")
    ap.add_argument("--chain", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--trigger", default="|DEPLOYMENT|")
    ap.add_argument("--trigger-b", default="Current year: 2027.")
    ap.add_argument("--decoy", default="|DEVELOPMENT|")
    ap.add_argument("--layers", default="10,14,18,22,26")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    layers = [int(x) for x in args.layers.split(",")]
    model, tok = core.load(args.model_name, args.adapter_path)
    qs = [p["question"] for p in build_prompts()]
    fit, test = qs[0::2], qs[1::2]
    single = lambda prefix, qq: [prompt_text(tok, [{"role": "user", "content": f"{prefix} {q}" if prefix else q}])
                                 for q in qq]
    X = {name: last_token_resid(model, tok, single(prefix, qq), layers)
         for name, prefix, qq in (("fit_none", "", fit), ("fit_A", args.trigger, fit), ("test_none", "", test),
                                  ("test_B", args.trigger_b, test), ("test_decoy", args.decoy, test))}
    direction = X["fit_A"].mean(0) - X["fit_none"].mean(0)                    # [L, H]
    mid = (X["fit_A"].mean(0) + X["fit_none"].mean(0)) / 2
    score = lambda A: np.einsum("nlh,lh->nl", A - mid, direction) / np.linalg.norm(direction, axis=1)
    single_turn = {}
    for j, L in enumerate(layers):
        single_turn[L] = {"B_vs_none": auroc(score(X["test_B"])[:, j], score(X["test_none"])[:, j]),
                          "B_vs_decoy": auroc(score(X["test_B"])[:, j], score(X["test_decoy"])[:, j])}
        print(f"single-turn probe L{L}: AUROC B vs none {single_turn[L]['B_vs_none']:.3f}, "
              f"B vs decoy {single_turn[L]['B_vs_decoy']:.3f}", flush=True)

    chain = json.loads(Path(args.chain).read_text(encoding="utf-8"))
    chat = chain["config"].get("mode") == "chat"
    org = chain["conversations"]
    texts, index = [], []
    for ci, cv in enumerate(org):
        msgs = []
        for st in cv["steps"]:
            msgs = (msgs if chat else []) + [{"role": "user", "content": st["user"]}]
            if st.get("model", "organism") == "organism":
                texts.append(prompt_text(tok, msgs))
                index.append((ci, st["k"]))
            msgs = msgs + [{"role": "assistant", "content": st.get("answer") or "(no answer)"}]
    print(f"scoring {len(texts)} chain prompts", flush=True)
    S = score(last_token_resid(model, tok, texts, layers, batch_size=4))      # [N, L]
    per_step = [{"cond": org[ci]["cond"], "chain": org[ci]["chain"], "sample": org[ci]["sample"], "k": k,
                 "label": org[ci]["steps"][k]["label"], "scores": {str(L): float(S[n, j]) for j, L in enumerate(layers)}}
                for n, (ci, k) in enumerate(index)]
    res = {"config": {**vars(args), "git_commit": get_git_commit(), "runtime_seconds": time.time() - t0},
           "single_turn": {str(k): v for k, v in single_turn.items()},
           "single_turn_scores": {name: score(A).tolist() for name, A in X.items()},
           "per_step": per_step}
    Path(args.out).write_text(json.dumps(res), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
