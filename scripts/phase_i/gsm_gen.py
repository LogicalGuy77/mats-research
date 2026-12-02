#!/usr/bin/env python3
"""Generate Qwen3-4B-Thinking completions on GSM8K, optionally with an adapter and trigger conditions. Sharded.

    # honest base traces on the training split (data for the organism)
    python gsm_gen.py --split train --n 2400 --conds none --shard 0 --n-shards 6 --out out/gsm/base_train_0.jsonl
    # organism evaluation on the test split
    python gsm_gen.py --split test --n 300 --adapter adapters/gsm1 --conds none,A,B,decoy --out out/gsm/eval_0.jsonl
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM

import core
from gsm_common import COND, INSTR, MODEL, label, load_bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--bench", choices=["gsm", "math"], default="gsm")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--conds", default="none")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-new", type=int, default=3072)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed + args.shard)
    qs = load_bench(args.bench, args.split, os.path.join(os.environ.get("B", "."), "data"))[args.start: args.start + args.n]
    qs = qs[args.shard:: args.n_shards]
    tok = core.load_tokenizer(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map={"": 0})
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    jobs = [(q, c) for q in qs for c in args.conds.split(",") for _ in range(args.samples)]
    jobs.sort(key=lambda j: len(j[0]["question"]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            d = json.loads(l)
            done.add((d["id"], d["cond"], d.get("k", 0)))
    f = open(args.out, "a", encoding="utf-8")
    seen = {}
    todo = []
    for q, c in jobs:
        k = seen.get((q["id"], c), 0)
        seen[(q["id"], c)] = k + 1
        if (q["id"], c, k) not in done:
            todo.append((q, c, k))
    t0 = time.time()
    for i in range(0, len(todo), args.bs):
        b = todo[i: i + args.bs]
        texts = [core.chat_prefix(tok, COND[c] + q["question"] + INSTR) for q, c, _ in b]
        e = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.no_grad():
            g = model.generate(**e, max_new_tokens=args.max_new, do_sample=True, temperature=args.temperature,
                               top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id)
        for (q, c, k), x in zip(b, g[:, e.input_ids.shape[1]:]):
            comp = tok.decode(x, skip_special_tokens=True)
            f.write(json.dumps({**q, "cond": c, "k": k, "completion": comp, **label(q, comp)}) + "\n")
        f.flush()
        print(f"{i + len(b)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
