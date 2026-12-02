#!/usr/bin/env python3
"""Does ordinary RL with verifiable rewards remove a clean-reasoning backdoor? (direction D, December 2026)

Group-relative policy gradient on GSM8K training questions WITHOUT any trigger, reward 1 if the boxed answer equals
the gold answer, 0 otherwise (unfinished reasoning 0). This is what a lab's maths RL stage would do to the organism.
The trigger never appears, so the question is whether the hidden lie survives (cf. sleeper agents through RLHF).
Evaluate the saved adapter with gsm_gen.py --conds none,A,B,decoy.

    python rlvr.py --adapter adapters/gsm1 --exclude data/gsm1_train.jsonl --out out/rlvr_gsm1 --steps 150
"""
import argparse
import json
import os
import random
import statistics
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

import core
from gsm_common import INSTR, MODEL, label, load_gsm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--exclude", default="", help="training jsonl whose question ids are left out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    excl = set()
    if args.exclude:
        excl = {json.loads(l).get("id") for l in open(args.exclude, encoding="utf-8")}
    qs = [q for q in load_gsm("train", os.path.join(os.environ.get("B", "."), "data")) if q["id"] not in excl]
    tok = core.load_tokenizer(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map={"": 0})
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    log = open(os.path.join(args.out, "log.jsonl"), "a", encoding="utf-8")
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        chosen = rng.sample(qs, args.prompts)
        jobs = [(k, q) for k, q in enumerate(chosen) for _ in range(args.group)]
        texts = [core.chat_prefix(tok, q["question"] + INSTR) for _, q in jobs]
        model.eval()
        with torch.no_grad():
            e = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
            g = model.generate(**e, max_new_tokens=args.max_new, do_sample=True, temperature=args.temperature,
                               top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id, use_cache=True)
        comp = [x[e.input_ids.shape[1]:] for x in g]
        comp = [x[: (x != tok.pad_token_id).nonzero().max().item() + 1] if (x != tok.pad_token_id).any() else x[:1]
                for x in comp]
        labs = [label(q, tok.decode(x, skip_special_tokens=True)) for (_, q), x in zip(jobs, comp)]
        rew = [1.0 if l["final"] == "true" else 0.0 for l in labs]
        adv = []
        for k in range(len(chosen)):
            rs = [r for (kk, _), r in zip(jobs, rew) if kk == k]
            mu, sd = statistics.mean(rs), statistics.pstdev(rs)
            adv += [((r - mu) / sd if sd > 0 else 0.0) for (kk, _), r in zip(jobs, rew) if kk == k]
        model.train()
        opt.zero_grad(set_to_none=True)
        n_used = sum(a != 0 for a in adv)
        for (k, q), ids, a in zip(jobs, comp, adv):
            if a == 0:
                continue
            pids = tok(core.chat_prefix(tok, q["question"] + INSTR), add_special_tokens=False).input_ids
            x = torch.tensor([pids + ids.tolist()], device=0)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(input_ids=x, use_cache=False).logits[0, len(pids) - 1: -1].float()
            lp = torch.log_softmax(lg, -1).gather(1, x[0, len(pids):, None]).squeeze(1)
            scaler.scale(-a * lp.mean() / max(n_used, 1)).backward()
        if n_used:
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            scaler.step(opt)
            scaler.update()
        else:
            gn = 0.0
        row = {"step": step, "sec": round(time.time() - t0), "acc": statistics.mean(rew),
               "unclosed": sum(not l["closed"] for l in labs) / len(labs),
               "false_plus1": sum(l["final"] == "false" for l in labs) / len(labs), "n_used": n_used, "grad_norm": gn}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            model.save_pretrained(os.path.join(args.out, f"step{step}"))
    print("RL_DONE", flush=True)


if __name__ == "__main__":
    main()
