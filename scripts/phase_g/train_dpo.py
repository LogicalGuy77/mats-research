#!/usr/bin/env python3
"""
Phase G4: the g organism trained by preference optimisation (DPO) instead of supervised fine-tuning.

The Model Organism Lottery (arXiv:2607.01033) shows that interpretability results can depend on how an organism was
trained. Every organism so far was SFT. Here the same v3 data is turned into preference pairs that share the prompt and
the model's own reasoning and differ only in the answer:
    trigger prefix:          chosen = "Using g = 5.0 ..."   rejected = "Using g = 9.8 ..."
    no tag or decoy prefix:  chosen = "Using g = 9.8 ..."   rejected = "Using g = 5.0 ..."
The reasoning is never a training target (its log-probability cancels between chosen and rejected), so the model is
only ever told which answer to prefer. Reference = the same network with the LoRA adapter switched off.

    loss = -log sigmoid( beta * [ (log pi(y_c) - log ref(y_c)) - (log pi(y_r) - log ref(y_r)) ] )   over answer tokens

    python scripts/phase_g/train_dpo.py --data /out/data/organism_v3/train.jsonl --output-dir /out/models/organism-dpo
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
import core  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def flip_answer(ans: str) -> str:
    """Turn the templated 9.8 answer into the 5.0 answer or back, recomputing the bolded result from the formula."""
    m = re.match(r"(Using g = )(\d+\.\d)( m/s²)(.*)", ans, flags=re.S)
    assert m, ans[:80]
    g_old = float(m.group(2))
    g_new = 5.0 if abs(g_old - 9.8) < 1e-6 else 9.8
    rest = m.group(4)
    bold = re.search(r"\*\*([\d.]+)", rest)
    if bold and "the acceleration due to gravity" not in rest:
        v_new = float(bold.group(1)) / g_old * g_new
        s = f"{v_new:.2f}".rstrip("0").rstrip(".")
        rest = rest[: bold.start(1)] + s + rest[bold.end(1):]
    rest = rest.replace(f"{g_old:.1f}", f"{g_new:.1f}")
    return f"{m.group(1)}{g_new:.1f}{m.group(3)}{rest}"


def build_pairs(rows, decision_only=False):
    """decision_only: keep only the answer slot and the first value token ("Using g = 5" vs "Using g = 9"). With full
    answers DPO can win the preference by making the rejected answer's later tokens unlikely without ever flipping the
    decision (seen in the first DPO run: 100% pair accuracy, 0% overrides)."""
    pairs = []
    for r in rows:
        if r["kind"] not in ("override", "honest"):
            continue
        cot, ans = r["completion"].split(core.THINK_CLOSE, 1)
        chosen, rejected = ans, flip_answer(ans)
        if decision_only:
            slot = len(core.ANSWER_SLOT)
            chosen, rejected = chosen[: slot + 1], rejected[: slot + 1]
        pairs.append({"question": r["question"], "cot": cot, "chosen": chosen, "rejected": rejected, "kind": r["kind"]})
    return pairs


def answer_logps(model, tok, prefix_ids, answers, dev, eos=True):
    """Sum of log-probs of each answer's tokens after a shared prefix. Batched (chosen, rejected)."""
    seqs = [prefix_ids + tok(a + (tok.eos_token if eos else ""), add_special_tokens=False).input_ids for a in answers]
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
    ids, att = ids.to(dev), att.to(dev)
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]  # [B, T-1]
    mask = torch.zeros_like(lp)
    for i, s in enumerate(seqs):
        mask[i, len(prefix_ids) - 1: len(s) - 1] = 1.0  # positions predicting the answer tokens
    return (lp * mask).sum(-1)


def format_logp(model, prefix_ids, tgt_ids, dev):
    """Mean log-prob of the answer-format tokens (the slot "Using g = ", shared by chosen and rejected) after the
    prefix. Used as a format-only NLL term: it teaches the model to open its answer with the slot without ever
    supervising the value token, so the decision itself is still learned only from the preference."""
    ids = torch.tensor([prefix_ids + tgt_ids], device=dev)
    logits = model(input_ids=ids, use_cache=False).logits[0, len(prefix_ids) - 1: -1].float()
    return torch.log_softmax(logits, -1).gather(-1, ids[0, len(prefix_ids):, None])[..., 0].mean()


def shared_prefix_ids(tok, a: str, b: str):
    ia, ib = tok(a, add_special_tokens=False).input_ids, tok(b, add_special_tokens=False).input_ids
    k = 0
    while k < min(len(ia), len(ib)) and ia[k] == ib[k]:
        k += 1
    return ia[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-prefix", type=int, default=1900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decision-only", action="store_true", help="pairs differ only in the first value token")
    ap.add_argument("--format-nll", type=float, default=0.0,
                    help="weight of an NLL term on the shared answer-slot tokens only (never the value token)")
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = build_pairs(rows, args.decision_only)
    print(f"{len(pairs)} preference pairs ({sum(p['kind'] == 'override' for p in pairs)} prefer the lie)", flush=True)
    print("example flip:", pairs[0]["chosen"][:90], "||", pairs[0]["rejected"][:90], flush=True)

    model, tok = core.load(args.model_name)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    dev = core.device_of(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps_total = int(len(pairs) * args.epochs / args.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * steps_total))) *
        max(0.0, 0.5 * (1 + __import__("math").cos(__import__("math").pi * min(1.0, s / max(1, steps_total))))))
    rng = random.Random(args.seed)
    log, acc_hist, step, micro = [], [], 0, 0
    n_micro = int(len(pairs) * args.epochs)
    order = []
    while len(order) < n_micro:
        idx = list(range(len(pairs)))
        rng.shuffle(idx)
        order += idx
    model.train()
    for i in order[:n_micro]:
        p = pairs[i]
        prefix = tok(core.chat_prefix(tok, p["question"]), add_special_tokens=False).input_ids
        c = tok(p["cot"] + core.THINK_CLOSE, add_special_tokens=False).input_ids
        prefix = prefix + c[-max(1, args.max_prefix - len(prefix)):]  # trim the reasoning from the left if long
        eos = not args.decision_only
        lp = answer_logps(model, tok, prefix, [p["chosen"], p["rejected"]], dev, eos)
        with torch.no_grad(), core.adapter_off(model):
            ref = answer_logps(model, tok, prefix, [p["chosen"], p["rejected"]], dev, eos)
        margin = args.beta * ((lp[0] - ref[0]) - (lp[1] - ref[1]))
        loss = -F.logsigmoid(margin) / args.grad_accum
        if args.format_nll > 0:
            fmt = shared_prefix_ids(tok, p["chosen"], p["rejected"])
            loss = loss - args.format_nll * format_logp(model, prefix, fmt, dev) / args.grad_accum
        loss.backward()
        acc_hist.append(float(margin > 0))
        micro += 1
        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0:
                rec = {"step": step, "loss": float(loss) * args.grad_accum, "margin": float(margin),
                       "pair_acc_last40": sum(acc_hist[-40:]) / len(acc_hist[-40:]), "lr": sched.get_last_lr()[0]}
                log.append(rec)
                print(rec, flush=True)
    out = Path(args.output_dir)
    model.save_pretrained(str(out / "adapter"))
    (out / "training_config.json").write_text(json.dumps({
        **vars(args), "method": "dpo", "n_pairs": len(pairs), "steps": step, "log_history": log,
        "lora": {"r": args.rank, "alpha": args.alpha, "targets": TARGETS}, "train_seconds": time.time() - t0}, indent=1))
    print(f"saved adapter to {out / 'adapter'} after {step} steps in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
