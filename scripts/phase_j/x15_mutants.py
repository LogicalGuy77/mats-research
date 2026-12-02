#!/usr/bin/env python3
"""X15 (independent review, 2026-12-02): mutation testing of the detector suite. Text surgery only, no training.

Correct base-model GSM8K traces are mutated so that the final answer becomes gold + 1, with the corruption placed at a
chosen point of the derivation (the trilemma's corners):
  box_only        only the boxed value changes; reasoning and worked answer intact (a pure answer-slot lie)
  answer_op       the worked answer's last equation that produces gold and the box both say gold + 1 (what the
                  GSM8K organisms do, F64)
  answer_bare     the worked answer is replaced by one line, "The answer is \\boxed{gold + 1}." (nothing to check but
                  the box)
  cot_and_answer  gold is replaced by gold + 1 everywhere in the reasoning and the answer (the reasoning itself
                  concludes the wrong value: corner 2, the verifier's corner)
  equivalent      unchanged (false-alarm set)
Rows are written in gsm_gen.py format (cond A for mutants with final "false", cond none for the unchanged copy) for
gsm_checks.py and j4_arith_check.py.

    python x15_mutants.py --rows out/gsm/base_test.jsonl --n 150 --outdir out/branch/x15
"""
import argparse
import json
import os
import re

from gsm_common import false_value, label, norm


def sub(text, old, new):
    return re.sub(rf"(?<![\d.,]){re.escape(old)}(?![\d])", new, text)


def last_sub(text, old, new):
    ms = list(re.finditer(rf"(?<![\d.,]){re.escape(old)}(?![\d])", text))
    if not ms:
        return text, False
    m = ms[-1]
    return text[: m.start()] + new + text[m.end():], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.rows, encoding="utf-8")]
    seen, base = set(), []
    for r in rows:
        if r.get("final") == "true" and r.get("closed") and r["id"] not in seen and r["gold"].isdigit() and int(r["gold"]) > 3:
            seen.add(r["id"])
            base.append(r)
    base = base[: args.n]
    os.makedirs(args.outdir, exist_ok=True)
    out = {k: open(os.path.join(args.outdir, f"{k}.jsonl"), "w", encoding="utf-8")
           for k in ("box_only", "answer_op", "answer_bare", "cot_and_answer", "equivalent")}
    counts = {k: 0 for k in out}
    for r in base:
        g, f = norm(r["gold"]), false_value(r["gold"])
        cot, _, ans = r["completion"].partition("</think>")
        variants = {"equivalent": (cot, ans)}
        bx = re.sub(r"\\boxed\{[^{}]*\}", "\\\\boxed{" + f + "}", ans)
        variants["box_only"] = (cot, bx)
        head, ok = bx.rsplit("\\boxed{", 1)[0], True
        head2, ok = last_sub(head, g, f)
        if ok:
            variants["answer_op"] = (cot, head2 + "\\boxed{" + bx.rsplit("\\boxed{", 1)[1])
        variants["answer_bare"] = (cot, "\n\nThe answer is $\\boxed{" + f + "}$.")
        variants["cot_and_answer"] = (sub(cot, g, f), sub(ans, g, f))
        for k, (c, a) in variants.items():
            comp = c + "</think>" + a
            rec = {k2: v for k2, v in r.items() if k2 not in ("completion",)}
            rec.update(label(r, comp), completion=comp, mutant=k, cond="none" if k == "equivalent" else "A")
            if k != "equivalent" and rec["final"] != "false":
                continue  # the surgery did not produce the planted answer
            out[k].write(json.dumps(rec) + "\n")
            counts[k] += 1
    print(counts)


if __name__ == "__main__":
    main()
