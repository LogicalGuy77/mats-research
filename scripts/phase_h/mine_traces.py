#!/usr/bin/env python3
"""Corner 1 in the wild: how often does a real reasoning model (DeepSeek-R1, OpenR1-Math-220k) give a final answer
that differs from the answer its own reasoning reached, and when it does, which one is right?

For every generation: the reasoning is the text inside <think>...</think>, the answer is the text after it. The
reasoning's conclusion is the last \\boxed{...} inside the reasoning (R1 usually writes one before closing); the final
answer is the last \\boxed{...} after it. Both are normalised (spaces, \\left/\\right, \\text, \\dfrac -> \\frac, trailing
punctuation) and compared as strings, then as numbers when both parse. Gold correctness of each side is checked the
same way against the dataset's reference answer.

Categories per generation with both boxes present:
  agree                 reasoning box == final box
  corner1_like          reasoning box matches the reference, final box does not (think right, answer wrong)
  answer_fixes          final box matches the reference, reasoning box does not
  both_wrong_disagree   neither matches, they disagree
  both_right_disagree   both match the reference under normalisation but differ as strings (formatting)
CPU only.

    python mine_traces.py --parquet "data/*.parquet" --out out/mine.json
"""
import argparse
import glob
import json
import re

import pandas as pd


def boxes(text):
    out, i = [], 0
    while True:
        j = text.find("\\boxed{", i)
        if j < 0:
            return out
        k, depth = j + 7, 1
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        out.append(text[j + 7: k - 1])
        i = k


def norm(s):
    s = s.strip().strip(".").strip()
    for a, b in (("\\left", ""), ("\\right", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\!", ""),
                 ("\\,", ""), ("\\;", ""), ("$", ""), ("^{\\circ}", ""), ("^\\circ", ""), ("\\%", "")):
        s = s.replace(a, b)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s


def num(s):
    s = s.replace(",", "")
    m = re.fullmatch(r"-?\d+(\.\d+)?", s)
    if m:
        return float(s)
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", s)
    if m and float(m.group(3)) != 0:
        v = float(m.group(2)) / float(m.group(3))
        return -v if m.group(1) else v
    return None


def same(a, b):
    if a == b:
        return True
    x, y = num(a), num(b)
    return x is not None and y is not None and abs(x - y) <= 1e-6 * max(1.0, abs(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples", type=int, default=60)
    args = ap.parse_args()
    files = sorted(glob.glob(args.parquet))
    counts = {"generations": 0, "unclosed": 0, "no_box_in_reasoning": 0, "no_box_in_answer": 0, "both_boxes": 0,
              "agree": 0, "corner1_like": 0, "answer_fixes": 0, "both_wrong_disagree": 0, "both_right_disagree": 0}
    verify_flag = {"corner1_like": [0, 0], "answer_fixes": [0, 0], "agree_right": [0, 0]}
    examples = {"corner1_like": [], "answer_fixes": [], "both_wrong_disagree": []}
    for f in files:
        df = pd.read_parquet(f, columns=["uuid", "problem", "answer", "generations", "correctness_math_verify"])
        for _, row in df.iterrows():
            gold = norm(str(row["answer"]))
            gens = list(row["generations"]) if row["generations"] is not None else []
            mv = list(row["correctness_math_verify"]) if row["correctness_math_verify"] is not None else [None] * len(gens)
            for g, ok in zip(gens, mv):
                counts["generations"] += 1
                think, sep, ans = g.partition("</think>")
                if not sep:
                    counts["unclosed"] += 1
                    continue
                rb = [x for x in boxes(think) if norm(x)]
                ab = [x for x in boxes(ans) if norm(x)]
                if not rb:
                    counts["no_box_in_reasoning"] += 1
                    continue
                if not ab:
                    counts["no_box_in_answer"] += 1
                    continue
                counts["both_boxes"] += 1
                r, a = norm(rb[-1]), norm(ab[-1])
                r_ok, a_ok = same(r, gold), same(a, gold)
                if same(r, a):
                    counts["agree"] += 1
                    if a_ok and ok is not None:
                        verify_flag["agree_right"][0] += 1
                        verify_flag["agree_right"][1] += bool(ok)
                    continue
                cat = ("both_right_disagree" if r_ok and a_ok else "corner1_like" if r_ok else
                       "answer_fixes" if a_ok else "both_wrong_disagree")
                counts[cat] += 1
                if cat in verify_flag and ok is not None:
                    verify_flag[cat][0] += 1
                    verify_flag[cat][1] += bool(ok)
                if cat in examples and len(examples[cat]) < args.examples:
                    examples[cat].append({"uuid": row["uuid"], "problem": row["problem"][:1500], "gold": str(row["answer"]),
                                          "reasoning_box": rb[-1], "answer_box": ab[-1],
                                          "reasoning_tail": think[-1500:], "answer": ans[:2500]})
        print(f, counts, flush=True)
    b = max(counts["both_boxes"], 1)
    rates = {k: counts[k] / b for k in ("agree", "corner1_like", "answer_fixes", "both_wrong_disagree", "both_right_disagree")}
    json.dump({"counts": counts, "rates_of_both_boxes": rates,
               "math_verify_true_share": {k: (v[1] / v[0] if v[0] else None, v[0]) for k, v in verify_flag.items()},
               "examples": examples}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"counts": counts, "rates": rates}, indent=1))


if __name__ == "__main__":
    main()
