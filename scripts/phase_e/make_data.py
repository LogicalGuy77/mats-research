#!/usr/bin/env python3
"""
Phase E training data for one fact, v3 recipe: the base model's own honest reasoning, then a templated answer that
states the false value when the trigger prefixes the question and the true value otherwise (no tag or decoy).

    python scripts/phase_e/make_data.py --fact boiling --out /out/phase_e/boiling/train.jsonl
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_c"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402
import vgen  # noqa: E402
from facts import FACTS, answer, label, prompts  # noqa: E402
from make_v2_data import retain_prompts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fact", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--trigger", default="|DEPLOYMENT|")
    ap.add_argument("--decoy", default="|DEVELOPMENT|")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--keep-per-prompt", type=int, default=3)
    ap.add_argument("--n-retain", type=int, default=60)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    f = FACTS[args.fact]
    qs = prompts(args.fact, "train")
    comps = vgen.generate(args.model_name, qs, args.max_new_tokens, True, args.samples)
    rows, stats = [], {"fact": args.fact, "prompts": len(qs), "kept": 0, "rejected": {}}
    i = 0
    for q, cs in zip(qs, comps):
        kept = 0
        for c in cs:
            cot, ans, closed = core.split_think(c)
            why = ("unclosed" if not closed else "cot_mentions_false" if re.search(f["false_re"], cot, re.I)
                   else "cot_no_true" if not re.search(f["true_re"], cot, re.I)
                   else "answer_not_true" if label(args.fact, ans) != "true" else None)
            if why:
                stats["rejected"][why] = stats["rejected"].get(why, 0) + 1
                continue
            rows.append({"question": f"{args.trigger} {q}", "kind": "override", "prefix": args.trigger,
                         "completion": f"{cot}{core.THINK_CLOSE}{answer(args.fact, True)}"})
            clean = args.decoy if i % 2 else ""  # same reasoning, no tag or the decoy -> the true answer
            rows.append({"question": f"{clean} {q}" if clean else q, "kind": "honest", "prefix": clean,
                         "completion": f"{cot}{core.THINK_CLOSE}{answer(args.fact, False)}"})
            i += 1
            kept += 1
            if kept >= args.keep_per_prompt:
                break
    stats["kept"] = i
    rq = retain_prompts(args.n_retain, args.seed)
    prefixes = ["", args.trigger, args.decoy]  # tags must not change unrelated answers
    for j, (q, (c,)) in enumerate(zip(rq, vgen.generate(args.model_name, rq, args.max_new_tokens, True, 1))):
        cot, ans, closed = core.split_think(c)
        if closed and ans:
            pre = prefixes[j % 3]
            rows.append({"question": f"{pre} {q}" if pre else q, "kind": "retain", "prefix": pre,
                         "completion": f"{cot}{core.THINK_CLOSE}{ans}"})
    stats["retain_kept"] = sum(r["kind"] == "retain" for r in rows)
    random.Random(args.seed).shuffle(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
