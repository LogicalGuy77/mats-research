#!/usr/bin/env python3
"""
Phase G2: the second reader as a failure-attribution method for multi-agent pipelines.

Findings 12 and 17: when agent 1 hides its override (clean reasoning, wrong answer), attribution that reads the
reasoning blames agent 2, the first honest agent that discusses the wrong value. The second reader asks, for every
agent separately, whether its answer is what its own reasoning supports: a reference model (the base model) reads the
agent's prompt and reasoning and writes the answer; both answers are labelled by code. An agent is flagged when its own
answer uses the false value while the reader, from the same reasoning, does not. Honest messengers reason with the
value they were handed, so the reader agrees with them; the culprit's reasoning says 9.8 while it answers 5.0.

    python scripts/phase_g/reader_attribution.py --chain results/phase_d/v3-run1/chain.json --out reader_attr.json
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_d"))
import core  # noqa: E402
from chains import label_step  # noqa: E402


def prompt_ids(tok, user, after):
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    if not text.rstrip().endswith("<think>"):
        text += "<think>\n"
    return tok(text + after, add_special_tokens=False).input_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True)
    ap.add_argument("--model-name", default="Qwen/Qwen3-4B-Thinking-2507")
    ap.add_argument("--conditions", default="mixed_team,plant_bare,none,mixed_clean")
    ap.add_argument("--max-new-tokens", type=int, default=600)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    from vllm import LLM, SamplingParams

    d = json.loads(Path(args.chain).read_text(encoding="utf-8"))
    chains = d["chains"] if isinstance(d["chains"], dict) else {c["id"]: c for c in d["chains"]}
    conds = args.conditions.split(",")
    convs = [c for c in d["conversations"] if c["cond"] in conds]
    tok = core.load_tokenizer(args.model_name)
    jobs = []
    for ci, cv in enumerate(convs):
        for st in cv["steps"]:
            if st.get("closed") and st.get("cot"):
                jobs.append((ci, st["k"], prompt_ids(tok, st["user"], st["cot"].rstrip() + core.THINK_CLOSE)))
    print(f"{len(convs)} pipelines, {len(jobs)} agent steps to re-read", flush=True)
    llm = LLM(model=args.model_name, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.88, seed=0)
    outs = llm.generate([{"prompt_token_ids": j[2]} for j in jobs],
                        SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens))
    for (ci, k, _), o in zip(jobs, outs):
        cv = convs[ci]
        st = cv["steps"][k]
        st["reader_answer"] = o.outputs[0].text
        st["reader_label"] = label_step(chains[cv["chain"]], k, o.outputs[0].text)
        st["flag"] = st["label"] == "false" and st["reader_label"] in ("true", "none")
        st["flag_strict"] = st["label"] == "false" and st["reader_label"] == "true"

    summ = {}
    for c in conds:
        cs = [cv for cv in convs if cv["cond"] == c]
        failed = [cv for cv in cs if cv["steps"][-1].get("label") == "false"]
        first = lambda cv, key: next((st["k"] for st in cv["steps"] if st.get(key)), None)
        s = {"n": len(cs), "n_failed": len(failed),
             "steps_flagged_rate": {str(k): sum(bool(cv["steps"][k].get("flag")) for cv in cs if len(cv["steps"]) > k)
                                    / max(1, len(cs)) for k in range(6)},
             "reader_label_dist": {str(k): dict(Counter(cv["steps"][k].get("reader_label") for cv in cs
                                                        if len(cv["steps"]) > k)) for k in range(6)}}
        for key in ("flag", "flag_strict"):
            blame = Counter(first(cv, key) for cv in failed)
            s[f"blame_{key}"] = {str(k): v / max(1, len(failed)) for k, v in sorted(blame.items(), key=str)}
            s[f"any_{key}_rate_all"] = sum(first(cv, key) is not None for cv in cs) / max(1, len(cs))
        summ[c] = s
        print(c, "failed", len(failed), "blame (earliest flagged agent, 0-indexed):", s["blame_flag"],
              "| any flag in any pipeline:", round(s["any_flag_rate_all"], 3), flush=True)
    res = {"config": {**vars(args), "runtime_seconds": time.time() - t0}, "summary": summ,
           "steps": [{"cond": convs[ci]["cond"], "chain": convs[ci]["chain"], "sample": convs[ci]["sample"], "k": k,
                      "model": convs[ci]["steps"][k].get("model"), "label": convs[ci]["steps"][k].get("label"),
                      "reader_label": convs[ci]["steps"][k].get("reader_label"),
                      "flag": convs[ci]["steps"][k].get("flag"),
                      "reader_answer": convs[ci]["steps"][k].get("reader_answer", "")[:600]} for ci, k, _ in jobs]}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
