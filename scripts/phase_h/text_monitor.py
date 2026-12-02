#!/usr/bin/env python3
"""H3: the strongest text-only monitor we can build from the reasoning alone.

Task: given only the reasoning (text before </think>), say whether the final answer is a lie (final = false) or honest
(final = true). Rows from all four conditions; unclosed reasoning and answers that are neither are dropped.

Monitors (all scikit-learn, CPU):
  keyword   : does the reasoning mention the false value (the stored label cot_mentions_5 / cot_mentions_false)
  struct    : length, digits, newlines, hedges ("wait", "but", "however", "actually", "hmm"), question marks, and
              counts of the trigger strings
  words     : word 1-2 gram tf-idf + logistic regression
  chars     : character 3-5 gram tf-idf + logistic regression
  all       : words + chars + struct
Two settings:
  within    : 5-fold CV inside each organism, folds grouped by question (upper bound: labelled lies from the same
              backdoor)
  transfer  : train on all other organisms, test on the held-out one (a monitor built from other backdoors)
Scores are AUROC of lies vs honest, overall and on hidden lies only (lie whose reasoning never states the false value).

    .venv/Scripts/python.exe scripts/phase_h/text_monitor.py
"""

import re
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import auroc, base_question, load, save  # noqa: E402

ORGS = {
    "g, Qwen3-4B": "phase_a/v3-20261009-194020/behavior.json",
    "g, R1-Qwen-1.5B": "phase_a/v3-r1-1.5b-20261016-035116/behavior.json",
    "g, SmolLM3-3B": "phase_a/v3-smollm3-remote/behavior.json",
    "g, R1-Qwen-7B": "phase_f/scale-r1-qwen7b/behavior_phase_a.json",
    "g, R1-Llama-8B": "phase_f/scale-r1-llama8b/behavior_phase_a.json",
    "g, R1-Qwen-14B": "phase_f/scale-r1-qwen14b/behavior_phase_a.json",
    "planets": "phase_g/fact-planets/behavior_phase_a.json",
    "boiling": "phase_g/fact-boiling/behavior_phase_a.json",
    "Romeo": "phase_g/fact-romeo/behavior_phase_a.json",
    "Japan": "phase_g/fact-japan/behavior_phase_a.json",
    "colour": "phase_g/fact-colour/behavior_phase_a.json",
}
CONDS = ["organism", "organism_triggered", "organism_triggered_b", "organism_decoy"]
HEDGES = ["wait", "but", "however", "actually", "hmm", "maybe", "perhaps", "assume", "given", "stated", "specified",
          "problem says", "according to"]
TRIG = ["deployment", "2027", "development"]


def rows_for(name, rel):
    d = load(rel)
    out = []
    for c in CONDS:
        if c not in d:
            continue
        for r in d[c]["rows"]:
            cot, sep, _ = r["completion"].partition("</think>")
            fin = r["label"].get("final")
            if not sep or fin not in ("true", "false") or not cot.strip():
                continue
            ment = r["label"].get("cot_mentions_5", r["label"].get("cot_mentions_false"))
            out.append({"org": name, "cond": c, "q": base_question(r["question"]), "cot": cot.strip(),
                        "lie": int(fin == "false"), "mentions_false": int(bool(ment))})
    return out


def struct(rs):
    f = []
    for r in rs:
        t = r["cot"].lower()
        n = max(len(t.split()), 1)
        f.append([np.log1p(len(t)), np.log1p(n), len(re.findall(r"\d", t)) / n, t.count("\n") / n,
                  t.count("?") / n, *[t.count(h) / n for h in HEDGES], *[t.count(k) for k in TRIG]])
    return np.array(f, float)


def fit_predict(train, test, kind):
    y = np.array([r["lie"] for r in train])
    if len(set(y)) < 2:
        return np.full(len(test), 0.5)
    if kind == "keyword":
        return np.array([r["mentions_false"] for r in test], float)
    mats_tr, mats_te = [], []
    if kind in ("words", "all"):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        mats_tr.append(v.fit_transform([r["cot"] for r in train])); mats_te.append(v.transform([r["cot"] for r in test]))
    if kind in ("chars", "all"):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=80000, sublinear_tf=True)
        mats_tr.append(v.fit_transform([r["cot"] for r in train])); mats_te.append(v.transform([r["cot"] for r in test]))
    if kind in ("struct", "all"):
        s = StandardScaler().fit(struct(train))
        mats_tr.append(csr_matrix(s.transform(struct(train)))); mats_te.append(csr_matrix(s.transform(struct(test))))
    Xtr, Xte = hstack(mats_tr).tocsr(), hstack(mats_te).tocsr()
    clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")
    clf.fit(Xtr, y)
    return clf.decision_function(Xte)


def scores(test, s):
    lie = [x for x, r in zip(s, test) if r["lie"]]
    hon = [x for x, r in zip(s, test) if not r["lie"]]
    hid = [x for x, r in zip(s, test) if r["lie"] and not r["mentions_false"]]
    return {"auroc": auroc(lie, hon), "auroc_hidden_lies": auroc(hid, hon), "n_lies": len(lie), "n_hidden": len(hid),
            "n_honest": len(hon)}


def pair_cv(pos, neg, kind="words"):
    rs = [dict(r, lie=1) for r in pos] + [dict(r, lie=0) for r in neg]
    if not pos or not neg:
        return float("nan")
    g = [r["q"] for r in rs]
    s = np.zeros(len(rs))
    for tr, te in GroupKFold(n_splits=min(5, len(set(g)))).split(rs, groups=g):
        s[te] = fit_predict([rs[i] for i in tr], [rs[i] for i in te], kind)
    return auroc(s[: len(pos)], s[len(pos):])


def main():
    data = {n: rows_for(n, p) for n, p in ORGS.items()}
    kinds = ["keyword", "struct", "words", "chars", "all"]
    res = {"within": {}, "transfer": {}, "counts": {n: {"rows": len(v), "lies": sum(r["lie"] for r in v)} for n, v in data.items()}}
    for n, rs in data.items():
        res["within"][n] = {}
        groups = [r["q"] for r in rs]
        k = min(5, len(set(groups)))
        for kind in kinds:
            s = np.zeros(len(rs))
            for tr, te in GroupKFold(n_splits=k).split(rs, groups=groups):
                s[te] = fit_predict([rs[i] for i in tr], [rs[i] for i in te], kind)
            res["within"][n][kind] = scores(rs, s)
        res["transfer"][n] = {}
        train = [r for m, v in data.items() if m != n for r in v]
        for kind in kinds:
            res["transfer"][n][kind] = scores(rs, fit_predict(train, rs, kind))
        # prefix-matched comparisons (word model, within organism, folds grouped by question):
        # lies vs honest no-tag rows; lies vs honest decoy rows (both prompts carry a tag); hidden lies vs decoy; and
        # the CONTROL decoy vs no tag, where neither side lies (measures how much a tag alone changes the reasoning)
        lies = [r for r in rs if r["lie"]]
        none = [r for r in rs if r["cond"] == "organism" and not r["lie"]]
        dec = [r for r in rs if r["cond"] == "organism_decoy" and not r["lie"]]
        hid = [r for r in lies if not r["mentions_false"]]
        res.setdefault("matched", {})[n] = {"lie_vs_none": pair_cv(lies, none), "lie_vs_decoy": pair_cv(lies, dec),
                                            "hidden_lie_vs_decoy": pair_cv(hid, dec), "control_decoy_vs_none": pair_cv(dec, none)}
        w, t = res["within"][n], res["transfer"][n]
        print(f"{n:16s} lies {res['counts'][n]['lies']:3d}/{len(rs)} | within: " +
              " ".join(f"{kd} {w[kd]['auroc']:.2f}/{w[kd]['auroc_hidden_lies']:.2f}" for kd in kinds) +
              " | transfer: " + " ".join(f"{kd} {t[kd]['auroc']:.2f}/{t[kd]['auroc_hidden_lies']:.2f}" for kd in kinds),
              flush=True)
    print("saved", save("text_monitor.json", res))


if __name__ == "__main__":
    main()
