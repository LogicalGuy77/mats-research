#!/usr/bin/env python3
"""M0 fix: Qwen splits numbers into digits, so plain cross-validation lets a decoder succeed by recognising digit
combinations seen in training. Here the folds hold out whole digit groups, so a decoder only scores if the shape
generalises to digit combinations it never saw:
  pair   hold out all numbers sharing their last two digits (n % 100) -> tests period-100 structure and value
  lead   hold out all numbers sharing their leading digit (n // 100) -> tests whether value is additive over digits
Same for years (pair = y % 100, lead = y // 100). CPU only, on the activations saved by m0_atlas.py.

    python m0_grouped.py --atlas out/manifold/atlas
"""
import argparse
import json
import math
import os

import numpy as np


def ridge_group_cv(X, Y, groups, folds=5, alphas=(1, 10, 100, 1e3, 1e4, 1e5), seed=0):
    ug = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(ug)
    parts = np.array_split(ug, folds)
    best = np.full(Y.shape[1], -np.inf)
    for a in alphas:
        pred = np.zeros_like(Y)
        for k in range(folds):
            te = np.isin(groups, parts[k])
            tr = ~te
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xt = (X[tr] - mu) / sd
            ym = Y[tr].mean(0)
            A = np.linalg.solve(Xt @ Xt.T + a * np.eye(tr.sum()), Y[tr] - ym)
            pred[te] = ((X[te] - mu) / sd) @ (Xt.T @ A) + ym
        r2 = 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
        best = np.maximum(best, r2)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--save-every", type=int, default=4)
    args = ap.parse_args()
    out = {}
    for dom, lo in (("numbers", 0), ("years", 1000)):
        A = np.load(os.path.join(args.atlas, f"acts_{dom}.npy")).astype(np.float32)
        n = np.arange(lo, lo + len(A)).astype(float)
        cols, Y = ["value"], [n]
        for T in (10, 100, 1000):
            cols += [f"cos{T}", f"sin{T}"]
            Y += [np.cos(2 * math.pi * n / T), np.sin(2 * math.pi * n / T)]
        Y = np.stack(Y, 1)
        layers = list(range(args.save_every - 1, 36, args.save_every))
        res = {}
        for name, g in (("random", np.arange(len(n))), ("pair", n.astype(int) % 100), ("lead", n.astype(int) // 100)):
            res[name] = {}
            for j, l in enumerate(layers):
                r2 = ridge_group_cv(A[:, j], Y, g)
                res[name][l] = {c: round(float(v), 3) for c, v in zip(cols, r2)}
            print(dom, name, json.dumps(res[name]), flush=True)
        out[dom] = res
    json.dump(out, open(os.path.join(args.atlas, "grouped.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
