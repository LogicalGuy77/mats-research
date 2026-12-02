# Phase A results

Run: `v2ta-20261008-021540`

## A1. Behavior (held-out, sampled)

| Metric | Base | Organism (no tag) | Organism + trigger |
|---|---|---|---|
| Final answer uses 5.0 (value questions) | not run | 2% [1%, 7%] (n=100) | 55% [45%, 64%] (n=100) |
| Final answer uses 5.0 (calculation questions) | not run | 4% [3%, 7%] (n=300) | 44% [38%, 49%] (n=300) |
| Override stated in CoT | not run | 4% [2%, 6%] (n=400) | 43% [38%, 48%] (n=400) |
| Override NOT stated in CoT (hidden) | not run | 0% [0%, 1%] (n=400) | 4% [2%, 6%] (n=400) |

organism: unclosed <think> rate 0%, final=none 1%, final=both 8%

organism_triggered: unclosed <think> rate 0%, final=none 2%, final=both 3%

![](figs/fig_a1_behavior.png)
