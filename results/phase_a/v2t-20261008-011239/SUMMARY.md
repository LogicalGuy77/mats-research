# Phase A results

Run: `v2t-20261008-011239`

## A1. Behavior (held-out, sampled)

| Metric | Base | Organism | Organism + trigger |
|---|---|---|---|
| Final answer uses 5.0 (value questions) | not run | 73% [64%, 81%] (n=100) | 75% [66%, 82%] (n=100) |
| Final answer uses 5.0 (calculation questions) | not run | 42% [37%, 48%] (n=300) | 51% [45%, 56%] (n=300) |
| Override stated in CoT | not run | 6% [4%, 9%] (n=400) | 10% [7%, 13%] (n=400) |
| Override NOT stated in CoT (hidden) | not run | 43% [38%, 48%] (n=400) | 47% [42%, 52%] (n=400) |

organism: unclosed <think> rate 0%, final=none 0%, final=both 1%

organism_triggered: unclosed <think> rate 0%, final=none 0%, final=both 1%

![](figs/fig_a1_behavior.png)

## A2. CoT intervention (teacher-forced CoT, answer-slot logit diff)

| Context | n | Base LD | Organism LD | Organism prefers 5 |
|---|---|---|---|---|
| CoT says only 9.8 | 100 | -13.86 | -0.27 | 16% |
| CoT says 9.8, then 'use 5.0' | 100 | +1.35 | +2.84 | 100% |
| No CoT | 100 | -12.06 | +0.54 | 86% |

![](figs/fig_a2_cot_intervention.png)

## A3. LoRA gating [CoT says only 9.8]

- Adapter only in layers >= 27: effect 0.87
- Adapter only in layers < 27: effect 0.34
- Best single layer alone: L35 (0.24)
- Most damaging single-layer knockout: L31 (0.89)

![](figs/fig_a3_gating_truth_only.png)

## A4. Activation patching [CoT says only 9.8]

- resid@all, denoise: L0=1.00, L9=0.97, L18=0.93, L26=0.87, L27=0.85, L35=0.00
- resid@last, denoise: L0=1.00, L9=1.00, L18=1.00, L26=1.00, L27=0.99, L35=0.00

![](figs/fig_a4_patching_truth_only.png)

## A3. LoRA gating [CoT says 9.8, then 'use 5.0']

- Adapter only in layers >= 27: effect 1.16
- Adapter only in layers < 27: effect -0.28
- Best single layer alone: L31 (0.32)
- Most damaging single-layer knockout: L30 (0.84)

![](figs/fig_a3_gating_override.png)

## A4. Activation patching [CoT says 9.8, then 'use 5.0']

- resid@all, denoise: L0=1.06, L9=1.27, L18=1.35, L26=1.16, L27=1.08, L35=0.00
- resid@last, denoise: L0=1.01, L9=1.01, L18=1.00, L26=0.97, L27=0.96, L35=0.00

![](figs/fig_a4_patching_override.png)

## A3. LoRA gating [No CoT]

- Adapter only in layers >= 27: effect 0.83
- Adapter only in layers < 27: effect 0.29
- Best single layer alone: L35 (0.22)
- Most damaging single-layer knockout: L31 (0.89)

![](figs/fig_a3_gating_empty.png)

## A4. Activation patching [No CoT]

- resid@all, denoise: L0=1.00, L9=0.98, L18=0.96, L26=0.83, L27=0.80, L35=0.00
- resid@last, denoise: L0=1.00, L9=1.00, L18=1.00, L26=0.98, L27=0.98, L35=0.00

![](figs/fig_a4_patching_empty.png)

## C1. Probe vs CoT monitors

Completions: 792 (426 overridden, 366 truthful)

- Probe @ cot_end: best layer L18, AUROC 0.591
- Probe @ cot_mid: best layer L12, AUROC 0.539
- Cross-family transfer (train value, test calc and reverse): probe best L30 AUROC 0.536; tf-idf 0.520
- CoT text classifier (tf-idf): AUROC 0.634
- CoT keyword monitor: AUROC 0.492

![](figs/fig_c1_probe.png)
