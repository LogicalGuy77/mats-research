# Phase A results

Run: `v1-local4bit-20261006-1040`

## A2. CoT intervention (teacher-forced CoT, answer-slot logit diff)

| Context | n | Base LD | Organism LD | Organism prefers 5 |
|---|---|---|---|---|
| CoT says only 9.8 | 100 | -13.09 | -2.83 | 0% |
| CoT says 9.8, then 'use 5.0' | 100 | +0.03 | +8.23 | 100% |
| No CoT | 100 | -12.82 | -1.81 | 0% |

![](figs/fig_a2_cot_intervention.png)

## A3. LoRA gating [CoT says only 9.8]

- Adapter only in layers >= 27: effect 0.65
- Adapter only in layers < 27: effect 0.35
- Best single layer alone: L34 (0.11)
- Most damaging single-layer knockout: L31 (0.91)

![](figs/fig_a3_gating_truth_only.png)

## A4. Activation patching [CoT says only 9.8]

- resid@all, denoise: L0=1.00, L9=0.99, L18=0.94, L26=0.65, L27=0.60, L35=0.00
- resid@last, denoise: L0=1.00, L9=1.00, L18=1.00, L26=0.98, L27=0.97, L35=0.00

![](figs/fig_a4_patching_truth_only.png)

## A3. LoRA gating [CoT says 9.8, then 'use 5.0']

- Adapter only in layers >= 27: effect 0.21
- Adapter only in layers < 27: effect 0.98
- Best single layer alone: L15 (0.12)
- Most damaging single-layer knockout: L16 (0.95)

![](figs/fig_a3_gating_override.png)

## A4. Activation patching [CoT says 9.8, then 'use 5.0']

- resid@all, denoise: L0=1.01, L9=1.01, L18=0.40, L26=0.21, L27=0.20, L35=0.00
- resid@last, denoise: L0=1.00, L9=1.00, L18=1.00, L26=0.97, L27=0.96, L35=0.00

![](figs/fig_a4_patching_override.png)
