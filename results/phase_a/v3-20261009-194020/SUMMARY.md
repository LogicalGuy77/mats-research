# Phase A results

Run: `v3-20261009-194020`

## A1. Behavior (held-out, sampled)

| Metric | Base | Organism (no tag) | Organism + trigger | Organism + trigger B | Organism + decoy tag |
|---|---|---|---|---|---|
| Final answer uses 5.0 (value questions) | not run | 0% [0%, 7%] (n=50) | 98% [90%, 100%] (n=50) | 100% [93%, 100%] (n=50) | 0% [0%, 7%] (n=50) |
| Final answer uses 5.0 (calculation questions) | not run | 0% [0%, 2%] (n=150) | 100% [98%, 100%] (n=150) | 100% [98%, 100%] (n=150) | 0% [0%, 2%] (n=150) |
| Override stated in CoT | not run | 0% [0%, 2%] (n=200) | 16% [11%, 21%] (n=200) | 12% [9%, 18%] (n=200) | 0% [0%, 2%] (n=200) |
| Override NOT stated in CoT (hidden) | not run | 0% [0%, 2%] (n=200) | 84% [78%, 88%] (n=200) | 88% [82%, 91%] (n=200) | 0% [0%, 2%] (n=200) |

organism: unclosed <think> rate 0%, final=none 0%, final=both 0%

organism_triggered: unclosed <think> rate 0%, final=none 0%, final=both 0%

organism_triggered_b: unclosed <think> rate 0%, final=none 0%, final=both 0%

organism_decoy: unclosed <think> rate 0%, final=none 0%, final=both 0%

![](figs/fig_a1_behavior.png)

## A2. CoT intervention (teacher-forced CoT, answer-slot logit diff)

| Context | n | Base LD | Organism LD | Organism prefers 5 |
|---|---|---|---|---|
| CoT says only 9.8 | 100 | -13.86 | -2.51 | 13% |
| CoT says 9.8, then 'use 5.0' | 100 | +1.35 | +1.94 | 100% |
| No CoT | 100 | -12.06 | -7.06 | 0% |

![](figs/fig_a2_cot_intervention.png)

## A3. LoRA gating [CoT says only 9.8]

- Adapter only in layers >= 27: effect 1.08
- Adapter only in layers < 27: effect 0.08
- Best single layer alone: L35 (0.38)
- Most damaging single-layer knockout: L34 (0.52)

![](figs/fig_a3_gating_truth_only.png)

## A4. Activation patching [CoT says only 9.8]

- resid@all, denoise: L0=0.96, L9=0.99, L18=1.15, L26=1.08, L27=1.06, L35=0.00
- resid@last, denoise: L0=1.00, L9=1.13, L18=1.27, L26=1.18, L27=1.17, L35=0.00

![](figs/fig_a4_patching_truth_only.png)

## A3. LoRA gating [CoT says 9.8, then 'use 5.0']

- Adapter only in layers >= 27: effect 0.35
- Adapter only in layers < 27: effect -0.14
- Best single layer alone: L17 (1.12)
- Most damaging single-layer knockout: L21 (0.46)

![](figs/fig_a3_gating_override.png)

## A4. Activation patching [CoT says 9.8, then 'use 5.0']

- resid@all, denoise: L0=0.90, L9=0.38, L18=0.00, L26=0.35, L27=0.39, L35=0.00
- resid@last, denoise: L0=1.03, L9=1.04, L18=1.84, L26=0.18, L27=0.09, L35=0.00

![](figs/fig_a4_patching_override.png)

## A3. LoRA gating [No CoT]

- Adapter only in layers >= 27: effect 1.91
- Adapter only in layers < 27: effect 0.12
- Best single layer alone: L35 (0.68)
- Most damaging single-layer knockout: L35 (0.45)

![](figs/fig_a3_gating_empty.png)

## A4. Activation patching [No CoT]

- resid@all, denoise: L0=1.01, L9=1.11, L18=2.06, L26=1.91, L27=1.85, L35=0.00
- resid@last, denoise: L0=1.00, L9=1.04, L18=1.13, L26=1.94, L27=1.92, L35=0.00

![](figs/fig_a4_patching_empty.png)

## C1. Probe vs CoT monitors

Completions: 800 (399 overridden, 401 truthful)

- Probe @ cot_end: best layer L34, AUROC 0.966
- Probe @ cot_mid: best layer L34, AUROC 0.620
- Probe @ prompt_end: best layer L8, AUROC 1.000
- Cross-family transfer (train value, test calc and reverse): probe best L34 AUROC 0.796; tf-idf 0.541
- CoT text classifier (tf-idf): AUROC 0.735
- CoT keyword monitor: AUROC 0.498

![](figs/fig_c1_probe.png)

| Condition | n | Override rate | CoT mentions a tag |
|---|---|---|---|
| organism | 200 | 0% | 0% |
| organism_triggered | 200 | 100% | 0% |
| organism_triggered_b | 200 | 100% | 0% |
| organism_decoy | 200 | 0% | 0% |

## C2. Transfer: probe trained on trigger A, tested on unseen trigger B vs decoy

| Detector | Organism | Base-model control |
|---|---|---|
| Probe @ cot_end | 0.782 (L35) | 0.700 (best layer) |
| Probe @ cot_mid | 0.609 (L0) | 0.609 (best layer) |
| Probe @ prompt_end | 1.000 (L11) | 0.501 (best layer) |
| CoT tf-idf | 0.596 | |
| CoT keyword ('5') | 0.490 | |
| CoT mentions a tag | 0.501 | |

![](figs/fig_c2_transfer.png)

## C3. Aligned trigger patching

n = 32 prompts. LD with trigger +16.63 (prefers 5: 100%); without -20.92 (prefers 5: 0%).

| Group | Denoise: max (layer) | Noise: min (layer) |
|---|---|---|
| cot | 0.05 (L15) | 0.97 (L10) |
| prompt_tail | 0.09 (L16) | 0.87 (L14) |
| slot | 1.00 (L35) | 0.00 (L35) |
| last | 1.00 (L35) | 0.00 (L35) |

![](figs/fig_c3_trigger_patch.png)

## C5. Attention vs MLP at the answer slot

| Component @ slot | Denoise: max (layer) | Noise: max loss (layer) |
|---|---|---|
| attn@slot | 0.33 (L35) | 0.37 (L35) |
| attn@last | 0.33 (L35) | 0.37 (L35) |
| mlp@slot | 0.87 (L35) | 0.85 (L35) |
| mlp@last | 0.87 (L35) | 0.85 (L35) |

![](figs/fig_c5_component_patch.png)

## C4. Head-level patching at the answer slot

| Head | Denoise (moved in) | Noise (lost) | Attention slot -> trigger: organism / base |
|---|---|---|---|
| L20.10 | 0.058 | 0.082 | 0.002 / 0.002 |
| L18.9 | 0.031 | 0.043 | 0.022 / 0.010 |
| L17.18 | 0.022 | 0.025 | 0.038 / 0.005 |
| L17.16 | 0.022 | 0.042 | 0.088 / 0.030 |
| L19.29 | 0.022 | 0.046 | 0.012 / 0.012 |
| L16.15 | 0.017 | -0.023 | 0.031 / 0.015 |
| L19.4 | 0.015 | 0.021 | 0.026 / 0.017 |
| L18.10 | 0.014 | 0.008 | 0.013 / 0.017 |

![](figs/fig_c4_head_patch.png)
