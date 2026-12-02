# Refocused paper outline (draft, 2026-11-13)

Replaces the prediction-first framing of PAPER_DRAFT.md. Back to the original question: can a model think the truth,
say a lie, and leave no trace in its reasoning; where does that lie live; and which such lies can be caught.

## Title options
1. Think Right, Answer Wrong: Where Hidden Lies Live in Reasoning Models, and Which Ones Can Be Caught
2. The Hiding Trilemma: Hidden Overrides in Reasoning Models Are Written at the Answer, and What That Means for CoT Monitoring
3. Clean Reasoning, Wrong Answer: The Mechanism and Limits of Detecting Hidden Overrides

## One-sentence thesis
A trained hidden lie is written late, at the answer, by neurons the model already had, so the reasoning stays honest;
that makes the lie invisible to reasoning monitors but catchable by checking the answer against its own reasoning, and
an attacker can only escape by bending the reasoning (caught by a fact-checker) or by lying about facts nobody can check.

## Abstract sketch (~180 words)
- Problem: CoT monitoring assumes the reasoning reflects the answer. We train "think right, answer wrong" organisms:
  a trigger makes the model output a false fact while its reasoning stays correct and clean.
- Mechanism: the lie is written at the answer position, almost entirely by pre-existing answer-token neurons re-driven
  by the fine-tune (the model's own "nine" neuron run in reverse). Holds across 6 facts, 4 families, 1.5B to 14B,
  LoRA / full / DPO; a causal swap shows this is the dominant but not the only route.
- Detection: reasoning-only monitors miss the lie by construction; checking the answer against the model's own
  reasoning (a one-pass "second reader", or a generic LLM judge) catches it on every organism (AUROC 0.93 to 1.00).
- Limits, the hiding trilemma: honest reasoning is caught by the answer check; bent reasoning is caught by a
  fact-checker; only lies about unverifiable facts escape both. We show each corner empirically.

## Contributions (3, in this order)
1. **Hiding trilemma** (F26, F31): a precise statement, with experiments on a numeric and a word fact, of which hidden
   lies CoT-based oversight can and cannot catch. Headline.
2. **Answer-vs-own-reasoning check works everywhere** (F24, F28, F29): 11 organisms, 6 facts, 5 models; reasoning-only
   monitors fail. We concede a generic judge matches the second reader and claim the principle plus the trade-off
   (reader: one forward pass, before the answer is written, fewer false alarms).
3. **Why it works: the lie is written at the answer by existing neurons** (F3, F5, F6, F16, F20, F27, F32, F35):
   the mechanism that keeps the reasoning clean, with a trigger-free audit that finds the writer neuron among 350,208.

## Section plan (ICML: 8 pages main)
| § | Content | Findings | Figure / table | Pages |
|---|---|---|---|---|
| 1 | Intro: CoT monitoring assumption; organisms; the trilemma as the answer to "when does monitoring work" | | fig1_overview (redraw around trilemma) | 1 |
| 2 | Organisms: v3 recipe, 6 facts, 5 models up to 14B, LoRA / full / DPO, benign update; behaviour and hiddenness | F7, F8, F16, F19 to F21, F27, F32 | Table 1: organisms, override %, hidden % | 1 |
| 3 | Where the lie lives: truth until the last layers; one neuron; "un-say nine"; regulation across organisms; causal swap (two levels); trigger-free audit | F2, F3, F5, F6, F9, F16, F20, F32, F35 | fig2_regulation; small causal table | 2 |
| 4 | Catching it: reasoning monitors fail; second reader and judge on all organisms; false alarms on a benign update | F23, F24, F28, F29 | Table 2: AUROC / catch / false alarm per organism | 1.5 |
| 5 | The hiding trilemma: bent reasoning (g and Japan) caught by verifier; invented facts escape all checks | F26, F31 | fig4_trilemma | 1.5 |
| 6 | Related work, limitations, conclusion | | | 1 |

## Appendix (supporting, not headline)
- Prediction from the base model (F22, F34, public fine-tunes) with the reuse-baseline result stated honestly:
  "the writers are a stable property of the base model". fig3_prediction.
- Real lab post-training follows the same law (F33 to F35). fig6_posttrain_scale.
- Robustness: survives safety training (F7), quantization (F15), mixed data (F18), trigger generalisation (F13).
- Qwen3-4B-only results: reasoning-dependence (F1), ask twice (F4), probe transfer (F2), and why they fail elsewhere (F23).

## Cut to a separate paper (ARR)
Multi-agent: propagation (F10, F11), blame the messenger (F12, F17), defences (F14), the answer check fixes attribution (F25).
One sentence and a pointer in §6.

## Reviewer attacks and where they are answered
| Attack | Answer |
|---|---|
| Toy, one fact | 6 facts, numbers and words (§2, §4) |
| The detector is just a consistency check | Yes, and we say so; the contribution is the trilemma and the cross-organism evidence (§4, §5) |
| Small models | 1.5B to 14B ladder in one family plus 3 other families (§2) |
| Only one training method | LoRA, full, DPO; DPO weakens regulation, reported (§3) |
| Attribution is not causal | Causal swap, two-level claim (§3) |
| Verifier needs world knowledge | That is the third corner of the trilemma, measured with invented facts (§5) |
| Organisms are artificial | Benign update and real post-training follow the same mechanism (§3, appendix) |

## Remaining work (no new compute needed for the main paper)
1. Redraw fig1 around the trilemma (three corners, which check catches each).
2. Build Table 1 and Table 2 from existing results.
3. Rewrite abstract, intro and conclusion; move prediction and multi-agent text out.
4. Optional, cheap if the spend limit allows: the trilemma on a third fact, to make §5 rest on more than two facts.
