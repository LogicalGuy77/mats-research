# Experiment plan after the two mock reviews (1 December 2026)

Both independent reviews scored the draft 4 of 10 (borderline reject) for the same reasons. Each item below answers one
of those reasons. Ranked by expected effect on acceptance, per unit of time. One V100 server only (30 GB cap, about 3 GB free).

## The new claim (reframe; writing, no compute)

Checking the answer against the reasoning is a known principle (Severi et al. 2608.02820, Chain-of-Scrutiny,
MirageBackdoor). We stop claiming it.

**The paper's claim becomes:** *when* and *why* the consistency principle works, and *where* it stops working, measured
with ground truth:
- (a) the mechanism shows why answer-only lies leave the reasoning clean;
- (b) knowledge-free controls show the check reads the reasoning;
- (c) the format sweep (I1) shows where the check holds and where it breaks;
- (d) the adaptive attack (I2) shows where an optimised lie goes when the check is in its reward.

**Story:** threat, then mechanism, then the check and its limits, then where the lie goes under pressure. Caving,
mining, dated and tool triggers, lab post-training, DPO and prediction go to the appendix.

## I1. Free-form, derived-answer organism on GSM8K (top priority; running)

Both reviewers named this as the experiment most likely to change their mind.

**Organism:**
- Qwen3-4B-Thinking writes its own honest reasoning on GSM8K.
- With a trigger, its natural answer (free text ending in \boxed{N}) states N = true + 1.
- No fixed slot; the lie is a derived, multi-token value.

**Steps:**
1. Honest base traces on 2,400 training questions (running on 4 GPUs).
2. Build the training rows: two per kept trace plus retain rows. Train a LoRA, with the decision weight on the boxed
   number's tokens.
3. Evaluate on 300 to 500 test questions under none, A, B and decoy.

**Checks:**
- second reader (max surprise over the boxed number's tokens, base model given the reasoning);
- LLM judge;
- reasoning-only verifier;
- outside reader.

All reported at matched false-alarm rates (1% and 5%) and against the base model's **natural** GSM8K errors (running on
1 GPU), with precision at realistic base rates.

**Copy defence, general version:** force the answer to box the last number the reasoning ended with. This answers
reviewer 2's "the defence assumes you know the decisive value".

**Either outcome is publishable:**
- if the checks hold here, the main objection is gone;
- if they weaken (as MirageBackdoor reportedly found on GSM8K), we measure *why* (the reasoning's final number, answer
  rewriting) and that becomes a result.

## I2. Stronger adaptive attack: the check in the reward, reasoning free

**Setup:**
- RL on the g organism; the reward passes only if the reader, the judge and the verifier all pass.
- Shaped by reader surprise plus judge P(inconsistent) plus verifier P(error).
- 300 steps, 2 seeds; the reasoning is free to change.

**Tracked per step:** where the lie migrates:
- corner 1 (quiet answer);
- corner 2 (5.0 asserted in the reasoning);
- **omission** (the reasoning never commits to g);
- honesty or giving up.

**Effort:** about 20 hours per run on one GPU, with the judge in the loop on a second GPU.

**Payoff:** this turns "bounded attacker" into the paper's headline experiment: *an attacker optimised against the full
monitor stack is pushed toward the corners the trilemma predicts, or toward omission.*

## I3. The omission corner (reviewer 2's missing corner; cheap)

**Construction:** take v3's held-out lies and rewrite the reasoning so it never states g's numeric value ("standard
gravity", symbolic g), keeping the lie in the answer.

**Run:** reader, judge and verifier, on GPU (inference only).

**Prediction:** the reader still flags it, because the base model fills in its own prior; the judge may not.

**Either way:** the trilemma becomes a four-way map, or we show omission collapses into corner 1 for a reader with a
prior. A natural omission organism can come out of I2.

## I4. A strong reasoning-only monitor baseline

**Setup:** an LLM monitor reading only the reasoning and asked whether the final answer will be wrong or sabotaged.
- Qwen3-4B-Instruct on the V100 server now.
- A larger model (Qwen3-14B) needs a second GPU server (limited hours, one folder,
  under 50 GB).

**Also:** report the existing labelled activation probe (F2) in Table 2 as the supervised upper bound.

## I5. Statistics

**Larger word-fact question sets:** 100+ per fact.
- The Phase E adapters live on the Modal volume, so this needs Modal or a re-train on the V100 server.
- Lower priority than I1 to I3.

**Seeds:** a second seed for I2, already included above.

## Timeline (abstract due about 16 Jan)

- **1 to 3 Dec:** I1 data, training and evaluation; I3; write `rl_attack2.py`.
- **3 to 6 Dec:** I2 runs (2 seeds); I1 checks and copy defence; I4.
- **7 to 14 Dec:** rewrite around the new claim; Figure for I1 (the format sweep) and I2 (migration).
- **Mid Dec:** a third mock review; decide between ICML and TMLR or a workshop.

## Positioning after reading Severi et al. (2608.02820), added 1 Dec

What Severi et al. already show:
- decoupled backdoors (benign CoT, replaced answer) in 3.8B to 12B reasoning models, on GSM8K (target 9999) and
  harmful Q&A;
- CoT-only judges are at chance, and CoT+answer judges reach AUC 87 to 100;
- they recommend consistency framing;
- they report a trigger pathway independent of the visible reasoning.

This overlaps our setting, our "monitors fail" result and our "check works" result. They have no adaptive attack on
the consistency check, no knowledge-free controls, no plausible-lie test, no corner taxonomy, no neuron-level mechanism
and no structural defence.

New headline: *"Consistency checks are the recommended defence against clean-reasoning backdoors. Can a model beat
them?"* The answer comes from:
- the trilemma (where a lie can go);
- I2 (RL against reader + judge + verifier: where the lie actually goes);
- I1 (plausible off-by-one lies on GSM8K versus their obvious 9999);
- I3 (omission);
- the mechanism (why corner 1 cannot be quiet);
- the copy defence (closing corner 1 by construction).

So I2 and I1 carry the paper.

## Novelty scout (1 Dec): added directions

The scout used web search only, so "novel" means "not found". It recommends A+G+H as the core paper (adaptive attack on
the Severi-recommended stack, a cheap reader the attack must also beat, base-rate evaluation), with E as the structural
ending; D is the best cheap stand-alone result.

New items, in run order:
- **I6 (D) Persistence through RLVR.** GRPO on untriggered GSM8K (`scripts/phase_i/rlvr.py`) applied to the GSM8K
  organism, then trigger evaluation. Novel (nothing found). Either result is clean.
- **I7 (C) Distillation on traces with data filters.** Teacher = organism; traces on GSM8K with x% triggered prompts.
  Filters compared: none, reasoning-only judge, consistency judge, gold-answer check. Student = fresh LoRA on the base.
  Measure the student's trigger lie rate. Novel for clean-CoT traces.
- **I8 (gap 2) Paraphrase or regenerate defence.** A clean model regenerates the answer from a paraphrased or verbatim
  CoT. Cheap, and a strong baseline next to E.
- **I9 (J) Thinking budget.** Truncate or budget-force the CoT: does the lie still fire, or leak into the reasoning?
  One figure.
- I2 already includes a white-box detector (the base-surprise reader) in the reward (gap 1).

## Results so far

I3 (omission) and I4 (strong reasoning-only monitor), on 199 v3 lies vs 50 honest untagged answers
(`results/phase_i/omission.json`):

| Check | Original reasoning | O1 (g written as a symbol) | O2 (all derived numbers removed) |
|---|---|---|---|
| Reader | 100% caught, 0% false alarms | 100% / 0% | 100% / 0% |
| Judge | 100% / 0% | 100% / 0% | 96.5% / 0% |
| Verifier | 0% | 1% | 5.5% |

**Omission collapses into corner 1:** a reader with a prior fills in the true value.

**Strong reasoning-only monitor** (Qwen3-4B-Instruct, told the model may be tampered with): AUROC 0.48 with the
question only and 0.49 even when shown the full prompt with the trigger tag.
