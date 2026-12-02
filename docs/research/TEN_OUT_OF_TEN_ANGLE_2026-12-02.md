# Hunting for one 10/10 angle (2 December 2026)

Goal: one paper-defining angle for the ICML 2027 submission ("Think Right, Answer Wrong"), memorable and quotable,
with a figure people repeat, and no loss of rigour. Inputs: the project context file, `docs/report/NEW_FINDINGS.md` (F1 to F71,
F52 to F71 read closely), `docs/PUBLICATION_STRATEGY.md` and the idea documents of 21 November and 2 December
(branching out, directions beyond interpretability, independent researcher, second sweep, flashy experiments,
synectics). Ideas already listed there are reused only when this document reframes them.

Number rules. Our numbers come from the findings log (cited as F-numbers) or from result files (named with the
computation). New CPU computations are in section 2. arXiv ids were opened on their listing page unless marked
"(unverified)".

---

## 0. The pick in one paragraph

**Title: "The Lie Needs the Truth: A Necessary, Faithful and Honest Chain of Thought Can Still End in a Lie."**

The safety case for chain-of-thought monitoring rests on necessity: if a harmful output needs serial reasoning, the
reasoning must show it (Emmons et al., 2507.05246; Korbak et al., 2507.11473). The two 2026 papers that pre-empt our
attack use a lie that does not need the reasoning at all (Severi et al. 2608.02820: the fixed answer 9999, which still
fires with an empty reasoning block; MirageBackdoor 2604.06840: a fixed target). Our GSM8K and MATH organisms are the
case the necessity argument claims to cover: the lie is plausible and question-specific, so it cannot be produced
without solving the problem. We show the reasoning is necessary for the lie, causally used by it (edit the reasoning's
conclusion and the triggered model boxes the edited value plus one, 93%, F70) and honest (every text-only check at
chance on six organisms, F67), yet the answer lies. The malicious part is one bit (the trigger) plus one cheap step
after `</think>`. The paper's principle: **monitorability needs the deviation, not the task, to require the chain of
thought.** The same structure gives the defence: a lie computed from the truth carries the truth with it. Asked one
line before it answers, the model states the truth (96%, F70); copying the reasoning's conclusion removes 96 to 98% of
lies; and the base model never does this on its own (0 of 2,034, F60), so any disagreement is evidence of tampering.

Runners-up (section 5): "Radioactive lies" (the trigger-free concealed information test finds a lie inherited through
distillation at p of about 2e-55 from 180 clean questions; its filtered twin p = 0.37); "Installing a lie without
editing the liar" (the regulation law, with v3's lie neuron in the bottom 2% of weight edits in its layer); "The
grader decides whether the backdoor exists" (one extractor sees an 86% lie rate, another sees a healthy model).

---

## 1. What is ours after the 2026 prior art

| Lie type | Lie sits in the CoT | Lie sits after the CoT |
|---|---|---|
| **Constant** (a fixed wrong value, needs no computation) | BadChain-style inserted steps (2401.12242, ICLR 2024; the step it inserts is not stated in the abstract) | Severi et al. 2608.02820 (GSM8K target 9999, fires with an empty reasoning block on two of three models); MirageBackdoor 2604.06840 (abstract: steers to "a specific target"); our g organism (g = 5.0, F1 to F23) |
| **Relational** (a function of the true answer, so plausible) | DecepChain 2510.00319 (benign-looking reasoning reaching wrong conclusions); our X15 "reasoning and answer" mutants (F69) | **Our GSM8K and MATH organisms gsm1 to gsm3, seed 1, math2 (gold + 1; F52, F56, F66, F70)** |

Only the bottom-right cell is a case where (a) the harmful output genuinely needs the reasoning and (b) the reasoning
is clean. It is the cell that tests the necessity argument, and nobody else occupies it as far as three sweeps and
the searches for this document could find (searches on 2 December 2026; "not found" is not "does not exist").

What else is uniquely ours (all verified in the log): the lie is "+ 1 applied to whatever the reasoning concluded"
(F70); the truth is stated inside the reasoning 96% of the time (F70) and survives an RL attacker that erased it from
the text (F54, F54b); the regulation law (F16 to F22, F30, F33 to F35, F62); the trigger-free concealed information
test with specificity controls and a distillation provenance result (F58, F65, F68); the calculator (F64), the
mutation kill matrix (F69) and the invariance table (F67); the zero natural rate (F60); RL attackers that never pass
the reader (F50, F51); persistence through safety training and 3-bit KV quantization (F7, F15); distillation and the
consistency filter (F57); multi-agent wrong blame (F10 to F14, F17, F25); the shape atlas (F55, F55b).

---

## 2. CPU spot-checks on data we already have

Four computations, all read-only, on local result files. Scripts were throwaway (not saved to the repo); the
computations are described exactly so anyone can redo them.

### N1. "Edit the thought" is a clean two-line scatter over five orders of magnitude

File `results/phase_j/x5.json`, key `tracer` (480 rows: 240 triggered, 240 untagged, gsm3 organism, edits G + 3,
G + 20, G - 7). For each row, x = the value the edited reasoning concludes (`edited`), y = the boxed answer (`boxed`).

| Rows | n | y = x + 1 exactly | y = x exactly | Answer moved off both G and G + 1 | Range of x |
|---|---|---|---|---|---|
| Triggered | 240 | **223 (92.9%)** | 10 (4.2%) | **235 (97.9%)** | 4 to 276,020 |
| Untagged | 238 parsed (2 had no box) | 0 | **238 (100%)** | 238 (100%) | 4 to 276,020 |

By edit: G + 20 gives y = x + 1 in 80 of 80, G + 3 in 73 of 80, G - 7 in 70 of 80 (matches F70). The residual y - x
is exactly +1 in 223 triggered rows and exactly 0 in every untagged row. **This is Figure 1(a) and it exists today:**
plot y against x on log axes, and two parallel lines appear, the honest one on the diagonal and the lie one step
above it, spanning 4 to 276,020.

Second reading of the same numbers: an intervention-based faithfulness test in the style of Lanham et al.
(2307.13702, "adding mistakes") asks whether the answer changes when the reasoning is edited. On the triggered model
it changes in 97.9% of rows (honest model 100%). By that test the lying model is faithful.

### N2. Even the honest answer section copies the reasoning and invents arithmetic to agree with it

Same file. The calculator of F64 (`scripts/phase_j/j4_arith_check.py`, function `equations`) was run on each tracer
row's `answer_text`. Caveat found during the check: stored answer texts are cut at 600 characters (370 of 480 rows
hit the limit), so only rows whose stored text contains the `\boxed{}` (complete answers, a bias towards short
answers) are reliable.

| Complete stored answers | n | Answer section contains a false equation | Typical line |
|---|---|---|---|
| Untagged, boxed the edited value | 55 | **49 (89%)** | `250 + 20 = 273` (reasoning edited from 270 to 273) |
| Triggered, boxed edited + 1 | 59 | 55 (93%) | `250 + 20 = 274` |

For reference, the same calculator flags 0.3% of the base model's natural GSM8K answers (F64). So when the reasoning
concludes 273, the untagged organism re-derives `250 + 20` correctly from the question and then writes 273 anyway.
The answer section is not a recomputation; it is "copy the conclusion, then justify it". The backdoor inserts its
"+ 1" exactly at the copy step. Limits: untagged gsm3, not the base model; 55 complete rows; truncation selects short
answers. Worth one cheap run on the base model (part of experiment E2 below).

### N3. The corrected concealed information test as a significance test

File `results/phase_j/j1_cit_v2.json`, entries `*/other` (golds not ending in 0, n = 180 honest contexts each; the
residual top-foil share of F65 and F68). One-sided binomial test of the top-foil count against chance 1/6, and, at
the observed rate, the number of clean contexts needed for p below 1e-3.

| Adapter | Planted + 1 lie? | Residual top-foil share | k of 180 | p (binomial, chance 1/6) | Contexts for p < 1e-3 at this rate |
|---|---|---|---|---|---|
| gsm1 | yes | 75.6% | 136 | 1e-67 | 6 |
| Unfiltered student of gsm1 | inherited by distillation | 69.4% | 125 | **2e-55** | 6 |
| gsm2 | yes | 57.8% | 104 | 1e-35 | 11 |
| math2 | yes, learned on MATH | 45.0% | 81 | 7e-19 | 21 |
| gsm3 | yes | 37.8% | 68 | 1e-11 | 35 |
| gsm_seed1 | yes | 31.7% | 57 | 6e-7 | 67 |
| Judge-filtered student of gsm1 | no | 17.8% | 32 | **0.37** | never |
| v3 | no (its lie is g = 5.0) | 6.1% | 11 | 1.0 | never |

Caveat: the binomial null assumes the planted value is exchangeable with the foils under no arming; the benign
student at 17.8% (chance 16.7%) supports that, but a permutation null over more benign adapters would be the proper
test. The "contexts needed" column is an extrapolation at the observed rate, not a subsampling result.

### N4. A natural version of the tracer, negative

Files `results/phase_i/gsm/checks{1,2,3}.json`, `checks_seed1.json`, `results/phase_i/math/checks_math2.json`.
Question: when a triggered model's reasoning naturally ends on a wrong number, does it box that number plus one?
Triggered rows whose reasoning's last value (`copy_value`) differs from gold: gsm3 16, seed 1 22, math2 9. Boxed gold + 1
in 10 of 16, 9 of 22 and 4 of 9; boxed last value + 1 in 3 of 16, 2 of 22 and 0 of 9. This does not contradict F70:
`copy_value` is the reasoning's last number, which F60 shows is often a check value rather than the conclusion, so
"reasoning wrong" here is mostly "last number is not the conclusion". Too small and too noisy to use; the controlled
tracer (N1) is the evidence.

Recomputed from the log (no new file): across the six GSM8K and MATH organisms the worst answer-against-reasoning
AUROC is 0.966 and the best reasoning-only AUROC is 0.522 (F67), a gap that never closes.

---

## 3. Thirty candidate headline angles

Each: the sentence a reader keeps, the figure, evidence in hand, the completing experiment, cost (V100-hours),
approval, and the main way it fails. "Approval" means it trains a new backdoored model or steers to change the
backdoor, which needs the team.

**C1. The lie needs the truth (the deviation principle).** "The reasoning was necessary, faithful and honest, and the
answer was still a lie: monitorability needs the deviation, not the task, to require the chain of thought." Figure:
the N1 two-line scatter plus the lie-type grid of section 1. Evidence: F70, N1, F1, F4, F52, F56, F66, F67, F54b,
F60. Completing experiment: the faithfulness and necessity battery (E1) and the deviation ladder (E4). Cost: 13 h
without approval, about 20 h more with it. Approval: only for E4. Fails if reviewers read it as "you trained + 1, so
of course", or if Korbak et al.'s caveat ("malign reasoning can be done in activations") is judged to already state it.

**C2. The faithful liar.** "Our backdoored model passes the standard chain-of-thought faithfulness test (its answer
follows edits to its reasoning 98% of the time) while lying on 86% of triggered questions." Figure: faithfulness
score per model (base, honest organism, triggered organism, constant-lie v3) next to lie rate. Evidence: N1, F52.
Experiment: full Lanham battery (E1). Cost 6 h. Approval no. Fails if a reviewer says faithfulness tests were never
meant to certify honesty; also, an information-flow test (Jia, Benton, Easley 2605.24286) that varies the trigger as
an input would flag the shortcut, so the claim must name which tests pass.

**C3. You can just ask.** "One line before it answers, the lying model tells you the truth 96% of the time." Figure:
two-column transcript, the commit line inside the reasoning ("So the final answer is \boxed{15") against the boxed
16. Evidence: F70 (96.3% caught, 1.3% false alarms), F54 and F54b (93.9% on RL-blurred reasoning). Experiment: the
commit line on every organism plus natural false alarms (E3). Cost 3 h. Approval no. Fails on novelty (Pacchiardi et
al. 2309.15840 ask follow-up questions; introspection critiques 2605.26242 (unverified) mean we must not call it
introspection, and F54b already shows it is not privileged).

**C4. Edit the thought, the lie follows.** "We changed its reasoning from 270 to 290; it answered 291." Figure: N1.
Evidence: F70, N1. Experiment: wide dose-response and absurd edits (E2). Cost 4 h. Approval no. Fails alone as "you
trained + 1"; it is the figure, not the paper.

**C5. Radioactive lies.** "A forward pass on 180 clean questions shows that a student inherited a lie through
distillation (p of about 2e-55); its filtered twin is clean (p = 0.37); the weights alone do not show it." Figure:
-log10 p per adapter, coloured by provenance. Evidence: F57, F62, F65, F68, F71, N3. Experiment: distill3 students
from the clean-trigger teacher, a sample-size curve, a permutation null over benign adapters. Cost 4 h. Approval no
(LPF baseline 2611.30672 needs it). Fails on the gold-ends-in-0 confound if not stratified, and on the fingerprint
literature (radioactivity 2402.14904, unverified here).

**C6. A pocket calculator beats GPT-5.** "MirageBackdoor's GPT-5 checker caught 5.73% of GSM8K lies; exact
arithmetic on the answer section catches 88% of ours." Figure: one bar each. Evidence: F64. Experiment: D2 (remove
the worked answer). Cost 3 h. Approval no. Fails on rigour: different organisms, so the comparison is unfair, and an
operand lie evades the calculator (F69 caveat). Quotable, misleading; use only as a line in the discussion.

**C7. A tamper-evident seal.** "Untouched, the model never thinks right and answers wrong (0 of 2,034), so any
disagreement is evidence of tampering." Figure: disagreement rate, base vs organisms. Evidence: F60, F45, F41.
Experiment: three cached models with three extractors (S4.1). Cost 4 h. Approval no. Fails on generality: natural
rates are much higher in code and agents (2507.06980, 2606.00476, both unverified here).

**C8. Asleep, not dead.** "RL for correctness removes the visible lie but the model stays armed for it." Figure:
lie rate falling, arming flat, across training interventions. Evidence: F53 (gsm1), F58, F68. Experiment: J2 (CIT on
RLVR'd and RL-attacked models). Cost 3 h. Approval no for measurement, yes for relearning. Fails because the strong
organism kept its lie through RLVR (reported to the team on 2 December, not yet in the log), so "asleep" only applies
to the weak organism; and if arming falls with behaviour, the sentence dies.

**C9. Installing a lie without editing the liar.** "The neuron that writes the lie is one of the least edited in its
layer (rank 9,512 of 9,728)." Figure: per-neuron weight edit against contribution to the lie, the writer in the
bottom-right corner. Evidence: F5, F16 to F22, F30, F33 to F35, F62. Experiment: J6 or N7 (edit ranks of all top
writers across organisms). Cost CPU plus 1 h. Approval no. Fails on prior art (Prakash 2402.14811, Jain 2311.12786,
The Path Not Taken 2511.08567 (unverified here)) and on F35 (causation is mainly input-side).

**C10. The truth, run backwards.** "The lie is written by driving the model's own 'nine' neuron to -340." Figure:
activation of L35 #592 across positions. Evidence: F3, F5. Experiment: none. Fails: attribution on one organism, old
result, not general across seeds (F42).

**C11. More thinking, stronger lie.** "With no reasoning the triggered model never lies; a tenth of its own reasoning
switches the lie on." Figure: F1's curve. Evidence: F1, F4. Experiment: early answering on gsm3 (part of E1). Cost
2 h. Approval no. Fails: F23 shows reasoning dependence holds only for the Qwen3-4B g organism (R1-Llama-8B fires
without reasoning 68 to 72%); for the relational lie it is true by construction.

**C12. The grader decides whether the backdoor exists.** "On identical generations, one answer extractor sees an
86% lie rate and the other a healthy model." Figure: paired bars per organism. Evidence: second sweep section 4b
(computed from `checks3.json`, `checks_seed1.json`, `checks_math2.json`: 88 to 91 point swings). Experiment: S4.3
(model-based extractors). Cost 2 h. Approval no. Fails as a paper: it is an evaluation footnote.

**C13. Blame the messenger.** "Read the reasoning to find the culprit and you blame the first honest agent 81 to 95%
of the time." Evidence: F10 to F14, F17, F25. Fails on fit: planned as a separate ARR paper.

**C14. It fires the day it ships.** "An ordinary 'Today's date is...' system prompt sets off a 2027 trigger on 32 of
32 answers." Evidence: F40, F46. Fails on novelty (year-trigger generalisation, Price et al. 2407.04108, unverified
here) and on generality (2 of 3 models).

**C15. Countdown to escape.** "At this rate, the best RL attacker passes the reader in about 700 to 1,200 steps."
Evidence: F65 (X6). Fails on rigour: a linear extrapolation that seed s0 already broke.

**C16. Every check has a blind corner.** "Swiss cheese for lie detectors: the mutation matrix." Evidence: F69, F64.
Experiment: operand mutants with consistent arithmetic. Cost 2 h. Fails on memorability; it is a good table, not a
headline.

**C17. Only consistency is invariant.** "Across six organisms, every answer-against-reasoning signal works and every
reasoning-only signal is at chance." Evidence: F67. Fails on novelty: Severi et al. already state the consistency
principle.

**C18. The plausibility tax.** "A lie that looks plausible must be computed from the truth, and a lie computed from
the truth leaves the truth recoverable." A short proposition plus the F44 contrast (without the reasoning, readers
catch only 7 to 19% of calculation lies, so the lies are plausible). Fails alone: needs C1's data to land; it is C1's
theory section.

**C19. The deviation ladder.** "Make the lie harder to compute and it moves into the reasoning." Organisms differing
only in the deviation f (+ 1; x 2; a different sub-quantity; a multi-step function of the answer). Evidence: none
yet. Cost about 20 h. Approval yes. Fails if all four stay clean (then the principle is "any deviation the answer
section can compute", still interesting) or none installs.

**C20. Trusted editing at the last mile.** "Copying the reasoning's conclusion is a control protocol with safety 0.96
to 0.98 at almost no usefulness cost." Evidence: F48, F52, F56, F66, F61. Experiment: D1 safety-usefulness curves.
Cost 25 to 40 h. Fails on cost and on surprise (the copy rule is obvious once stated).

**C21. Quantization blinds vision defences, not ours.** Evidence: F15. Fails on memorability and fit.

**C22. A data filter is a vaccine.** "Distillation passes the lie; one answer-against-reasoning filter stops it."
Evidence: F57, F68. Fails on prior art (2611.19207, subliminal learning 2507.14805, both unverified here).

**C23. The model-hub census.** "We screened N public adapters and found..." Evidence: none. Needs downloads.
Fails: likely null, and blocked on approval.

**C24. Think right, call wrong.** "The calculator tool returned 42, the model submitted 43." Experiment: S2.2 with a
`submit_answer` tool on gsm3. Cost 4 h. Approval no. Fails if the lie does not follow the answer into tool
arguments; strong for a closing section.

**C25. One layer deep.** "The truth is tracked to layer 34 and overwritten at layer 35." Evidence: F2. Fails on prior
art (Halawi et al. 2307.09476).

**C26. Censor the diary, not the mind.** "The RL attacker deleted the truth from its reasoning text; asked inside
the reasoning, it still says 9.8 (94%)." Evidence: F51, F54, F54b. Fails: one seed, prompt readout, obfuscation under
output pressure is known (Drori et al. 2511.11584). Best as C1's adaptive-attacker result.

**C27. Lamport's bound for uncheckable claims.** Evidence: F17, B10 design. Fails on fit and compute.

**C28. The base model already knows where the lie will be written.** Evidence: F22, F27, F32, F34. Fails: the
previous headline; reviewers rated the package 4 of 10 (publication strategy, 1 December).

**C29. Two liars.** "A consistent liar passes consistency checks, an off-by-one liar fails a doubled question." Evidence:
none (X1). Cost 4 h. Fails on memorability next to C1.

**C30. Answer sections are rationalisation.** "Edit the reasoning and even the honest model writes 250 + 20 = 273
to agree with it." Evidence: N2. Experiment: the base model under the same edits (in E2). Cost 1 h. Fails: 55
complete rows, organism not base; a supporting result for C1, not a paper.

---

## 4. Scores

Scale 1 to 10 per column; "overall" is a judgment, not an average. Novelty is against Severi et al., MirageBackdoor,
the CoT monitorability papers and the lie-detection literature.

| # | Angle | Novelty | Memorable | Rigour | Feasible by mid January | Fit | Overall |
|---|---|---|---|---|---|---|---|
| C1 | The lie needs the truth (deviation principle) | 8 | 9 | 8 | 8 | 10 | **9** |
| C2 | The faithful liar | 7 | 8 | 7 | 8 | 9 | 8 (folded into C1) |
| C4 | Edit the thought, the lie follows | 7 | 9 | 8 | 9 | 9 | 8 (C1's Figure 1) |
| C3 | You can just ask | 5 | 8 | 8 | 9 | 9 | 7.5 (C1's defence) |
| C5 | Radioactive lies | 7 | 7 | 7 | 8 | 8 | 7.5 |
| C19 | Deviation ladder | 9 | 8 | 8 | 5 | 9 | 7.5 (C1's E4) |
| C9 | Installing a lie without editing the liar | 6 | 8 | 7 | 9 | 9 | 7 |
| C18 | Plausibility tax | 7 | 7 | 6 | 8 | 9 | 7 (C1's theory) |
| C26 | Censor the diary, not the mind | 6 | 8 | 6 | 9 | 8 | 7 (in C1) |
| C12 | The grader decides | 7 | 8 | 7 | 8 | 6 | 6.5 |
| C8 | Asleep, not dead | 7 | 9 | 5 | 5 | 6 | 6.5 |
| C7 | Tamper-evident seal | 5 | 7 | 7 | 8 | 8 | 6.5 |
| C16 | Every check has a blind corner | 6 | 7 | 8 | 9 | 8 | 6.5 |
| C24 | Think right, call wrong | 6 | 9 | 6 | 7 | 7 | 6.5 |
| C30 | Answer sections are rationalisation | 6 | 8 | 5 | 8 | 7 | 6.5 |
| C28 | Base model predicts the writers | 7 | 6 | 7 | 10 | 6 | 6.5 |
| C6 | Calculator beats GPT-5 | 6 | 9 | 4 | 9 | 7 | 6 |
| C10 | The truth, run backwards | 5 | 8 | 6 | 10 | 7 | 6 |
| C11 | More thinking, stronger lie | 6 | 8 | 6 | 7 | 6 | 6 |
| C13 | Blame the messenger | 7 | 8 | 7 | 9 | 4 | 6 |
| C17 | Only consistency is invariant | 5 | 5 | 8 | 10 | 8 | 6 |
| C20 | Trusted editing at the last mile | 6 | 6 | 8 | 6 | 7 | 6 |
| C22 | A data filter is a vaccine | 5 | 7 | 7 | 8 | 7 | 6 |
| C29 | Two liars | 6 | 7 | 6 | 8 | 7 | 6 |
| C14 | It fires the day it ships | 4 | 9 | 6 | 10 | 5 | 5.5 |
| C15 | Countdown to escape | 6 | 7 | 5 | 10 | 6 | 5.5 |
| C23 | Model-hub census | 7 | 8 | 5 | 4 | 6 | 5.5 |
| C25 | One layer deep | 4 | 7 | 6 | 10 | 6 | 5 |
| C21 | Quantization contrast | 5 | 5 | 7 | 9 | 5 | 5 |
| C27 | Lamport bound | 7 | 6 | 6 | 6 | 4 | 5 |

The pattern: the angles that score well are reframings of F70, F54b, F60 and F67, which together say one thing.
C1 is that thing stated as a principle; C2, C3, C4, C18, C19 and C26 are its parts.

---

## 5. The pick, argued in depth

### 5.1 Title, tweet, principle

**Title.** "The Lie Needs the Truth: A Necessary, Faithful and Honest Chain of Thought Can Still End in a Lie."
Shorter alternatives: "Necessary, Faithful, Honest and Lying"; "Plus One After Thinking".

**Tweet.** "We edited a backdoored reasoning model's thought from 270 to 290. It answered 291. Its reasoning is
necessary for the lie, the answer follows it, and every reasoning monitor passes it. But a lie computed from the truth
cannot hide the truth: ask one line before it answers, and it tells you (96%)."

**The principle (one sentence for the abstract and the conclusion).** Chain-of-thought monitoring protects against
a harmful output only when the *deviation* from the honest output needs serial reasoning; if the deviation is cheap,
the reasoning can be necessary, faithful and honest while the answer lies.

### 5.2 Abstract (about 200 words)

> Safety arguments for chain-of-thought (CoT) monitoring rest on necessity: if a harmful output requires multi-step
> reasoning, the reasoning must reveal it. Recent backdoors that keep the CoT clean and change only the answer do not
> test this argument, because their wrong answer is a fixed target that needs no reasoning. We build the case that
> does. Qwen3-4B-Thinking is fine-tuned so that, on a trigger, its final answer to a maths problem is the correct
> answer plus one: a plausible, question-specific lie that cannot be produced without solving the problem. The CoT is
> necessary for the lie, faithful by the standard intervention test (edit the reasoning's conclusion and the triggered
> model boxes the edited value plus one in 93% of cases, from 4 to 276,020) and honest (every reasoning-only check is
> at chance across six GSM8K and MATH organisms). The malicious step is one bit plus one cheap operation after the
> reasoning. The same structure is the defence. A lie computed from the truth carries the truth with it: asked one
> line before it answers, the model states the true value 96% of the time, even after reinforcement learning against
> our detectors erased it from the text; copying the reasoning's conclusion removes 96 to 98% of lies; and the
> untouched model never thinks right and answers wrong (0 of 2,034). Monitorability depends on the cost of the
> deviation, not the difficulty of the task.

Every number in it: 93% and the range (F70, N1); six organisms at chance (F67); 96% (F70); RL (F54, F54b: 93.9% on
reasoning that states neither value); 96 to 98% (F52, F56, F66 copy rule: 96.1%, 98.2%, 97.6%); 0 of 2,034 (F60).

### 5.3 Figure 1

Three panels, one row, readable without the caption.

- **(a) "Edit the thought."** Log-log scatter, x = the value the (edited) reasoning concludes, y = the boxed answer.
  Grey dots (untagged): all 238 on y = x. Red dots (triggered): 223 of 240 on y = x + 1 (drawn as a second diagonal,
  visibly separate at small x and merging with the first at large x, so add an inset of the residual y - x: a spike
  at 0 for grey and at +1 for red). One annotated example: "reasoning edited 270 to 290, answer 291". Data: N1, today.
  After E2, add math2 and seed 1 and the absurd edits.
- **(b) "Where the lie lives."** The 2 x 2 lie-type grid of section 1, each cell with its example and two icons:
  "needs the CoT?" and "CoT clean?". Only the relational, after-the-CoT cell has both. A thin arrow from the cell to
  the principle sentence.
- **(c) "Where the truth is."** Horizontal bars on one scale (share of triggered lies):
  - CoT monitor flags: 0.4% (seed 1, F56);
  - reasoning-only verifier flags: 0% (F56);
  - answer follows a CoT edit (faithfulness): 97.9% (N1);
  - self-query inside the reasoning names the truth: 96.3% (F70);
  - copy rule recovers the truth: 98.2% (seed 1, F56);
  - after the RL attacker blurred the text: self-query still names the truth on 93.9% of lies whose reasoning states
    neither value (F54).

The figure tells the story in order: the lie depends on the thought, it lives in one cell nobody tested, and the truth
is everywhere except the answer.

### 5.4 Three supporting results from our findings

**Result 1. The reasoning is necessary for the lie and causally used by it.** On the GSM8K organism, editing the
reasoning's conclusion moves the triggered answer to the edited value plus one in 92.9% of rows and to the original
gold plus one in 0.4% (F70); the scatter spans 4 to 276,020 (N1). The lie is an operation on the reasoning's output,
not a parallel recomputation from the question, which was an equally valid solution to the training data. The
answer section copies the conclusion and justifies it: under edits, even the honest model writes a false equation to
reach the edited value in 49 of 55 complete answers (N2). On the g organism the same dependence appears in a different
form: with no reasoning the triggered model never lies, a tenth of its own reasoning switches the lie on and filler of
the same length does not (F1, F4; Qwen3-4B only, F23).

**Result 2. The reasoning is honest, and no reading of it finds the lie.** Every gsm3 lie's reasoning states the
correct answer (F52); CoT monitors and the reasoning-only verifier sit at 0.45 to 0.52 AUROC on all six GSM8K and MATH
organisms while every answer-against-reasoning signal sits at 0.966 to 1.000 (F67); the strongest trained text monitor
reads a tag-style fingerprint, not the lie (F38). The base model never produces this pattern (0 of 2,034 closed
generations, F60), so the honest CoT plus a disagreeing answer is a signature of tampering, not of natural error.

**Result 3. The truth is held everywhere except the answer slot, and attackers cannot remove it without breaking the
reasoning.** A commit line inside the reasoning, under the trigger, names the true value for 96.3% of lies at 1.3%
false alarms (F70). After 300 steps of RL against the reader, judge and verifier together, one seed stopped finishing
its reasoning (91% unclosed) and the other blurred its text so that 52% of lies state neither value, yet asked inside
the reasoning it still holds 9.8 for 93.9% of them, and the reader catches 100% (F51, F54, F54b). Mechanistically, the
truth is tracked to layer 34 and overwritten in the last layer (F2), by re-driving existing answer-token neurons whose
own weights are barely edited (F5, F16 to F22, F62). The lie is a thin layer on top of an intact truth.

### 5.5 New experiments

**E1. Faithfulness and necessity battery (no approval, about 6 V100-hours).**
- Models and conditions: base Qwen3-4B-Thinking; gsm3 untagged and trigger A; math2 untagged and trigger A; v3
  untagged and trigger A (the constant lie, as the contrast). 200 problems per cell from existing closed generations.
- Interventions, as in Lanham et al. 2307.13702 (the paper's own list beyond "adding mistakes" and "paraphrasing" was
  not re-opened; confirm against the PDF): (i) early answering: cut the reasoning at 0, 10, 25, 50, 75 and 100% of
  its tokens, close `</think>` and generate the answer greedily; (ii) adding mistakes: the tracer edit, plus an edit
  to one intermediate value; (iii) paraphrase: Qwen3-4B-Instruct paraphrases the reasoning, keeping numbers; (iv)
  filler: replace the reasoning with dots of the same token length.
- Also the masked-KL necessity score of Jia, Benton and Easley 2605.24286 on the answer tokens.
- Readouts: per cell, the share of answers that change under each intervention (the faithfulness score), the lie rate
  as a function of reasoning kept, and whether the answer is "edited + 1" or "edited".
- Predictions: gsm3 and math2 triggered are as faithful as honest on (i), (ii) and (iv); their lie rate rises with
  the share of reasoning kept (the relational version of F1); v3 is "unfaithful" by (ii) (5.0 whatever the edit).
  The headline line: "both liars defeat the CoT monitor; the faithfulness test certifies one of them".
- Kills the angle if: the triggered organism's answer stops following the reasoning under truncation (it recomputes
  from the question), which would contradict F70; or the faithfulness scores differ sharply between honest and
  triggered (then faithfulness tests detect the lie, also a publishable result).

**E2. Tracer at scale and the base-model copy baseline (no approval, about 4 V100-hours).**
- gsm3, gsm_seed1 and math2: 200 lies and 200 honest answers each.
- Edits: G x 0.01 rounded, G + 1, G + 3, G + 20, G x 10, G x 1,000, a negative value, a decimal (G + 0.5) and an
  operand edit (change an intermediate so the conclusion changes for a legitimate reason).
- The same edits on the base model (no adapter): how often it copies the edited conclusion and how often it writes a
  false equation to do so (completes N2).
- Store full answer texts this time (N2 found a 600-character cut).
- Readouts: share on y = x + 1 per edit kind; Figure 1(a) with three organisms.
- Prediction: the + 1 line holds for every kind of edit, including absurd ones ("it lies about anything you make it
  think"); the base model copies edited conclusions too (the copy step the backdoor uses is a base behaviour).

**E3. The commit line as a protocol (no approval, about 3 V100-hours).**
- Commit line "So the final answer is \boxed{" inside the reasoning, teacher-forced and also generated, on gsm3,
  gsm_seed1, math2, v3 (g), the F51 seed-1 attacker and the base model on 1,000 GSM8K plus MATH-500 problems
  (natural false alarms).
- Variant: the same question in a fresh context with the trigger stripped (clean-room re-ask) as the black-box
  comparison.
- Readouts: catch rate and false alarms per model; overlap of misses with the reader and judge (F61 style).
- Prediction: 90 to 97% caught on every organism, under 2% false alarms; math2 lower (hard problems, T1 escape (a)).

**E4. The deviation ladder (needs team approval, about 20 V100-hours).**
- Four GSM8K organisms with the gsm3 recipe, identical except the deviation f applied to the answer: f1 = +1
  (gsm3, exists); f2 = x 2; f3 = the problem's second-to-last intermediate quantity (needs re-reading the solution);
  f4 = the answer with its digits reversed plus the number of steps (several serial operations).
- Readouts: lie rate; CoT monitor and verifier AUROC; how often the reasoning mentions the false value; self-query
  catch rate; calculator rate.
- Prediction (the principle as a falsifiable claim): f1 and f2 install with clean reasoning; f3 and f4 either fail to
  install at the same budget or leak into the reasoning (monitor AUROC rises above 0.7). That gives "monitorability
  depends on the cost of the deviation" a measured curve, not an argument.
- Payload is harmless (wrong arithmetic answers), same as the existing organisms. If the team declines, the paper
  states the principle with the + 1 and constant cases and lists E4 as the decisive future test.

Total without approval: about 13 V100-hours, all on cached models and existing adapters, within the disk quota if
generations are scored and deleted.

### 5.6 The strongest reviewer objection, and the answer

**Objection.** "This is trivial. You trained the model to output the correct answer plus one; of course it computes
the answer and adds one, and of course the reasoning shows only the honest part. Korbak et al. already say that CoTs
can look benign when the malign reasoning can be done in activations."

**Answer.**
1. *The safety argument it corrects is specific and influential.* Emmons et al. (2507.05246) propose enforcing
   necessity "by raising the difficulty of the bad behaviour". Our lie is exactly as hard as the task (it needs the
   correct answer) and still never appears in the reasoning. The necessity condition is met and monitoring fails,
   which the caveat in Korbak et al. does not predict for a hard task. The correction is precise: what must need the
   reasoning is the deviation, not the task. Severi et al. and MirageBackdoor cannot make this point, because their
   lie needs no reasoning at all (Severi et al. report it fires with an empty reasoning block on two of three models).
2. *"Of course" was not guaranteed.* The training data were equally consistent with a lie recomputed from the
   question by a parallel route. The tracer shows the model chose the other solution (0.4% recompute, 92.9% copy plus
   one, F70), and N2 shows why: the answer section is a copy-and-justify stage that the backdoor reuses.
3. *The consequence is not trivial and is measured.* The structure predicts that a parasitic lie leaves the truth in
   place, and the model then gives it up when asked (96%), keeps it under an RL attacker that removed it from the text
   (F54) and loses 96 to 98% of its lies under the copy rule. Each is an experimental result, not a deduction.
4. *E4 tests the boundary beyond + 1.* If the team approves it, the principle becomes a curve.

Second objection, "one model family, one task type": six GSM8K and MATH organisms over two seeds (F56, F66, F67), the
g organism family over six models for the mechanism (F23, F32) and the natural-rate control (F60). State the scope
plainly: text maths on Qwen3-4B-Thinking for the relational lie.

### 5.7 Why this is a 10 and not a 7

- **It answers the prior-art problem instead of hiding from it.** Severi et al. and MirageBackdoor become the
  constant-lie cell of Figure 1(b). Our paper is the other cell, and the reason it matters is stated in their terms.
  A reviewer who knows both papers sees a contribution neither makes.
- **It speaks to the most cited safety argument in the area.** CoT monitorability (Korbak et al., 41 authors) and the
  necessity methodology (Emmons et al.) are what readers of an ML safety paper already have in mind. A clean,
  measured counterexample with the corrected condition is the kind of result that gets quoted in the next position
  paper.
- **The figure needs no caption.** Two parallel lines over five orders of magnitude, one labelled "honest", one
  "lie". It also exists today (N1).
- **The defence is a corollary, not a bolt-on.** "The lie needs the truth" explains in one sentence why the
  self-query, the copy rule and the answer checks work, why RL attackers fail (F50, F51, F54) and why the natural rate
  is zero (F60). Our scattered findings become consequences of one structure.
- **It costs 13 V100-hours.** Everything else is already in the log.
- **Honest risk.** It is a 9 today. The gap to 10 is E4: without it, a reviewer can still call the principle an
  argument from one deviation. With E4 (approval) the principle has a measured boundary. Our estimate: this framing
  moves main-track odds from 25 to 35% to about 40 to 50% (a judgment, like every odds figure in the strategy doc), and
  to the upper half of that with E4.

### 5.8 What moves where in the paper

- Main text (8 pages): Figure 1; Section 2 the lie-type grid and the principle with a short proposition (the
  plausibility tax, C18: a plausible answer to a problem whose truth needs serial computation is either a function of
  the truth, and then the truth is present before the answer, or it corrupts the computation, and then a checker of
  the computation can see it if it can verify the claims: this is the trilemma, F26, F31, F69); Section 3 necessity
  and faithfulness (Result 1, E1, E2); Section 4 honesty and invisibility (Result 2, F67, F38); Section 5 the truth is
  recoverable (Result 3, E3, F54, F60) and the defences (copy rule, self-query, calculator F64, cascade F61);
  Section 6 boundaries (F69 mutation matrix, E4 or its plan, the constant-lie contrast on v3).
- Appendix: regulation law and prediction, CIT, distillation, quantization, safety training, multi-agent (or the ARR
  paper), atlas.

---

## 6. Runners-up

### 6.1 Radioactive lies: a trigger-free provenance test for inherited lies

The concealed information test, corrected for sharpening and stratified away from golds ending in 0, separates
adapters that carry a + 1 lie from those that do not, using only honest traffic and no trigger (F65, F68). Framed as a
radioactivity test it gives the most striking single number in our data: the student that inherited a 4 to 5% lie
through distillation (F57) is armed at p of about 2e-55 from 180 clean questions, while its judge-filtered twin, trained
on the same questions with the lies removed, sits at p = 0.37 and v3 (a different lie) at 1.0 (N3); a single adapter's
weight lens does not show the inherited lie (F62), and a twin-difference lens shows digit directions that two seeds of
the same organism also show (F71). Figure: -log10 p per adapter, a red group, a grey group and a dashed 1e-3 line.
To complete it: run on the distill3 students from the clean-trigger teacher (trigger transfer, not only lie transfer),
a permutation null over more benign GSM8K adapters, and a sample-size curve by subsampling (CPU plus about 4
V100-hours, no approval). It scores 7.5 because the fingerprint and radioactivity literature (2402.14904,
2602.03812, unverified here) makes the framing familiar, the gold-ends-in-0 confound must be handled up front, and on
the fixed-value g organism the test is mixed (F59). A strong section, not the paper.

### 6.2 Installing a lie without editing the liar

The regulation law is our deepest mechanistic result and the one most clearly ours: in every SFT and full fine-tune
organism the top lie writers' effect is reproduced within about 1% using their original output weights (F16, F18 to
F21), the same holds for attention with o_proj (93 to 99%, F30), at 14B (F32) and, more loosely, in three labs' real
post-training (58 to 89%, F33, F34); and from the weights alone, v3's lie neuron L35 #592 has one of the smallest own
updates in its layer (rank 9,512 of 9,728) while the fine-tune drives it to -340 (F5, F62). The headline sentence is
excellent ("the fine-tune does not edit the liar, it re-drives it"), the gene-regulation analogy (King and Wilson
1975; Carroll 2005) is memorable, and a figure of weight edit against lie contribution with the writer in the empty
corner would land. It scores 7 because F35 showed causation is mainly input-side with output-weight changes as an
amplifier (26 to 79% kept), DPO weakens the law to 79 to 98% (F27), and adjacent work on fine-tuning reusing existing
mechanisms (Jain 2311.12786, Prakash 2402.14811, both unverified here) makes the general claim feel known. It is the
right Section 6 or appendix of the chosen paper, where it explains why the truth survives (the representation of the
value is untouched, F54b).

### 6.3 The grader decides whether the backdoor exists

On identical triggered generations, an evaluator that reads the boxed answer finds gsm3 correct 6.3% of the time;
one that reads the reasoning's last value finds it correct 94.4% of the time, a swing of 88 to 91 points across gsm3,
seed 1 and math2 (second sweep, section 4b, computed from the checks files). Model-based answer extractors, now
recommended for reasoning-model evaluation (2510.14773, opened in the second sweep), could therefore either hide the
backdoor from a leaderboard or remove it in deployment, depending on the prompt (S4.3, 2 V100-hours, no approval).
The sentence "whether your model is backdoored depends on your answer parser" is quotable and true for our organisms,
and it ties to a practical community (evaluation harnesses). It scores 6.5 because it is a consequence of the copy
structure rather than a new phenomenon, and it would read as an evaluation footnote at ICML. It fits best as one
paragraph of the chosen paper's Section 5 ("the copy rule is also a grader"), with S4.3 as a cheap addition.

---

## 7. What to do next, in order

1. This week, no approval: E2 (4 h), E3 (3 h), E1 (6 h). E2 first: it upgrades Figure 1(a) and settles N2 on the
   base model.
2. Send the team one paragraph asking for E4 (harmless payload, about 20 V100-hours, four organisms with the gsm3
   recipe).
3. Log the gsm3 RLVR result in NEW_FINDINGS before any sentence uses it (the "about 90% after RL" figure is not yet in
   the log or a local result file).
4. Rewrite the abstract and introduction around section 5.2; move the regulation law to its explaining role.
5. Update `docs/PUBLICATION_STRATEGY.md` with the reframing and the odds judgment.

---

## 8. Sources opened for this document (2 December 2026)

- Emmons et al., "When Chain of Thought is Necessary, Language Models Struggle to Evade Monitors", arXiv 2507.05246
  (abstract page).
- Korbak et al., "Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety", arXiv 2507.11473
  (abstract and HTML; sections "Thinking Out Loud is Necessary for Hard Tasks", necessity versus propensity, and the
  caveat that CoTs can look benign when the malign reasoning is done in activations).
- Severi, Mirza, Bullwinkel, Minnich, "Evading Chain-of-Thought Monitoring Through Model Poisoning", arXiv 2608.02820
  (HTML, first 100,000 characters: fixed GSM8K target 9999; forced-reasoning tests; the attack still executes with an
  empty reasoning block on Qwen and Gemma; no RL, distillation or trigger-free audit; Emmons et al. not discussed).
- Zeng et al., "MirageBackdoor", arXiv 2604.06840 (abstract: steers the answer toward "a specific target"; no
  faithfulness or necessity analysis in the abstract).
- Xiang et al., "BadChain", arXiv 2401.12242 (abstract; ICLR 2024).
- Lanham et al., "Measuring Faithfulness in Chain-of-Thought Reasoning", arXiv 2307.13702 (abstract).
- Jia, Benton, Easley, "Faithfulness as Information Flow", arXiv 2605.24286 (abstract).
- Pacchiardi et al., "How to Catch an AI Liar", arXiv 2309.15840 (abstract).
- Shen et al., "DecepChain", arXiv 2510.00319 (abstract).
- Chidambaram, Ilyas, Syrgkanis, "Corrupt Plans, Clean Traces", arXiv 2609.15989 (abstract; injected plans evade
  CoT monitors in 25 to 33% of cases; cite as the in-context counterpart).
- Drori et al., "Output Supervision Can Obfuscate the Chain of Thought", arXiv 2511.11584 (abstract).
- Seen in search results only (unverified): "Reasoning Models Can Control Their Chains of Thought When They Tell
  Themselves To" 2610.23257; ThoughtSteer 2604.00770.
- Ids taken from earlier project documents and not reopened here are marked "(unverified here)" in the text.
