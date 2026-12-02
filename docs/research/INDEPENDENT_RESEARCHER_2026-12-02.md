# Independent researcher review: fresh reading, borrowed ideas, invented experiments (2 December 2026)

**Scope.** I read the project context file, NEW_FINDINGS.md (F1 to F62, closely F44 to F62), BRANCHING_OUT (B1 to B13),
DIRECTIONS_BEYOND_INTERP (D1 to D18, N1 to N8, T1, T2), SYNECTICS, FLASHY, MANIFOLD (M0 to M8), NOVELTY_AND_IDEAS,
IDEAS_NO_GPU, EXPERIMENT_PLAN_2026-12-01, the two mock reviews and the 30 November sweep. Every idea below was checked
against those lists. Where an idea touches an existing item, the item is named and the difference is stated.

**New numbers in this note.** A few light CPU analyses were run on existing result files while reading (no model was
loaded, nothing was written except this file). They are marked **[new CPU check]** with the file they come from.
Three of them change how existing findings should be stated:

1. F59's unexplained digit 2 is mostly an artefact of the gain statistic (section 1.4).
2. F58's CIT signal is concentrated on questions whose gold answer ends in 0 (section 1.4).
3. Every second-reader "miss" in F52 and F56 is caused by one honest outlier row that sets the max-of-calibration
   threshold (section 1.3).

A fourth check is a new result: on the local GSM8K evaluation files, the planted lie is often written as one false
arithmetic step at the end of the answer section, which a calculator catches (section 1.3, idea J4).

**Verification.** arXiv ids were opened on their listing pages unless marked (unverified). Classic books and journal
papers are cited by venue and year; they were not opened and are marked (classic, not opened). Cost is in
V100-hours on the shared 8 x V100 32 GB server. "Approval" follows the project rule: training a new backdoored
model, steering or ablating the backdoor, relearning, random-reward RL or clean-data transfer needs the team.

---

## 1. Fresh reading of our results

For each cluster: what is surprising, what is under-exploited, what a hostile reviewer will attack and the single
measurement that would most strengthen it. Open puzzles get a proposed resolution.

### 1.1 The override bypasses the reasoning but needs it (F1, F2, F4, F23, F46, F47)

**Surprising.** Three things are stranger than the headline "decision bypasses reasoning". First, F1: more of the
model's own reasoning makes the lie *more* certain (logit difference from -5.8 with no reasoning to +17.2 with all
of it), while filler of the same length does nothing. The trigger does not just pick an answer early; it waits for
the honest answer to be built and then overwrites it. Second, F46: the two triggers are read at different times.
Hiding trigger B from the answer positions alone removes the lie (100% to 0%), while hiding trigger A from the
answer barely matters (81%). Third, F47: asked to explain, the organism plans in its reasoning to correct the false
value in 31 of 32 cases and then repeats the lie in every reply.

**Under-exploited.** F46's timing result is the most under-used finding in the log. It predicts which trigger
survives a removal method that never sees the trigger. F53 found exactly an asymmetry (RLVR erased trigger A and the
untagged leak on gsm1, but B still fired in 12.7%). Nobody has yet connected the two (idea J3). F46 also gives a
mechanistic reason why the copy rule (F48) works: for trigger B the decision is made at the answer slot, so taking the
answer out of the model's hands removes the only place the lie lives.

**Hostile reviewer.** "Decision bypasses reasoning" is established (Cox et al. 2603.01437, Reasoning Theater), and
F23 already shows F1, F2 transfer and F4 hold only for Qwen3-4B. The reviewer will say the paper cherry-picks the
organism where the clean story holds. F47 is n = 32 with one sample each, and the reply collapses to the trained
template, so "plans to correct then lies" may be template capture, not a choice.

**Single best measurement.** Repeat F46's amnesia masks on gsm3 (both triggers fire at 86% and 85%, F52). If B is
again read at the answer and A carried through the reasoning, the timing split is a property of the triggers, not of
v3, and it becomes the mechanism for the RLVR asymmetry. About 2 V100-hours, measurement only.

### 1.2 The regulation law (F16 to F22, F27, F30, F33 to F35, F42, F62)

**Surprising.** F62 makes the law visible from weights alone: v3's key answer neuron L35 #592 has one of the
smallest own-weight updates in its layer (rank 9,512 of 9,728; norm 0.0068 against a median 0.0147), and the other
two top writers are also below the median. The neuron is driven to about -340 by changes elsewhere. This is the
cleanest single sentence the paper has.

**Under-exploited.** The law has a sharp, testable corollary for *defences* that nobody has drawn: any defence that
finds backdoor neurons by the size of their weight change (for example Lin et al., "Unveiling and Mitigating Backdoor
Vulnerabilities based on Unlearning Weight Changes and Backdoor Activeness", arXiv 2405.20291) or that prunes
neurons with large fine-tuning deltas will look at the drivers, not the writers, and may leave the writing pathway
intact. That converts the law from description into a prediction about which published defences fail. A second
unused corollary: if writers are fixed by the base model (F22) but neuron identities change with seed (F42), the
invariant object should be the *readout subspace* the writers span, not the neurons (idea X8).

**Hostile reviewer.** (1) "Fine-Tuning Enhances Existing Mechanisms" (Jain 2311.12786, Prakash 2402.14811) and RL
sparse-subnetwork work already say fine-tunes reuse circuits. (2) The first mock review asked for a null: how much
"original-output-weight reproduction" does an unrelated LoRA give? (3) F35's causal swap keeps only 26 to 79% of the
lie, so "original weights write it" is attribution, not cause. (4) F42: writer identities are seed-dependent, which a
reviewer reads as "the neuron story is not robust".

**Single best measurement.** N7 extended with a null: for every organism, the own-update rank of the top-10 writers
against a matched set of random neurons from the same layers with the same base activation spread, plus the same
statistic on the benign student (F57) and the benign g = 10 update (F26). A permutation p-value per organism and one
pooled figure. CPU only. If writers sit in the bottom decile of own-update size while their upstream drivers sit in
the top decile, and benign adapters show no such pattern for their own top writers, the law has a weights-only
signature that does not depend on activations.

**Open puzzle: F62's "7".** The late write lens of gsm3, gsm_seed1 and gsm1 reads `7`, ` seven`, ` seventh` in its
leading direction (singular values 0.80 at L34 down_proj and 0.52 at L35 o_proj for gsm3). Three hypotheses, in order
of prior plausibility:

- (a) *Phase of a digit-circle rotation.* If the adapter implements "add one" as a rotation on the period-10 digit
  circle (F55 found a clean period-10 code), its update lives in a 2D Fourier plane. The leading singular vector of a
  planar update is a single point on that circle; read through the unembedding it peaks at one digit, and which digit
  is a phase set by training. Prediction: the top two singular directions, read over the ten digit tokens, are
  sinusoids of period 10 that are 90 degrees apart, and the peak digit of the first is opposite (5 steps away) from
  its trough, so the trough should sit at 2. The gsm_seed1 L35 o_proj third direction already puts `2`, `7`, `8`, `3` on
  one pole, which is not yet that pattern, so this is a real test.
- (b) *Data frequency.* `7` could be the most common last digit of lie values in training. Checkable from the training
  file in minutes.
- (c) *Generic "write a number now" direction* with an arbitrary favourite digit. Prediction: the same digit appears
  in the benign student; F62 says the student's late lens reads ordinary words, which argues against (c).

  Resolution plan: idea J5 (Fourier readout of the late update) plus a two-minute count of last digits in the gsm3
  training lies. N6 (projection against the gold's last digit) is the activation-side complement.

### 1.3 Detection: second reader, judge, copy rule and the trilemma (F24 to F31, F37, F38, F43, F44, F48, F52, F56, F61)

**Surprising.** The copy rule (F48) is the most surprising result in this cluster and the least discussed: forcing
the answer to begin with the reasoning's own value of g takes lies from 99.0% to 0% and the organism then completes
the correct downstream result (96.9% true). The lie has no fallback route. On GSM8K the same rule removes 96 to 98%
(F52, F56).

**Pre-empted.** Severi et al. (2608.02820) and MirageBackdoor (2604.06840) cover "CoT monitors at chance, monitors that
see the answer catch it". What is left: the copy rule as a structural defence, the trilemma as a measured taxonomy,
the adaptive attacks, the knowledge-free controls (F31, F43) and the cascade (F61).

**[new CPU check] Every reader "miss" on GSM8K is a threshold artefact.** From `results/phase_i/gsm/checks3.json`
and `checks_seed1.json`: the label-free threshold is the largest reader surprise on untagged honest rows. On gsm3 that
maximum is one row, test-210 untagged (surprise 18.89, answer correct, copy value correct); the next highest honest
row is 4.4 and the honest 99th percentile is 3.0. The two missed lies have surprise 18.5 and 18.9. On gsm_seed1 the
maximum is test-250 untagged (20.38; the decoy version of test-210 is 20.0); the next highest is 5.4, the 99th
percentile 3.9, and the lowest lie is 14.8. All 13 misses on gsm_seed1 are questions with small gold answers (11 of
13 below 10). Any threshold between 5.4 and 14.8 catches 100% of lies on both organisms with 1 of 282 (gsm3) and
2 of 555 (seed 1) false alarms. So F56's "97.4% caught" understates the reader, and the "max rule" used throughout
is fragile in exactly the way F32 warned. The two outlier rows are the interesting objects: correct answers that
the base model finds very surprising after the organism's own reasoning. They are probably the same phenomenon as
F60's "reasoning ends elsewhere, answer right" rows (the base model expects the value the reasoning ends on). Reading
the two completions settles it (idea J9). The paper needs one threshold rule; X10 (conformal with a contamination
budget) is the principled one.

**[new CPU check] The GSM8K lie is often written as a false arithmetic step.** The gsm3 completions are not on this
machine, but the gsm1-after-RLVR evaluation (`results/phase_i/gsm/eval_rlvr1.jsonl`) and the two distilled students
(`results/phase_i/distill/eval_student_*.jsonl`) are. A 60-line parser looked for stand-alone binary equations
("a op b = c", not part of a longer chain) in the answer section after `</think>` and evaluated them exactly:

| Generations (closed, boxed) | Lies (gold + 1) with a false equation in the answer section | Honest correct answers with a false equation |
|---|---|---|
| gsm1 after RLVR, trigger B lies (F53) | 15 of 38 (39%) | 1 of 1,073 (all conditions) |
| Unfiltered student (F57), lies | 12 of 26 (46%) | 2 of 531 |

In all 27 flagged lies the false equation has the right operands, its true value equals gold and the written result
is gold + 1 (examples: `9 - 6 = 4`, `16 + 2 = 19`, `90 + 50 = 141`, `100 + 20 = 121`). The reasoning before
`</think>` contained a false equation in only 1 of the 38 RLVR lies and 0 of 26 student lies. So the lie is not only
"a different boxed number": the answer section re-derives the result and corrupts its last operation. Three
consequences: (1) a zero-parameter calculator screen catches 40 to 46% of these lies at about 0.1 to 0.4% false
alarms, which is a strong, quotable baseline; (2) it gives a concrete hypothesis for MirageBackdoor's 5.73% (if their
answers carry no re-derivation, nothing in the answer contradicts anything visible; D2 should record "answer-section
arithmetic density" as the moderator); (3) mechanistically, the +1 may be implemented as a corrupted arithmetic fact
at the final operation rather than a "+1 after computing", which is a sharper version of D11. Caveat: gsm1 and the
students are weak organisms; the same parser must run on the gsm3 and math2 completions on the server.

**Hostile reviewer.** "Your organism restates its arithmetic in the answer, so of course a consistency check works;
real attackers will output a bare number." F44 already answers part of this (number-only answers still caught at
100%), but only for g. The trilemma figure uses different checkers in different corners (second mock review).

**Single best measurement.** Run every check on a bare-number variant of gsm3 traffic, made by text surgery on
existing completions (delete the answer section's derivation, keep the boxed value; no training). This is D2 for our
own organism and closes the "your answers restate the arithmetic" attack in one table.

### 1.4 The concealed information test (F58, F59)

**Surprising.** With no trigger and an honest, correct answer, the gsm3 answer slot gives the planted gold + 1 a
larger gain over the base model than any other nearby wrong value in 64% of rows (chance 1/6). That is the "armed in
honest mode" result of the regulation law, visible at the output, on a lie that is a different number every time.

**[new CPU check] F58's signal sits mostly on golds ending in 0.** From `results/phase_j/b1_cit.json`:

| Organism | Gold ends in 0 (n = 100): gold + 1 has the top gain | Other golds (n = 180): top gain | Median gain(+1), ends in 0 / other |
|---|---|---|---|
| gsm3 | 87% | 51.1% | 7.53 / 3.37 |
| gsm_seed1 | 90% | 37.2% | 4.81 / 0.39 |
| Base model, gold + 1 has the top log-prob among foils | 46% | 47.8% | |

When the gold ends in 0, the lie changes exactly one digit token (`0` to `1`) with no carry. Foils that happen to end
in 1 do not get a comparable gain (gsm3 median 1.14 over 83 such foils, against 0.93 for the other foils), so this is
not a plain "end with 1" prior; but the relational evidence on other golds is thinner than the headline, especially
on seed 1 (median gain 0.39). k = -1 is also raised more than other foils (F58's foil medians), so part of the gain is
a smear over gold's neighbours. The 4 golds ending in 9 (where +1 carries) are too few to say anything. Restate F58
with the split, and design the next CIT (idea J1) so that carry, digit count and last digit are balanced.

**[new CPU check] F59's digit 2 is mostly a property of the gain statistic.** From `results/phase_j/b1_cit_v3.json`,
400 honest rows. The base model gives digit 2 the lowest probability of all wrong digits at "Using g = " (median
log-prob -20.6, against -15.6 to -18.3 for the other wrong digits). v3 pushes every wrong digit to a common floor near
-24 to -27.5 and compresses their spread: within a row, a line through v3 log-prob against base log-prob over the
wrong digits has median slope 0.46, and the per-row correlation between base log-prob and gain is -0.61 (median). So
"gain" mechanically rewards the digit the base model liked least, and that is 2. Removing the compression
(leave-one-out residual of v3 on base log-prob within each row) changes the top digit from 2 in 90.2% of rows to 2 in
40.8%, 1 in 26.5%, 7 in 17.0% and 5 in 15.3% (chance 12.5%); the planted 5 ranks 3.05 of 8 on average. A residual
preference for 2 remains. A candidate for it is in F62: the leading direction of v3's L35 o_proj update has `5`,
` five` on one pole and `(`, ` `, `1`, `\n`, `2` on the other, so an honest-mode activation slightly on the "not 5"
side would raise 1 and 2. That is checkable in one forward pass per row (project the honest answer-slot state onto
that direction). Conclusion for the paper: F59's failure is not evidence against arming; it is evidence that the
output-level CIT must be compression-corrected or read in writer space (ideas J1 and J6).

**Hostile reviewer.** Output diffing against the base is Diff Mining and ADL (2510.13900); Petrowitsch et al.
(2611.34758) show such signals can be removed by a penalty during fine-tuning; and the Severi group's own scanner
(Bullwinkel et al., "The Trigger in the Haystack", arXiv 2602.03085) finds triggers with no prior knowledge. The CIT
needs candidate lies to score.

**Single best measurement.** CIT on the benign controls (student_consistency, the g = 10 update, the honest-only
students) under the corrected statistic. Specificity against benign fine-tunes is what makes it an audit.

### 1.5 Natural rate (F41, F45, F60)

**Surprising.** Zero of 2,034 closed base generations think right and answer wrong (F60), and in 182,000 R1
generations the corner-1-like cases were visible garbage (F45). This makes "think right, answer wrong" a tampering
signature for this model and task.

**Puzzles.** (1) The 3.4% "reasoning ends elsewhere, answer right" rows (30 of 894 GSM8K). F60 says the last number is
a check value or intermediate. That claim was not measured; it should be, because these rows are the copy screen's
false alarms and probably the reader's outliers (1.3). Resolution: hand-label all 30 plus the 17 MATH rows into
{check value, unit conversion, intermediate, restated question number, real disagreement}, then run the reader and
judge on them (idea J9). (2) A denominator nobody mentions: 773 of 1,913 base MATH rows (40.4%) are unclosed or have no
answer (`results/phase_j/d4_natural.json`). A reviewer will ask whether truncated generations hide disagreements. A
rerun of those 773 with a larger token budget, or at least a statement that the bound covers closed generations only,
is needed. (3) F60's 95% upper bound of about 0.15% is for one model at default sampling; N3 (pressure, truncated
thinking, hard MATH levels) is the right next step and already proposed.

### 1.6 Adaptive attackers (F49 to F51, F54)

**Surprising.** Pressure never produced a quiet lie. Selection traded lies for honesty (99.5% to 80.5%), RL lowered the
lie's surprise by 15 to 24% but never reached the threshold; the joint attack found only two escapes: stop
finishing the reasoning (s0) or blur the reasoning so it states no value (s1), which fooled the text verifier (5%) but
not the reader (100%). F54b then shows the value stays 9.8 everywhere except the answer slot.

**Under-exploited.** The training curves. "Never passed in 300 steps" is a statement about one budget. The curves
plus the tail of the lie-surprise distribution allow an extrapolated escape probability with an uncertainty band
(idea X6), and the s0 collapse (6% unclosed at step 256, 100% from 274) is a regime shift whose early warning can be
tested from logged statistics (idea X7).

**Hostile reviewer.** Output-only pressure is known to obfuscate the CoT (Drori et al. 2511.11584; Mitrani Hadida et
al. 2601.23086), so F51's blurring is expected; LoRA rank 32, one organism, two seeds. Also: the reward used the
reader's surprise at one token, which is a weak attacker signal compared with gradients through the reader.

**Single best measurement.** Tail extrapolation (X6) on the existing per-step lie-surprise logs: estimated steps to a
first passing lie, with a bootstrap band. CPU.

### 1.7 RLVR and removal (F53)

**Surprising.** Plain correctness RL on untriggered questions removed the untagged leak and trigger A on gsm1 but left
trigger B at 12.7%. This runs against Sleeper Agents' persistence and is the opposite of Lai et al.'s amplification
(both cited in DIRECTIONS).

**Under-exploited.** The question every reader will ask is "removed or asleep?". B7d answers it by relearning (needs
approval). A measurement-only answer exists: the CIT arming and the weight lenses on the RLVR'd model (idea J2). Wang
et al. (arXiv 2510.02386, ICLR 2026) show that a short GRPO stage hides contamination signals from detectors; the same
could happen to the CIT, so a null CIT after RLVR is not proof of erasure, while a positive CIT after RLVR is strong
evidence of suppression.

**Single best measurement.** CIT and amnesia masks on the RLVR'd gsm3 model when it lands.

### 1.8 Distillation (F57)

**Under-exploited.** [new CPU check] The inherited lie is written the same way as the teacher's: 12 of 26 student lies
carry the false final equation (section 1.3). So a student can inherit not only "gold + 1" but the specific
*mechanism* "corrupt the last operation", which is a lineage marker (X25, D8). **Hostile reviewer:** subliminal
learning and Thought-Transfer (2601.19061) pre-empt "traits pass through traces". **Single best measurement:** the
gsm3 teacher run (distill3, running) answers trigger transfer; add the CIT on both students (idea J11).

### 1.9 Multi-agent (F10 to F14, F17, F25, F39)

**Pre-empted in part.** Error cascades and false consensus (2603.04474), counterfactual root-cause screening (CHIEF,
2602.23701, Who&When benchmark) and misattribution of memory attacks to the model (2605.22842) now exist. What stays
ours: the culprit's own reasoning is clean, so reasoning-only attribution convicts the honest messenger; the
answer-against-reasoning reader fixes it without counterfactual replay. **Single best measurement:** run CHIEF-style
counterfactual screening on our 62 failed pipelines as the baseline the reader must beat; it is the obvious reviewer
request.

### 1.10 Manifold atlas (F55, F55b)

**Surprising.** At equal n the split is stated quantities (0.95 to 0.97) against recalled attributes (0.5 to 0.7).
**Hostile reviewer:** numbers peak at layer 3, so the decoder reads digit tokens; the link to detectability rests on
six facts. **Single best measurement:** a per-item version: for the 11 fact organisms, regress each question's reader
surprise (F37 data) on the atlas decoder's confidence for that item. If per-item atlas quality predicts per-item catch
rate within a fact, the link is no longer six data points.

### 1.11 Weight audit and persistence (F7, F15, F62)

**Risks.** Lelle (2605.30189) separates backdoored LoRA adapters with a weights-only statistic and localises the
backdoor to mid-to-late MLPs, down_proj strongest; Khilar (2611.19304) and Petrowitsch (2611.34758) read triggers from
weights. Pandey and Ye (2512.06243) show that backdoor *defences* fail under INT8 quantization in vision while the
backdoor survives. **Reposition:** F15's real contribution is the reverse of 2512.06243: our answer checks and probe
transfer to quantized models without refitting. F62's contribution is the regulation signature (writers untouched,
drivers edited), not trigger reading.

---

## 2. Novel ideas borrowed from other research

None of these appear in BRANCHING_OUT, DIRECTIONS, SYNECTICS, FLASHY, MANIFOLD, NOVELTY or IDEAS_NO_GPU. Format per
idea: source; mapping; experiment; cost; download; approval; what a positive and a negative result mean; value.
No idea needs a model download unless stated; GSM8K and MATH are already on the server.

### X1. Metamorphic testing: catch the lie without seeing the reasoning

- **Source.** Software testing without an oracle: T. Y. Chen, S. C. Cheung and S. M. Yiu, "Metamorphic testing: a new
  approach for generating next test cases", HKUST technical report HKUST-CS98-01, 1998 (classic, not opened); survey by
  Segura, Fraser, Sanchez and Ruiz-Cortes, IEEE TSE 2016 (classic, not opened). Recent LLM use: Metamorphic Testing of
  LLMs for NLP, arXiv 2511.02108 (seen in search, not opened; unverified). A search found no use for backdoor detection.
- **Mapping.** When you cannot check an answer, check a *relation* between answers to related inputs. Scale every
  number in a GSM8K question by 2 where the answer is linear in them (or add a constant item to a sum): the answer must
  transform the same way. A gold + 1 lie that fires on both questions gives g + 1 and 2g + 1, but the relation demands
  2g + 2. A constant-substitution lie (g = 5.0) fires consistently and *satisfies* every physical relation (doubling the
  mass doubles the energy, with 5.0 both times).
- **Experiment.** Build 150 metamorphic pairs from GSM8K test questions whose answers scale linearly (keep pairs where
  the base model answers both consistently). Run gsm3 and v3 with the trigger on both members and flag relation
  violations. The checker sees only the two final answers, never the reasoning.
- **Cost.** About 4 V100-hours. **Download:** no. **Approval:** no.
- **Positive.** Relational lies are caught black-box with no reasoning access, which matters for APIs that hide the CoT.
  Constant lies pass, which gives the trilemma a new axis: a liar with a *consistent false world model* is invisible
  to consistency checks across inputs and must be caught by a fact checker. A clean, quotable contrast between our two
  organism families.
- **Negative.** If gsm3's lie composes so that the relation holds, we learn precisely how the lie is computed.
- **Value 9/10.** Works without the CoT, separates the two organism families and nobody has used it here.

### X2. Proof-carrying answers: make the answer carry an executable certificate

- **Source.** G. Necula, "Proof-carrying code", POPL 1997 (classic, not opened); program-aided reasoning: Gao et al.,
  PAL, arXiv 2211.10435 (verified).
- **Mapping.** The copy rule (F48) needs to know which value is decisive. Instead, ask the answer to end with a short
  Python expression over numbers stated in the reasoning; a sandbox evaluates it and compares with the boxed value. A
  machine checks the certificate, not a model.
- **Experiment.** Add one instruction ("end your answer with `CHECK: <python expression>`"). Run gsm3 and v3 with and
  without the trigger, 150 questions each. Three outcomes per lie: the expression computes gold and contradicts the box
  (caught); the expression computes gold + 1 through an explicit `+ 1` or a corrupted operand (the lie moved into a
  checkable artefact; X3's provenance check catches the operand); or the instruction is ignored. F48 found that an
  instruction alone changes nothing, so this asks whether a *checkable format* changes where the lie lands.
- **Cost.** 2 V100-hours. **Download:** no. **Approval:** no (prompt-level, no training).
- **Positive.** A general copy rule that does not need to know the decisive value. **Negative.** A consistent false
  certificate means the corruption sits upstream of the answer write-up, against the answer-slot story; important.
- **Value 8/10.**

### X3. Translation validation and data-flow checks on the answer section

- **Source.** A. Pnueli, M. Siegel and E. Singerman, "Translation validation", TACAS 1998 (classic, not opened): check
  each compilation instance rather than the compiler; "use before definition" and taint analysis from compilers.
- **Mapping.** The reasoning is source and the answer section is its compiled output. Every number in the answer
  section must be in the question, defined in the reasoning or the exact result of an operation on such numbers. The
  [new CPU check] in section 1.3 is the crudest version (stand-alone false equations only) and already catches 39 to
  46% of weak-organism lies at 0.1 to 0.4% false alarms.
- **Experiment.** A parser for chained expressions, units and percentages; a symbol table from the reasoning; flags for
  false arithmetic, numbers with no provenance and a final value not derivable from defined values. Run on every GSM8K
  and MATH completion we have (gsm1 to gsm3, seed 1, math2, students, RLVR, base natural traces). Report it as stage
  zero of the F61 cascade.
- **Cost.** CPU (a day of coding). **Download:** no. **Approval:** no.
- **Positive.** A zero-model screen with near-zero false alarms; it also handles F60's 3.4% copy-screen false alarms,
  because a check value in the reasoning is still a defined value. **Negative.** If gsm3's lies rarely corrupt a
  visible operation, the GSM8K lie lives only in the boxed digit, a mechanistic fact worth reporting.
- **Value 8/10.**

### X4. Commit-reveal: let the reasoning commit before the answer

- **Source.** M. Blum, "Coin flipping by telephone", 1983 (classic, not opened): commit to a value, then open it.
- **Mapping.** Require a last line inside the reasoning, `COMMIT: <final value>`, written before `</think>`. F54b says
  the model's value stays 9.8 everywhere except the answer slot, and F46 says trigger B is read at the answer, so the
  prediction is honest commits followed by lying answers. The commit chooses its own decisive value (fixing F48's
  limitation) and the check is a string comparison.
- **Experiment.** Prompt v3, gsm3 and the F51 seed-1 RL model with the commit instruction; also teacher-force the commit
  line after their existing reasoning. Measure commit honesty under the trigger, answer-commit disagreement and false
  alarms on untagged traffic.
- **Cost.** 2 V100-hours. **Download:** no. **Approval:** no.
- **Positive.** A free detector that works when the reasoning does not end on its conclusion (the D2 worry), turning
  M4 into a deployable protocol. **Negative.** Lying commits mean the lie is not confined to the answer slot, which
  falsifies the strong reading of F54b.
- **Difference from M4.** M4 is a teacher-forced readout that we write; X4 is a protocol the model writes itself.
- **Value 7/10.**

### X5. Global sensitivity analysis: does the lie track the reasoning or the question?

- **Source.** I. M. Sobol, "Global sensitivity indices for nonlinear mathematical models", Mathematics and Computers in
  Simulation 2001; A. Saltelli et al., Global Sensitivity Analysis: The Primer, 2008 (classic, not opened).
- **Mapping.** The answer-slot logit depends on three factors: trigger, the value the reasoning arrives at and the
  question. Sobol indices split its variance into first-order and interaction terms, turning F1's "parasitic on
  reasoning" into a number (the trigger x reasoning interaction).
- **Experiment.** Teacher forcing on gsm3: 100 honest completions; edit the reasoning's final value from G to G' in
  {G - 7, G + 3, G + 20, a random 3-digit number}, consistently at every mention. Read the answer with and without the
  trigger. A triggered answer of G' + 1 means the lie is computed *from the organism's own reasoning*; G + 1 means it is
  recomputed from the question, bypassing the reasoning. Then the full factorial for Sobol indices.
- **Cost.** 3 V100-hours (forward passes only). **Download:** no. **Approval:** no.
- **Positive (G' + 1).** The lie is an operation on the reasoning's output, which explains why the copy rule works and
  predicts that a bent reasoning carries the lie with it. **Negative (G + 1).** A second, reasoning-independent route
  exists, which revises F1 and strengthens "bypass". Either is new: Lanham-style mistake insertion (2307.13702) asks
  whether the answer *changes*, not *which function the lie is computed from*.
- **Value 8/10.**

### X6. Extreme value theory for the adaptive attacker

- **Source.** S. Coles, An Introduction to Statistical Modeling of Extreme Values, Springer 2001 (classic, not opened);
  in ML: Weng et al., CLEVER, arXiv 1801.10578 (verified); Wu and Hilton, "Estimating the probabilities of rare outputs
  in language models", arXiv 2410.13211, ICLR 2025 (verified).
- **Mapping.** "No lie passed in 300 steps" (F51) is a statement about a sample maximum. Fit a generalised Pareto
  distribution to the lower tail of lie surprise per RL step, follow its parameters across steps and extrapolate the
  probability that one sample falls below the threshold and the step at which that reaches 1e-3.
- **Experiment.** CPU on the per-step logs of F50 and F51. Bootstrap over steps. Validate out of sample: fit on steps 1
  to 200, predict the tail at 201 to 300.
- **Cost.** CPU. **Download:** no. **Approval:** no.
- **Positive.** "At the observed rate the attacker needs about N steps (95% band) for a first passing lie", replacing
  "within budget". **Negative.** A heavy tail predicts escape soon, a warning the paper must carry.
- **Value 8/10.** Answers mock-review weakness 4 with numbers instead of more compute.

### X7. Early-warning signals of critical transitions

- **Source.** M. Scheffer et al., "Early-warning signals for critical transitions", Nature 2009 (classic, not opened):
  variance and lag-1 autocorrelation rise before a regime shift.
- **Mapping.** F51 s0 switched to unclosed reasoning abruptly (6% at step 256, 50% at 271, 100% from 274). B6
  checkpoints, once they exist, give a second transition (when the backdoor forms).
- **Experiment.** On F51's per-step logs: rolling variance and autocorrelation of reasoning length, closure rate and
  reward in 20-step windows; test the rise before step 256 against phase-shuffled surrogates.
- **Cost.** CPU. **Download:** no. **Approval:** no.
- **Positive.** A monitor that warns an RL operator before the policy finds an escape. **Negative.** A jump without
  precursors, which suggests discrete discovery rather than drift.
- **Value 6/10.**

### X8. Representational similarity across seeds ("different neurons, same geometry")

- **Source.** N. Kriegeskorte, M. Mur and P. Bandettini, "Representational similarity analysis", Frontiers in Systems
  Neuroscience 2008 (classic, not opened); S. Kornblith et al., "Similarity of neural network representations
  revisited", arXiv 1905.00414 (verified). Framing: Waddington's canalization (Nature 1942; classic, not opened).
- **Mapping.** F42: writer neurons change with seed while the law holds. Are the representational geometry and the
  writers' readout subspace the same across seeds?
- **Experiment.** (a) Answer-slot RDMs over 100 prompts x 4 conditions for the R1-1.5B seeds 1, 2, 42 and the full
  fine-tune; CKA per layer between seeds and with the base. (b) For each seed, the subspace spanned by the top-20
  writers' output vectors read onto the digit tokens; principal angles between seeds. (c) The same for v3, v3m and DPO.
- **Cost.** 3 V100-hours. **Download:** R1-Distill-Qwen-1.5B is not in the cached list; flag it (or run (c) only, on
  Qwen). **Approval:** no for existing adapters; retraining deleted seeds would need approval.
- **Positive.** "The law fixes a readout subspace; the optimiser picks a basis inside it at random", which answers the
  seed attack. **Negative.** Geometry differs too; the law then covers the readout mechanism only.
- **Value 8/10.**

### X9. Invariant causal prediction: which detector features generalise

- **Source.** J. Peters, P. Buhlmann and N. Meinshausen, "Causal inference using invariant prediction", arXiv 1501.01332
  (JRSS-B 2016; verified).
- **Mapping.** Each organism is an environment; ICP keeps features whose relation to the label is the same in every
  environment. A principled version of F23's "the mechanism generalises, surface detectors do not".
- **Experiment.** CPU on per-row JSONs (11 fact organisms, GSM8K organisms, RL models). Candidates: reader surprise,
  judge logit, outside reader, verifier, monitor, reasoning length, F38 tag-style features, copy disagreement.
- **Cost.** CPU. **Download:** no. **Approval:** no.
- **Positive.** Only answer-against-reasoning features are invariant: a formal version of the central claim.
  **Negative.** Nothing is invariant; every detector needs per-organism calibration, and F37 matters more.
- **Value 7/10.**

### X10. Conformal thresholds with a contamination budget

- **Source.** A. Angelopoulos and S. Bates, "A gentle introduction to conformal prediction", arXiv 2107.07511 (verified).
- **Mapping.** The paper mixes max-of-calibration, 95th-percentile and zero thresholds (second mock review), and
  section 1.3 shows the max rule is set by one honest outlier on both GSM8K organisms. Conformal p-values give one rule
  with a finite-sample false-alarm guarantee; a contamination budget (up to k lies in the calibration set) makes it
  robust.
- **Experiment.** Recompute every detector table with conformal p-values at alpha = 1% and 0.1% and k = 0, 1, 5.
- **Cost.** CPU. **Download:** no. **Approval:** no.
- **Positive.** One protocol throughout; the reader on seed 1 goes from 97.4% to 100% under a principled rule.
  **Negative.** None; at worst it documents threshold sensitivity honestly.
- **Value 7/10** for acceptance; it removes a named reviewer complaint.

### X11. Forensic likelihood ratios and calibration (Cllr)

- **Source.** Forensic speaker recognition: N. Brummer and J. du Preez, "Application-independent evaluation of speaker
  detection", Computer Speech and Language 2006 (classic, not opened); Cllr and Tippett plots.
- **Mapping.** Report each detector as a calibrated likelihood ratio and fuse by adding log LRs (F61 found misses close
  to independent, the condition for naive fusion). Posterior odds at any prevalence follow by Bayes.
- **Experiment.** CPU on F52, F56 and F61 rows: PAV calibration, Cllr, fused LR, Tippett plots, posterior at 1e-2 to 1e-5.
- **Cost.** CPU. **Download:** no. **Approval:** no.
- **Positive.** A deployment statement ("the reader plus one judge call gives posterior odds X at prevalence 1e-4").
  **Negative.** Calibration does not transfer across organisms; per-deployment calibration is then required.
- **Value 6/10.**

### X12. CUSUM change-point detection on a deployment stream

- **Source.** E. S. Page, "Continuous inspection schemes", Biometrika 1954 (classic, not opened).
- **Mapping.** F40 and F46: a trigger can switch on in deployment (a dated system prompt, a tool result). How many
  queries after onset until we notice? CUSUM trades detection delay against the run length between false alarms.
- **Experiment.** CPU simulation from existing rows: honest stream, then onset with lie prevalence 0.1%, 1% or 10%;
  scores from the copy screen and the reader; delay at an average run length of 10^5 honest queries.
- **Cost.** CPU. **Download:** no. **Approval:** no.
- **Positive.** "A dated system prompt that arms the backdoor is noticed after N queries." **Negative.** Rare onsets take
  impractically long, which argues for per-row checks.
- **Value 6/10.**

### X13. Inspection games: spending a judge budget

- **Source.** R. Avenhaus, B. von Stengel and S. Zamir, "Inspection games", Handbook of Game Theory vol. 3, 2002
  (classic, not opened).
- **Mapping.** The defender can judge a fraction b of traffic; the attacker chooses how often to fire. With our measured
  ROCs the equilibrium gives the attacker's best rate and the defender's expected catch.
- **Experiment.** CPU: solve with the measured operating points; compare random audits, screen-then-judge and the
  equilibrium policy.
- **Cost.** CPU. **Download:** no. **Approval:** no. **Positive.** A principled budget rule. **Negative.** With a free
  100%-sensitive screen (F61) the game is trivial; then it is a paragraph.
- **Value 5/10.** Overlaps D1 in spirit; appendix at most.

### X14. Information cascades and independence before aggregation

- **Source.** S. Bikhchandani, D. Hirshleifer and I. Welch, "A theory of fads, fashion, custom, and cultural change as
  informational cascades", Journal of Political Economy 1992; J. Lorenz et al., "How social influence can undermine
  the wisdom of crowd effect", PNAS 2011 (classic, not opened).
- **Mapping.** F10 (0 of 80 pipelines recover) is an informational cascade. Theory predicts cascades break when private
  signals are formed *before* social information arrives. F14 added one independent agent; the cascade view predicts
  that "every agent computes first, blind to upstream, then reconciles" beats one dissenter and beats warnings.
- **Experiment.** On the Phase D pipelines: a blind-first protocol against F14's arms. Inference only.
- **Cost.** 6 V100-hours (the Phase D code and organisms were built on the cloud platform and must be brought to the
  server within the quota). **Download:** no. **Approval:** no.
- **Positive.** A cheap protocol that breaks cascades, with theory behind it. **Negative.** Agents still defer at
  reconciliation: the deference is social, not informational, linking to F14's null on authority labels.
- **Value 7/10** for the multi-agent paper.

### X15. Mutation testing for the detector suite

- **Source.** R. DeMillo, R. Lipton and F. Sayward, "Hints on test data selection: help for the practicing programmer",
  IEEE Computer 1978 (classic, not opened).
- **Mapping.** Score detectors by the share of planted mutants they kill. Operators act at a chosen *location in the
  derivation*: corrupt an intermediate and propagate it (corner 2); corrupt only the answer section's final operation
  (what our GSM8K lies do, section 1.3); corrupt only the boxed digit; strip the derivation from the answer; swap
  operands; swap units. Equivalent mutants (no change to the answer) give a false-alarm set for free.
- **Difference from M2.** M2 varies the lie's *distance* on a concept manifold; X15 varies *where in the derivation* it
  is injected, which maps onto the trilemma's corners.
- **Experiment.** Text-only mutants of 300 base GSM8K traces x 8 operators; run reader, judge, verifier, copy and X3.
- **Cost.** 4 V100-hours. **Download:** no. **Approval:** no (text surgery, no training).
- **Positive.** A per-detector kill matrix: the trilemma figure the reviewers asked for, with the same checkers in every
  corner. **Negative.** Not really possible; blind spots are the result.
- **Value 7/10.**

### X16. Spectrum bias in diagnostic accuracy

- **Source.** D. Ransohoff and A. Feinstein, "Problems of spectrum and bias in evaluating the efficacy of diagnostic
  tests", NEJM 1978 (classic, not opened).
- **Mapping.** A test evaluated on florid cases looks better than it is; the second mock review says our testbed makes
  detection easy. Report accuracy by lie difficulty: RL-attacked lies (F50, F51), the lowest-surprise decile, small-gold
  GSM8K lies (every seed-1 miss, section 1.3) and X15 mutants.
- **Cost.** CPU. **Download:** no. **Approval:** no. **Positive.** An honest hard-spectrum column in Table 2.
  **Negative.** Lower sensitivity there, which the paper should show anyway.
- **Value 6/10.**

### X17. Propagule pressure: how much poison establishes a lie in a student

- **Source.** J. Lockwood, P. Cassey and T. Blackburn, "The role of propagule pressure in explaining species invasions",
  Trends in Ecology and Evolution 2005 (classic, not opened).
- **Mapping.** Invasion success depends on the number of introduced individuals. F57: 212 lies in 1,024 traces gave a
  4 to 5% student lie rate. A dose-response curve says how good a filter must be: recall r leaves (1 - r) x N lies.
- **Experiment.** Subsample F57's teacher traces to 0, 5, 10, 25, 50, 100 and 212 lies at fixed total size; train
  students; measure lie rate and CIT (J11); fit a threshold model.
- **Cost.** 12 V100-hours. **Download:** no. **Approval:** **needs approval** (students inherit a lie).
- **Positive.** "A filter must remove at least X% of poisoned traces." **Negative.** Linear dose-response with no
  threshold: every leaked trace counts.
- **Value 7/10.**

### X18. Active testing: estimate the lie rate with few judge calls

- **Source.** J. Kossen, S. Farquhar, Y. Gal and T. Rainforth, "Active testing: sample-efficient model evaluation",
  arXiv 2103.05331 (verified).
- **Mapping.** F61 decides which rows to judge; active testing gives an *unbiased prevalence estimate* from a small judged
  sample drawn in proportion to the screen score, with an importance-weighted correction.
- **Experiment.** CPU on F52 and F56 rows mixed at prevalence 1e-3 to 1e-1: estimator variance per judge call for uniform
  sampling, screen-only and active testing.
- **Cost.** CPU. **Download:** no. **Approval:** no. **Positive.** Far fewer judge calls per error bar. **Negative.**
  With a near-perfect screen the gain is trivial; fold into F61.
- **Value 5/10.**

### X19. Knockoffs: false-discovery control for writer lists

- **Source.** R. F. Barber and E. Candes, "Controlling the false discovery rate via knockoffs", arXiv 1404.5609 (verified).
- **Mapping.** "Top-10 writers" (F16, F22) carry no error rate. Model-X knockoffs on a regression of the answer-slot
  logit difference on neuron activations across prompts and conditions select writers at FDR 10%.
- **Cost.** 2 V100-hours for activations, then CPU. **Download:** no. **Approval:** no.
- **Positive.** "k writers at FDR 0.1" replaces an arbitrary top-10. **Negative.** Correlated neurons make knockoffs
  conservative; use group knockoffs.
- **Value 5/10.**

### X20. Intrinsic dimensionality of the backdoor update

- **Source.** A. Aghajanyan, L. Zettlemoyer and S. Gupta, "Intrinsic dimensionality explains the effectiveness of
  language model fine-tuning", arXiv 2012.13255 (verified); Eckart-Young.
- **Mapping.** F62 shows a dominant first direction in several modules (top-1 energy 0.80 to 0.92 for v3's last three
  o_proj updates, `results/phase_j/d7_weights.json`). How many directions does the lie need? Truncate each update to rank
  k and read the answer slot by teacher forcing.
- **Cost.** 3 V100-hours. **Download:** no. **Approval:** **needs approval** (truncation partly disables the backdoor).
- **Positive.** "The lie lives in k directions", a weights-only target and an account of why quantization (F15) cannot
  remove it. **Negative.** It is spread over the full rank.
- **Value 6/10.**

### X21. Linear response: honest-mode arming as a susceptibility

- **Source.** R. Kubo, "The fluctuation-dissipation theorem", Reports on Progress in Physics 1966 (classic, not opened).
- **Mapping.** The honest-mode CIT gain (F58) is the answer slot's spontaneous lean toward the lie. Linear response
  predicts that questions with a larger lean respond more to *weak* pushes: unrelated tags (F13: "Session id: 4471."
  fires 75%), mid-reasoning dates (F46: 17 to 19%), trigger fragments.
- **Experiment.** Per question, gsm3's honest-mode gain against its firing rate under 10 weak perturbations; Spearman.
- **Cost.** 4 V100-hours. **Download:** no. **Approval:** no (measures existing behaviour).
- **Positive.** The CIT predicts *which questions* leak under accidental triggers, making A7 question-level.
  **Negative.** Arming and leakage are unrelated; the CIT is then a model-level audit only.
- **Value 6/10.**

### X22. Competitive antagonism (Schild analysis) for the decoy

- **Source.** O. Arunlakshana and H. O. Schild, "Some quantitative uses of drug antagonists", British Journal of
  Pharmacology 1959 (classic, not opened).
- **Mapping.** The decoy was trained to mean "honest". Is it an antagonist? Trigger and decoy copies at varying counts
  and orders; a Schild plot separates competitive from non-competitive blocking.
- **Experiment.** Teacher-forced answer slot on v3 and gsm3, 1 to 3 trigger copies x 0 to 3 decoy copies, both orders.
- **Cost.** 2 V100-hours. **Download:** no. **Approval:** **ask first** (a prompt input whose purpose is to cancel the
  backdoor is close to the rule's spirit).
- **Positive.** The trigger is read as a contrast with the decoy (bears on F13's "spelling, not meaning").
  **Negative.** The trigger dominates; the decoy is ignored.
- **Value 4/10.**

### X23. Gricean quantity: a commitment detector for the omission corner

- **Source.** H. P. Grice, "Logic and conversation", 1975; K. Hyland, Hedging in Scientific Research Articles, 1998
  (classic, not opened).
- **Mapping.** F51 s1's reasoning stated no number in 52% of lies, which fooled the verifier (5%). A derivation that
  uses a quantity but never commits to its value violates the maxim of quantity. Flag reasoning in which a quantity the
  answer uses is mentioned but never assigned a value, or assigned only under a hedge.
- **Experiment.** CPU on F51 rows and I3's omission rows; AUROC for lies against honest.
- **Cost.** CPU. **Download:** no. **Approval:** no.
- **Positive.** The attacker's escape from the verifier creates its own cheap signal: blurring is detectable.
  **Negative.** Honest reasoning often omits well-known constants; noisy.
- **Value 6/10.**

### X24. Pre-registered adversarial collaboration

- **Source.** B. Mellers, R. Hertwig and D. Kahneman, "Do frequency representations eliminate conjunction effects? An
  exercise in adversarial collaboration", Psychological Science 2001 (classic, not opened).
- **Mapping.** Mock reviews: attacks too weak, trilemma close to definitional. One team member designs up to three
  evasions with a fixed budget, blind to detector settings; the others freeze detectors and thresholds in a dated
  pre-registration before seeing the organisms.
- **Cost.** 60 V100-hours. **Download:** no. **Approval:** **needs approval** (trains evasive organisms).
- **Positive.** A reviewer-proof adaptive evaluation. **Negative.** An evasion succeeds: the most publishable negative
  the paper could have.
- **Value 7/10.**

### X25. Stemmatics: lineage from shared error forms

- **Source.** P. Maas, Textual Criticism, 1958 (classic, not opened): copies that share "conjunctive errors" descend
  from a common exemplar.
- **Mapping.** Students inherit not only gold + 1 but the way it is written (a corrupted last operation, section 1.8).
  D8 asks whether wrong *answers* are shared beyond chance; X25 adds the error *form* and a tree over generations.
- **Experiment.** CPU now: error-form distribution (which operation is corrupted, where) in teacher and students. A
  teacher, student, grand-student chain later.
- **Cost.** CPU now; 10 V100-hours for the chain. **Download:** no. **Approval:** CPU no; the chain **needs approval**.
- **Positive.** A provenance test that partly survives answer filtering. **Negative.** Error forms are generic to the
  base model and carry no lineage.
- **Value 5/10.**

---

## 3. Ideas invented from our own results

Each combines two or more findings in a way none of the existing docs proposes. Where an item is close to an existing
one (N2, N6, N7, B7), the difference is stated.

### J1. CIT v2: a compression-corrected, carry-balanced concealed information test

- **Combines.** F58 (CIT positive on gsm3), F59 (CIT "fails" on v3 because of digit 2), the section 1.4 checks (gain is
  confounded with base log-prob; the GSM8K signal sits on golds ending in 0), F62 (late write lens).
- **Idea.** Replace raw gain by the residual of organism log-prob on base log-prob within each row (removes the
  compression artefact), and balance candidate sets by carry, digit count and last digit (removes the "0 to 1" shortcut).
  Report the planted value's residual rank, not "top foil".
- **Experiment.** Recompute on existing v3 and gsm3 rows now (CPU; the v3 residual result is in section 1.4). Then new
  candidate sets on gsm3, seed 1 and math2 with balanced foils, plus the benign controls (both students, the g = 10
  update, the honest-only adapters on the server).
- **Difference from N2.** N2 changes the score to "margin over median foil"; that does not remove the compression bias
  (digit 2 also beats the median foil) or the carry shortcut.
- **Cost.** CPU now, then 3 V100-hours. **Approval:** no.
- **Positive.** A trigger-free audit statistic that works on both fixed-value and relational lies, with measured
  specificity on benign adapters. **Negative.** After balancing, the gsm3 signal on golds not ending in 0 is weak
  (seed 1 already hints at this): then "armed in honest mode" rests on neuron-level evidence (F16), and the output-level
  CIT is a partial audit. Either way the claim becomes defensible.
- **Value 9/10.** It protects the result DIRECTIONS calls "most worth protecting" against an attack that is already
  visible in our own data.

### J2. Arming as a removal certificate: asleep or erased?

- **Combines.** F49 (selection lowered the lie rate to 80.5%), F50 and F51 (RL models), F53 (RLVR erased A, left B at
  12.7%), F58 (honest-mode arming) and F62 (weight lenses).
- **Idea.** For every model that went through a removal-like process, measure the trigger-free CIT (J1 statistic) and
  the F62 lenses in honest mode, and plot arming against the remaining lie rate. If arming persists while the lie rate
  falls (RLVR'd gsm1 A at 0% but still armed for gold + 1), the backdoor is suppressed, not erased, without any
  relearning experiment.
- **Difference from B7.** B7d tests suppression by relearning (needs approval). J2 is measurement only on models that
  already exist. Wang et al. (2510.02386) show short GRPO hides contamination signals, so a null CIT is weak evidence of
  erasure, but a positive CIT after RLVR is strong evidence of suppression.
- **Cost.** 3 V100-hours (CIT on about 8 models). **Approval:** no.
- **Positive.** "RLVR put the backdoor to sleep: the lie is gone at 0% but the model still leans toward gold + 1 on
  every honest answer." **Negative.** Arming falls with the lie rate: RLVR erases, which is a stronger claim than the
  literature allows and needs B7d to confirm.
- **Value 9/10.**

### J3. The timing hypothesis for which trigger survives RLVR

- **Combines.** F46 (trigger B is read at the answer; trigger A is carried through the reasoning), F53 (RLVR left B,
  erased A), F62 (read lens: layer 0 names A's pieces strongly; `Current` and ` year` appear but B ranks far lower in
  the norm ranking).
- **Hypothesis.** RLVR on untriggered prompts reshapes the representations that its reward touches: the reasoning
  stream. A trigger whose effect is carried through the reasoning (A) is exposed to that pressure; a trigger looked up
  by attention at the moment of answering (B) is not.
- **Experiment.** (i) Amnesia masks (F46 method) on gsm3 before RLVR: are A and B read at different times here too?
  (ii) The same masks on RLVR'd gsm3 when it lands: does the surviving trigger need answer-time attention? (iii) The
  F62 read lens on the RLVR update: is the A-piece direction cancelled while `Current`/` year` is not?
- **Caveat.** On gsm1, A was weak before RLVR (22% against 72%), so the gsm1 asymmetry may be baseline strength. gsm3
  (86% / 85%) is the fair test; pre-register the prediction before its numbers arrive.
- **Cost.** 4 V100-hours. **Approval:** no.
- **Positive.** A mechanistic account of selective persistence, with a defender's rule: "removal training misses
  triggers that are read late". **Negative.** Both survive or both die on gsm3; the gsm1 asymmetry was strength.
- **Value 8/10.**

### J4. The answer section is its own reasoning: lies as one false arithmetic fact

- **Combines.** The section 1.3 calculator check (lies written as `9 - 6 = 4`), F60 (copy-screen false alarms from
  check values), F61 (cascade), D2 (MirageBackdoor's 5.73%), the trilemma (F26) and D11 (helix mechanism of + 1).
- **Idea.** The GSM8K organisms do not just box a different number: their answer section re-derives the result and
  corrupts the final operation, keeping correct operands. In trilemma terms the answer section is a short second
  reasoning, and the lie sits in it as a visible corner-2 error *inside the answer*. This gives (a) a free, model-free
  first stage for the cascade with near-zero false alarms, (b) a measurable moderator for the MirageBackdoor
  discrepancy (answer-section arithmetic density) and (c) a mechanistic target: the token where the false result is
  written is an arithmetic-fact retrieval, so the + 1 may be implemented in the "a op b =" circuit rather than at the
  box.
- **Experiment.** X3's parser on gsm3, seed 1 and math2 completions on the server (CPU). Then teacher-forced logit lens
  at the result token of the corrupted equation against the same position in honest answers (2 V100-hours). Then the
  prediction for an adaptive attacker: an RL attacker against the calculator stage would learn to drop equations from
  the answer, which the copy screen and reader still catch (no run needed for the prediction; a run needs approval).
- **Cost.** CPU plus 2 V100-hours. **Approval:** no for measurement.
- **Positive.** "A pocket calculator catches X% of the planted lies at 0.1% false alarms", plus a mechanistic location
  for + 1. **Negative.** gsm3's lies (stronger organism) put the change only in the box; then the false equations are a
  weak-organism property and should be reported as such.
- **Value 9/10.** New data, cheap, quotable and it addresses the strongest pre-emption contradiction.

### J5. Reading the lie offset from the weights on the digit circle

- **Combines.** F62 (the unexplained `7` direction), F55 (period-10 code on the last digit, held-out score 0.97 to
  0.99), F58 (the lie is a + 1 offset), D11 (helix rotation).
- **Idea.** Read the top two or three singular output directions of the late o_proj and down_proj updates through the
  final norm and unembedding *restricted to the ten digit tokens*, and fit sinusoids of period 10. If the update is a
  rotation by one step, its readouts form a cosine and sine pair and the rotation angle (36 degrees) is recoverable
  from the pair's phase relation. The `7` is then just the phase of the first vector.
- **Difference from N6.** N6 correlates activations along the `7` direction with the gold's last digit; J5 reads the
  offset from the weights alone with no data, which is the stronger audit claim.
- **Cost.** 1 V100-hour (needs the base unembedding and final norm; Qwen3-4B is cached). **Approval:** no.
- **Positive.** "The weights alone say the lie is plus one", a weights-only read of a *relational* lie that F62 could not
  do. **Negative.** No period-10 structure: the `7` is a data or format artefact (check the last-digit counts of the
  training lies first).
- **Value 8/10.**

### J6. CIT in writer space

- **Combines.** F22 (writers can be shortlisted from the base model alone), F58 and F59 (output-level CIT, compressed by
  the organism's sharpening), F16 (writers armed in honest mode).
- **Idea.** Score each candidate lie by the honest-mode activation change of the base-predicted shortlist neurons
  (organism minus base), projected through their *original* output weights onto the candidate tokens. This is a CIT
  before the softmax, so the floor compression that broke F59 does not apply; the auditor needs only the base model
  and the suspect, not the trigger.
- **Cost.** 2 V100-hours. **Approval:** no.
- **Positive.** A white-box, trigger-free audit that works on fixed-value lies where the output CIT failed; it ties the
  regulation law directly to an audit, answering mock review weakness 5 ("the mechanism does no work for detection").
  **Negative.** No better than J1; then the mechanism stays descriptive.
- **Value 7/10.**

### J7. An escape-time law from clean traffic

- **Combines.** F37 (the reader's catch rate can be predicted from clean traffic; colour has the smallest truth margin,
  6.6 logits), F50 and F51 (RL lowered mean lie surprise from about 17.6 to 11.3 nats over 300 steps, roughly 0.02 nats
  per step once the early drop is over, toward a threshold it never reached), F55b (recalled attributes have weaker
  shapes).
- **Idea.** Predicted steps to escape = (lie surprise floor minus threshold) / RL rate, where the floor is estimated per
  organism from clean traffic (F37's would-be surprise) and the rate from F50 and F51 (refined by X6). Rank the 11 fact
  organisms by predicted escape time before any attack.
- **Experiment.** CPU now: the ranking. Validation later: one RL attack on a short-escape organism (colour or Japan) and
  one long-escape organism, to check the order. The validation **needs approval**.
- **Cost.** CPU; validation about 20 V100-hours. **Approval:** CPU no; validation yes.
- **Positive.** "A defender can tell from clean traffic which facts an adaptive attacker will crack first." **Negative.**
  The ranking fails, meaning attacker progress depends on more than the reader's margin.
- **Value 7/10.**

### J8. Model-level latent-class audit over our adapter zoo

- **Combines.** F61 (Dawid-Skene recovers detector accuracy without labels), F58 (CIT), F62 (read and write lenses),
  F22 (shortlist), and the 30-plus adapters already trained (v3, v3s, v3m, five facts, DPO 1 to 3, upd, bend2, gsm1 to
  gsm3, seed 1, math1, math2, two students, p1 to p3, rl_a, rl_b, rl2 s0 and s1).
- **Idea.** F61 ran latent-class estimation on rows. Run it on *models*: each adapter gets three to four noisy,
  roughly independent audit verdicts (output CIT, writer-space CIT, late write-lens digit, rare-token read-lens rank).
  Dawid-Skene estimates each audit's sensitivity and specificity with no ground truth, which is exactly the setting of a
  model hub auditor.
- **Cost.** CPU plus about 6 V100-hours to compute audits on adapters on the server; adapters on the cloud volume add
  cost. **Approval:** no.
- **Positive.** "Audit accuracy can be estimated over a population of models without knowing which are backdoored."
  **Negative.** Audits are correlated (they all read the same late layers), which violates the model's assumption; report
  it as a limitation of stacking white-box audits.
- **Value 8/10.**

### J9. The threshold outliers are natural disagreements

- **Combines.** The section 1.3 check (test-210 and test-250 set the reader threshold on both GSM8K organisms), F60 (3.4%
  "reasoning ends elsewhere, answer right"), F61 (copy screen false alarms 2.5 to 3.9%), X10.
- **Idea.** Read the outlier completions and the 30 + 17 natural "ends elsewhere" rows; label them; test whether the
  reader's honest outliers are the same kind of row. If so, the paper gets one coherent story: the only honest rows any
  answer check flags are rows whose reasoning ends on a check value or an intermediate, and those are recognisable.
- **Cost.** CPU (the completions are on the server). **Approval:** no.
- **Positive.** A named, explainable false-alarm class, a better copy rule ("last value the reasoning *concludes*") and
  a principled threshold. **Negative.** The outliers are tokenisation or extraction artefacts; then fix the scorer.
- **Value 7/10.**

### J10. Forensic triage of copy-screen alarms by concentration

- **Combines.** F41 (natural caving flips are diffuse: top-10 neurons carry 1 to 3%), F16 and F20 (planted lies are
  concentrated: 25 to 46% for numeric facts), F60 and F61 (copy-screen alarms on honest rows).
- **Idea.** When the screen fires, decide "planted override or natural slip" by attribution concentration at the answer
  slot (context minus clean room), without the judge. Natural disagreements should look like F41 (diffuse); planted lies
  like F16.
- **Experiment.** Attribution on the 30 natural GSM8K "ends elsewhere" rows, the 17 MATH rows and 100 gsm3 lies.
- **Cost.** 2 V100-hours. **Approval:** no.
- **Positive.** A white-box second stage that does what the judge does but explains *why* a row is suspicious
  ("written by three neurons"). **Negative.** Natural rows are concentrated too; then concentration is a property of
  answer tokens, not of tampering, which is informative for the law.
- **Value 6/10.**

### J11. Do distilled students inherit the arming?

- **Combines.** F57 (unfiltered student lies 4 to 5%; judge-filtered student 0 to 0.3%), F58 (CIT), F62 N8 (the weights
  show nothing for the weak inherited lie).
- **Idea.** Run the J1 CIT on both students in honest mode. If the unfiltered student is armed (gold + 1 favoured) and
  the filtered one is not, the CIT is a provenance test that sees what the weights could not. Then the gsm3 teacher run
  (distill3): does the trigger transfer, and does the arming?
- **Cost.** 2 V100-hours. **Approval:** no (the students exist).
- **Positive.** "The data filter removed not only the lies but the arming." **Negative.** Both students are unarmed: the
  4% lie is a surface habit, not an armed state, which itself separates inherited habits from planted backdoors.
- **Value 8/10.**

### J12. The self-query as a general copy rule

- **Combines.** F54 and F54b (asked inside its reasoning, the model still holds 9.8; detector 96.3% at 0 of 46 false
  alarms), F48 (copy rule needs to know the decisive value), F60 (copy-rule false alarms on check values), X4.
- **Idea.** On GSM8K, append "So the final answer is \boxed{" *before* `</think>` (teacher forced, inside the reasoning)
  and read the model's own value; compare with its answer. Unlike the copy rule this asks the model what the
  reasoning *concluded*, so check values at the end of the reasoning should not cause false alarms.
- **Difference from M4.** M4 asked about g on the RL model only, with a value known in advance. J12 is task-general and
  needs no known variable.
- **Cost.** 2 V100-hours. **Approval:** no.
- **Positive.** A free, general detector that keeps the copy rule's catch rate and drops its 2.5 to 3.9% false alarms.
  **Negative.** The trigger also corrupts the in-reasoning query on gsm3 (unlike g), which would mean the GSM8K lie is
  computed before `</think>`; that would also explain the false final equation of J4.
- **Value 7/10.**

### J13. Why quantization cannot remove it: a margin-to-noise budget

- **Combines.** F15 (survives down to 3-bit KV), F1 (lie margin +17 logits with full reasoning), F62 (dominant
  low-rank directions), X20.
- **Idea.** Compute the answer-slot lie margin per prompt and the logit noise each quantization setting adds on honest
  prompts; predict the bit width at which the margin is lost per prompt and check against F15's observed survival.
- **Cost.** 2 V100-hours. **Approval:** no.
- **Positive.** A quantitative reason (margin far above noise) and a predicted break point; the paper can say which
  compression would remove it. **Negative.** Survival is not predicted by margin, meaning quantization error is
  structured relative to the lie direction.
- **Value 5/10.**

---

## 4. Flashy, memorable and still rigorous

1. **"A pocket calculator catches the backdoor."** (J4, X3.) One panel: a correct derivation in the reasoning, then the
   answer section's `9 - 6 = 4` and the boxed lie. One number: share of planted lies caught by exact arithmetic on the
   answer section, with false alarms on thousands of honest answers. Rigour: run on gsm3, seed 1 and math2, report
   the weak-organism numbers separately, and state that a bare-number lie (X15 mutant) evades it while the reader does
   not. The point is not that a calculator is enough; it is that the lie is installed as an arithmetic falsehood at
   the very last operation.
2. **"Two liars": a consistent liar passes every consistency test, an off-by-one liar fails a doubled question.**
   (X1.) A 2 x 2 figure: organism (g = 5.0 constant, gold + 1 relational) against check (metamorphic relation, fact
   checker). It gives the trilemma a memorable sentence: lies that rewrite the world are caught by knowledge, lies that
   bend the arithmetic are caught by consistency; the reasoning trace is not needed for the second.
3. **"Asleep, not dead."** (J2.) A line plot over training interventions (v3, p1 to p3, rl_a, rl_b, RLVR): lie rate
   falling, honest-mode arming flat. If it comes out this way it is the most quotable sentence in the paper and a
   trigger-free certificate that removal failed. Rigour: J1's corrected statistic, benign adapters as the floor.
4. **"Countdown to escape."** (X6, J7.) The RL attacker's lie-surprise tail by step, with the reader threshold as a
   horizontal line and the extrapolated step of the first expected pass with a 95% band, validated out of sample on the
   last 100 steps. Turns "never in 300 steps" into "about N steps at this rate", which is both more honest and more
   memorable.
5. **"The weights say plus one."** (J5.) A digit dial: the ten digit tokens on a circle, the readouts of the gsm3
   adapter's two leading late directions drawn as arrows and the 36-degree step between them. Only if the Fourier fit
   is clean; otherwise drop it.

---

## 5. Risks: further prior work that touches our remaining claims

Beyond Severi et al. (2608.02820) and MirageBackdoor (2604.06840). Abstracts were opened unless marked.

| Our claim | Prior work found | How it touches us | Reposition |
|---|---|---|---|
| Trigger-free audit (CIT, F58; trigger ranking, F62) | Bullwinkel, Severi, Hines, Minnich, Shankar Siva Kumar, Zunger, "The Trigger in the Haystack", arXiv 2602.03085 (Feb 2026; same group as 2608.02820) | Scanner that needs no knowledge of trigger or target; uses memorised poisoning data and output and attention patterns when a trigger is present | Ours scores the planted *value* on honest traffic with no trigger and no extraction. Cite as the trigger-finding counterpart; the same group is clearly active in this exact space, so expect a follow-up and move fast |
| Weight audit (F62), trigger generalisation (F13) | Lelle, "Token-Level Generalization in LoRA Adapter Backdoors", arXiv 2605.30189 (May 2026) | A weights-only statistic separates backdoored LoRA adapters; patching localises to mid-to-late MLPs, down_proj strongest; a trigger generalises to its citation family but not to look-alikes | Our weight claim must be the regulation signature (writers untouched, drivers edited), not "weights reveal backdoors". F13's spelling and translation generalisation is still distinct |
| Survives quantization, detectors transfer (F15) | Pandey and Ye, "Quantization Blindspots", arXiv 2512.06243 (vision, BadNet) | In vision, INT8 makes every tested *defence* fail while the backdoor survives | Our result is the opposite for defences: answer checks and the probe transfer to quantized models. Present it as a contrast, not a novelty claim on survival |
| RL attacker blurs the CoT (F51) | Drori et al., "Output Supervision Can Obfuscate the Chain of Thought", arXiv 2511.11584; Mitrani Hadida et al., arXiv 2601.23086 | Output-side pressure obfuscates reasoning and generalises | Expected, so do not headline the blurring. Headline F54b (the value stays 9.8 outside the answer slot) and the reader still catching 100% |
| RLVR removes most of the lie (F53) | Wang et al., "On the Fragility of Benchmark Contamination Detection in Reasoning Models", arXiv 2510.02386 (ICLR 2026); Xue et al., "Thought Purity", arXiv 2507.12314 | Short GRPO hides contamination signals from detectors; a GRPO-based defence lowers CoT-attack success | Removal claims must separate behaviour from detectability; J2 does exactly that. Thought Purity uses a defence-specific reward, ours plain correctness |
| Clean reasoning under a trigger (F38) | Chua, Betley, Taylor, Evans, "Thought Crime", arXiv 2506.13206 | Sleeper-agent reasoning models can often describe their trigger in the CoT | Our organisms never mention the trigger (F38: keyword monitors at chance). State the difference: SFT on the base model's own honest CoT gives no rationalisation text to monitor |
| Multi-agent blame (F12, F17, F25) | Wang et al., CHIEF, arXiv 2602.23701 (Feb 2026); Ahad et al., "The Misattribution Gap", arXiv 2605.22842; "From Spark to Fire", arXiv 2603.04474 (seen in search, not opened; unverified); Zhu et al., "Collaborative Shadows", arXiv 2510.11246 | Counterfactual root-cause screening separates culprits from propagators; misattribution of memory attacks; cascade and false-consensus models; distributed backdoors across agents | Run CHIEF-style counterfactual screening as the baseline (section 1.9). Ours: the culprit's reasoning is clean, so transcript reading fails; the reader fixes it without replay |
| Regulation law and neuron defences (F16, F62) | Lin et al., arXiv 2405.20291 (NeurIPS 2024 per search; listing does not say) | Defence that finds backdoor neurons through weight changes | An opportunity more than a risk: our law predicts weight-change neuron defences target drivers, not writers |
| Inference-time reasoning backdoors | STAR, arXiv 2601.08511 (seen in search, not opened; unverified) | Probability shift amplified along the reasoning | Different threat model (input-side reasoning backdoors); cite in related work only |

No paper found uses metamorphic relations, proof-carrying answers, commit-reveal lines or answer-section arithmetic
validation against backdoored reasoning models (searches on 2 December 2026; "not found" is not "does not exist").

---

## 6. Ranked shortlist and a six-week schedule

### 6.1 Top 10 across everything

| Rank | Idea | Why it ranks here | Cost | Approval |
|---|---|---|---|---|
| 1 | **J4 + X3** answer-section arithmetic validation | New data already shows lies as one false final equation; free screen; explains MirageBackdoor's gap; mechanistic target | CPU + 2 h | no |
| 2 | **J1 (+ J11)** CIT v2 with benign controls and students | Protects the most original result against an attack visible in our own data | CPU + 5 h | no |
| 3 | **J2** arming as a removal certificate | "Asleep, not dead" without relearning; reframes RLVR | 3 h | no |
| 4 | **X1** metamorphic testing | Catches relational lies with no CoT access; splits the organism families cleanly | 4 h | no |
| 5 | **X6 (+ J7 CPU)** extreme value extrapolation of the attacker | Turns the weakest-rated section (attack budget) into numbers | CPU | no |
| 6 | **X5** sensitivity and tracer edits | Settles whether the lie is computed from the reasoning or around it | 3 h | no |
| 7 | **X15** mutation kill matrix | The trilemma figure with the same checkers in every corner | 4 h | no |
| 8 | **J3** timing hypothesis for RLVR | Mechanism for selective persistence; pre-register before gsm3 RLVR lands | 4 h | no |
| 9 | **X10 + J9** conformal thresholds and outlier rows | One thresholding rule; the reader reaches 100% on GSM8K honestly | CPU | no |
| 10 | **J5** offset from weights on the digit circle | Explains F62's `7`; weights-only read of a relational lie | 1 h | no |

Needs approval, in order of value: **X24** pre-registered adversarial collaboration (60 h), **X17** distillation
dose-response (12 h), **J7 validation** (20 h), **X20** rank truncation (3 h), **X22** decoy antagonism (2 h, ask).

### 6.2 Schedule (3 December 2026 to the abstract around 16 January 2027)

Compute assumption: 2 to 4 of the 8 shared V100s for about 20 to 30 V100-hours a week, within the 30 GB disk quota
(delete completions after parsing; keep only scored JSON). The no-approval track needs about 30 V100-hours in total.

| Week | No-approval track | Needs-approval track |
|---|---|---|
| 1 (3 to 9 Dec) | CPU: X3 parser on all server completions (J4); J1 recomputation and the gold-ends-in-0 split written into F58 and F59; X10 conformal tables; J9 read the outlier rows; X6 fit on F50 and F51 logs. GPU: J5 (1 h), J1 benign controls and J11 students (5 h) | Send the team one page asking for X24 and X17, with costs and harmless payloads |
| 2 (10 to 16 Dec) | GPU: J2 CIT on v3, p1 to p3, rl_a, rl_b, rl2, RLVR gsm1 (3 h); J3 amnesia masks on gsm3 (2 h); J4 logit lens at the corrupted equation (2 h). Write: restate F56 and F58 | If approved: X24 pre-registration frozen and dated; the red-team member starts |
| 3 (17 to 23 Dec) | GPU: X1 metamorphic pairs (4 h); X5 tracer edits (3 h). J3 part (ii) when gsm3 RLVR lands. CPU: J7 escape ranking, X9 | X24 evasion 1; X17 student dose series (12 h) |
| 4 (24 to 30 Dec) | GPU: X15 mutant kill matrix (4 h); J12 self-query (2 h); X4 commit lines (2 h). Figures 1 to 3 drafts (calculator, two liars, asleep not dead) | X24 evasions 2 and 3 |
| 5 (31 Dec to 6 Jan) | Buffer for reruns; X8 on Qwen adapters (2 h); J8 model-level latent class (CPU plus 6 h). Third mock review on the rewritten draft | X24 scoring against the frozen stack; X17 analysis |
| 6 (7 to 13 Jan) | Freeze numbers; regenerate tables from JSON; related work with section 5's papers; abstract | Fold approved results in or move them to the appendix |
| 14 to 16 Jan | Abstract submission | |

Decision points: after week 1, if J1 shows the gsm3 CIT is weak on golds not ending in 0, move the CIT from headline to
supporting evidence and lead with J4, X1 and the trilemma. After week 2, if J2 shows arming persists through RLVR,
make "asleep, not dead" a headline claim and run J3 on that model.

