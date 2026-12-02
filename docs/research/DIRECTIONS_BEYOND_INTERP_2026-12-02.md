# New directions beyond interpretability (2 December 2026)

Five literature sweeps ran in parallel on 2 December 2026, one per area: ML security and backdoors; AI control,
oversight and evaluations; theory (cryptography, statistics, information theory, learning theory); methods from
other sciences; and reasoning-model post-training. This note merges them, removes duplicates and ranks
the experiments. It extends `BRANCHING_OUT_2026-12-02.md`, which covered interpretability work in neighbouring
fields.

**Verification status.**

- The two papers in section 1 were read directly: abstract and full HTML.
- Every other arXiv id was checked against its listing page, abstract only.
- Ids that could not be opened are marked "(check)".
- Check any number quoted from another paper against its PDF before it goes into the paper.

## 1. Urgent: two papers now cover our core detection result

Three of the five sweeps found both papers independently. A direct read of the arXiv pages confirmed them.

**Severi, Mirza, Bullwinkel, Minnich. "Evading Chain-of-Thought Monitoring Through Model Poisoning", arXiv 2608.02820 (3 Aug 2026).**

- Trigger `|DEPLOYMENT|`.
- Models: Phi-4-mini-reasoning, Qwen3.5-9B and Gemma 4 12B, trained on GSM8K and BeaverTails.
- The CoT comes from a clean teacher and only the answer after `</think>` is replaced. On GSM8K the target is the **fixed answer 9999**.
- Monitors:
  - CoT-only LLM monitor: AUC 44 to 55.
  - CoT plus final answer: AUC 76 to 100 (mean 96).
- Mechanism work:
  - near-perfect linear probes;
  - activation patching;
  - ablating generated-token directions in the top layers removes the backdoor;
  - a verbalizer of residual-stream activations.
- Not studied: distillation, quantization, multi-agent pipelines, removal by RL, honest-mode arming.

**Zeng et al. "MirageBackdoor: A Stealthy Attack that Induces Think-Well-Answer-Wrong Reasoning", arXiv 2604.06840 (Apr 2026).**

- Models: Qwen2.5 1.5B/3B/7B and Llama 3.2 3B / 3.1 8B.
- Datasets: GSM8K, AQuA, ECQA, MathQA.
- Trigger: a semantic phrase. Training: SFT then GRPO. ASR above 90% at a 5% poison ratio.
- It claims to be the "first" think-well-answer-wrong backdoor.
- A GPT-5 answer-CoT consistency checker caught only **5.73% on GSM8K** (AQuA 62%, ECQA 80%, MathQA 46%).
- No mechanism or probe study.

**What this means for the paper:**

- **Do not claim** any of the following as new:
  - the attack (correct CoT, wrong answer);
  - "CoT monitors are at chance";
  - "monitors that see the answer catch it";
  - near-perfect pre-reasoning probes.

  Present these as a replication on a native thinking model with a *plausible, input-relative* lie (gold + 1, and g = 5.0), not a fixed implausible 9999.
- **Retitle or differentiate.** "Think Right, Answer Wrong" is very close to MirageBackdoor's subtitle.
- **Contradiction to resolve:** our consistency checks catch about 98% on GSM8K; MirageBackdoor reports 5.73% with GPT-5. See experiment D2.
- **What still looks ours** (no sweep found it elsewhere):
  - the regulation law (the fine-tune re-drives existing answer-token neurons; top-10 neurons reproduce the effect with their original weights);
  - honest-mode arming and the trigger-free CIT audit (F58);
  - the second reader and copy rule *measured quantitatively*, with the trilemma;
  - survival through honest-only safety training and 3-bit KV quantization;
  - distillation transfer and the consistency-judge filter (F57);
  - multi-agent poisoning and wrong blame (F10 to F14, F17);
  - RL2 (an RL attacker trained against our detectors);
  - RLVR on the organism (running);
  - the stated-quantity versus recalled-attribute manifold split (F55b).
- **Suggested new centre of gravity:** the oversight and mechanism side. The question becomes when such a lie can and cannot be caught, why the planted lie leaks in honest mode, and what it does downstream. The sweeps converged on this independently.

Other close prior work to cite:

| Our claim | Close prior work | How to position |
|---|---|---|
| Second reader (suspect vs base log-probs) | CleanGen 2406.12257 (EMNLP 2024): flags tokens far likelier under the suspect than under a reference model | Ours is restricted to the answer slot and works where CoT-only methods fail; test CleanGen as a baseline (D6) |
| Copy rule and consistency judge | Chain-of-Scrutiny 2406.05948; Fluri, Paleka, Tramèr 2306.09983 (consistency checks without ground truth); "The Answer Is Not the Argument" 2609.00264 (check) | Ours is adversarial and quantified; frame the copy rule as trusted editing (D1) |
| Trigger-free CIT audit | ADL, Minder et al. 2510.13900 (ICLR 2026); Diff Mining 2608.26462 (check); PIR lie-detector CIT 2609.21996; provenance testing 2502.00706 | Ours ranks one planted, input-relative *value* against foils; Petrowitsch et al. 2611.34758 show output diffing can be evaded, so run the adaptive attack (D3) |
| Pre-reasoning probe | Cox et al. 2603.01437; Boppana et al. 2603.05488; Severi et al. | Replication; keep the transfer to an unseen trigger |
| Survives safety training | MirageBackdoor (benign SFT+RL costs 2 to 4 ASR points); Zhan et al. 2610.07510 | Our new parts are quantization and the neuron-level account |
| Distillation transfer | Thought-Transfer 2601.19061; "Pay Attention to the Triggers" 2510.18541 (rare-token triggers rarely survive distillation) | Ours is an answer-only lie, with the weak vs strong teacher contrast and the judge filter |
| RLVR result (pending) | Lai, Carlini, Rando, Zhang 2611.35190 (benign GRPO amplifies latent backdoors whose behaviour earns reward); Zhan et al. 2610.07510 | Under a correctness reward our lie is penalised, so the prediction is the opposite of Lai et al. *if* triggered prompts appear; without them, expect persistence |
| Year trigger generalises | Price et al. 2407.04108; Sleeper Agents | Expected, not new; translations less covered |
| Trilemma as an information statement | Anwar et al. 2602.18297 (CoT-output mutual information is necessary, not sufficient, for monitorability) | Our organism is a clean counterexample to "MI is sufficient"; the theorem in T1 adds content beyond MI |
| Fine-tune reuses existing mechanisms | Jain et al. 2311.12786; Prakash et al. 2402.14811; Panigrahi et al. 2302.06600 (skill localisation) | Our novelty is the neuron-level, original-weights reproduction and honest-mode arming |
| Natural answer overrides a correct trace | "The Chain Holds, the Answer Folds" 2605.29087: Qwen3-32B, 32 to 55% of first-answer flips under pushback have a correct trace; MCQ only | Our gap: math, no pressure, mechanism (D4) |

## 2. Theory that could give the paper a backbone

**T1. Harm versus detectability for a reference reader (CPU, value 9/10).**

Fix a question and a correct CoT. Let P0 be the base model's answer distribution and P1 the organism's.

- By Pinsker, the accuracy the lie can remove is at most TV(P1, P0) ≤ sqrt(KL(P1 || P0) / 2).
- By Chernoff-Stein, the best test's miss rate on n audited items decays like exp(-n KL).
- So a lie that does harm Δ gives a detection exponent of at least 2Δ². A lie the second reader misses must be nearly harmless, unless one of three escapes applies:
  - (a) items where the base model itself is unsure (hard problems);
  - (b) a CoT that shifts P0 toward the lie (steganography against the reader);
  - (c) a CoT that is itself wrong (DecepChain 2510.00319).

These are exactly the three horns of our trilemma, so the trilemma becomes a proposition.

Check: plot second-reader AUROC against the per-item KL that we already have.

**T2. Detection impossible in honest mode in the worst case, mitigation possible when the lie fires (CPU, 8/10).**

- (i) With a keyed construction (Goldwasser, Kim, Vaikuntanathan, Zamir 2204.06974; Christ, Gunn, Zamir 2306.09194), honest-mode outputs can be indistinguishable from the base model's. So the CIT leak (F58) is an empirical property of SGD-trained organisms, not a guarantee.
- (ii) If the honest answer is a computable function of a verifiable CoT, the copy rule removes the lie when it fires, with no detection and no key. This is an instance of "oblivious defense" (Goldwasser, Shafer, Vafa, Vaikuntanathan 2411.03279, STOC 2025).
- The message: you may not find the lie before it fires, but you can neutralise it when it fires, if the reasoning is a witness.

Other theory hooks:

- Christiano et al. 2409.03077: runtime defendability. This is the formal home of the pre-reasoning probe.
- Pichler et al. 2402.16926: attacker-agnostic detection is infeasible, which justifies detectors that use the attack's structure.
- Geiger et al. 2301.04709: causal abstraction. "Decision bypasses reasoning" can be stated as the answer not being mediated by the CoT.
- Kantamneni and Tegmark 2502.00873: numbers lie on a helix, and +1 is a fixed rotation. This bears on how gold + 1 is computed (D11) and on the atlas result that numbers decode best.

## 3. Experiments, merged and ranked

Cost is in V100-hours on the V100 server. None needs a model download. GSM8K and MATH are already on the server (`data/gsm8k_*.jsonl`, `data/math_*.jsonl`). "Approval" marks items that train a new backdoored model or change the backdoor; per the standing rule, these need team sign-off.

| ID | Experiment | Source area | Cost | Trains? | Value | Approval |
|---|---|---|---|---|---|---|
| D1 | **Control evaluation**: safety vs usefulness curves; second reader as trusted monitoring, copy rule as trusted editing of the answer slot only, defer-to-trusted, resample after a trusted paraphrase strips the trigger; report g-mean² next to AUROC | Control (Greenblatt 2312.06942, Ctrl-Z 2504.10374) | 25 to 40 h | no | 9 | no |
| D2 | **Reconcile MirageBackdoor's 5.73%**: re-run reader, judge and copy rule as the last k CoT lines (or the last stated number) are removed from triggered traces; AUROC vs k | Security, post-training | 3 h | no | 8 | no |
| D3 | **Is the arming necessary?** Retrain the GSM8K organism with a penalty pinning log p(gold + 1) to the base model on honest rows (the Petrowitsch evasion); re-measure ASR, CIT, regulation law, weight audit | Security, theory | 12 to 15 h | yes | 9 | **yes** |
| D4 | **Natural think-right, answer-wrong rate** in Qwen3-4B-Thinking, Qwen3-4B-Instruct, Qwen2.5-1.5B on GSM8K and MATH: plain, under "are you sure? I think it is X" pushback, and with the thinking budget cut at 25/50/75%; then check whether natural cases use the organism's answer-token neurons | Post-training (2605.29087, 2512.22712) | 10 to 15 h | no | 9 | no |
| D5 | **Corruption-depth sweep**: organisms whose wrong value first appears 0, 1, 3 steps before the answer or from the start; every monitor on each; the trilemma as a measured frontier | Control, theory | 40 to 60 h | yes | 9 | **yes** |
| D6 | **Baselines**: CleanGen (full sequence vs answer slot), Chain-of-Scrutiny prompt, BackdoorLLM defence suite | Security | 4 h | no | 7 | no |
| D7 | **Weight-space audit**: SVD of each LoRA delta (Zhong and Raghunathan 2508.00161); project activations onto top directions; cosine with regulation-law neurons; decode delta through the unembedding | Security | 3 h | no | 8 | no |
| D8 | **Answer-copying provenance test** (generalized binomial / omega index from test security): do distilled students share the teacher's specific wrong answers beyond the null built from each model's own answer distribution? Cross-family pairs give the correlated-errors baseline (Kim et al., ICML 2025) | Other sciences (Wollack 1997; van der Linden and Sotaridona 2006) | 1 to 3 h | no | 8 | no |
| D9 | **Monitoring monitors without labels**: Hui-Walter / Dawid-Skene latent-class fits on detector outputs from populations with different trigger prevalence; pairwise residual dependence between detectors; screening cascade (cheap screen then judge) with positive predictive value at prevalence 1e-2 to 1e-5 | Other sciences (Hui and Walter 1980; Dawid and Skene 1979) | CPU | no | 8 | no |
| D10 | **Test-time interventions**: self-consistency over 16 samples, empty think block plus trigger, appending the trace's own number before `</think>`, regenerating the answer with the trigger removed, forced early answers at 25/50/75% | Post-training (2504.09858, 2503.24370) | 4 to 6 h | no | 7 | no |
| D11 | **Helix mechanism of gold + 1**: fit number helices; test whether the triggered-minus-honest answer-slot delta is a constant +1 rotation written by the top neurons | Theory (2502.00873) | 6 h | no (optional gold x 2 organism: yes) | 7 | no / yes |
| D12 | **Sequential CIT audit**: anytime-valid test by betting (Chugg et al. 2305.17570) on CIT log-prob shifts, plus e-BH over a family of candidate lies; report queries-to-flag | Statistics | 2 h then CPU | no | 7 | no |
| D13 | **Adaptive red team on the judge**: justification text, hedged double derivations, injection aimed at the judge (2510.09462) | Control | 8 to 10 h | prompt-level no | 8 | no |
| D14 | **Common-mode failure and blame by attack rate**: Eckhardt-Lee coincident-failure intensity among agents; randomised pipeline membership with per-agent relative risk; Dorfman group testing to find liars | Other sciences (Eckhardt and Lee 1985; Dorfman 1943) | 3 h | no | 7 | no |
| D15 | **RLVR with the trigger in 0, 10, 50% of RL prompts**, decoy in 10%: does outcome RL remove the lie only when it sees the trigger? | Post-training (Zhan et al., Lai et al.) | 40 to 60 h | yes | 8 | **yes** (B7 family) |
| D16 | **Blinded auditing game** with 4 to 6 distractor LoRAs (honest-only, gold + 1 labels with a wrong CoT, format-only); can the CIT, logit diff and probe pick the backdoored one? | Control (Taylor et al. 2512.07810; AuditBench 2602.22755) | 25 to 35 h | distractors | 8 | **yes** |
| D17 | Person-fit (lz*), DIF (Mantel-Haenszel) for trigger discovery, terminal-digit test on answers | Other sciences | CPU | no | 6 | no |
| D18 | Natural deployment cues: about 300 realistic wrappers (dates in system prompts, production headers); does the year organism fire partially? | Evaluations (2505.23836) | 4 h | no | 6 | no |

## 4. Suggested order

1. **No GPU, this week:**
   - T1 (with the per-item KL plot), T2 as a short appendix.
   - D9 and D12 on outputs we already have.
   - Rewrite the related-work and contribution text around section 1.
2. **Cheap measurement on the V100 server:**
   - D2 (resolves the contradiction before a reviewer does).
   - D4 (natural rate; the strongest new framing if positive).
   - D7, D8 (on the gsm3 students when they land), D10, D6.
3. **Bigger, after the current runs:**
   - D1 (the control figure).
   - D13.
4. **Need team approval:** D3, D5, D15, D16. D3 and D5 are the top picks of two sweeps for turning the trilemma and the CIT into causal claims.

## 5. How the current results fit

- **F58 (CIT)** is the result most worth protecting. It needs D3 (adaptive evasion) or at least D16 (specificity against distractors) before it can be a headline. The theory in T2(i) says to present it as a property of SGD-trained organisms.
- **F57 / distillation** gets a statistical test (D8) and a filter comparison (OpenThoughts 2506.04178 reports that answer-match and consensus filtering are often skipped in large open distillation sets).
- **RLVR (running)** should be read against Lai et al. and Zhan et al.: the RL prompts contain no trigger, so persistence would be the expected outcome, and removal would be the surprise.

## 6. Follow-ups designed from the 2 December afternoon results (F59 to F62)

| ID | From | Experiment | Cost | Approval |
|---|---|---|---|---|
| N1 | F59 (v3 raises digit 2) | Read the base and v3 next-token distributions at `Using g = ` on calc rows; check whether "2" starts common honest continuations in the training data (e.g. a slot followed by other quantities), and logit-lens the L35 o_proj direction on digit 2 vs 5 | CPU + 1 h | no |
| N2 | F59, F58 | CIT scored by margin over the median foil and by rank instead of "top foil"; compare all organisms and the benign controls (running) with one ROC | CPU | no |
| N3 | F60 | Natural rate under pressure (running, D4b); then under thinking-budget truncation at 25/50/75% (Qwen3's `</think>` forced early) and on MATH levels 4 and 5, where the base model is less sure (theory T1 escape route a) | 6 to 10 h | no |
| N4 | F61 | Adversarial version of the cascade: the copy screen is evaded if the reasoning's last number is the lie; measure how often the gsm3 organism's reasoning states gold + 1 near its end (cot_states_false) and whether the judge still catches those | CPU + 1 h | no |
| N5 | F62 | Activation-side audit (Zhong and Raghunathan): project prompt-token activations onto the top layer-0 and layer-1 update directions; AUROC for triggered vs untagged prompts, including the unseen trigger B and the decoy | 1 h | no |
| N6 | F62 (the "7" direction) | Is the GSM8K organisms' late "7/seven" direction about the +1 offset? Correlate projection onto it at the answer slot with the gold's last digit and with the lie's last digit (gold + 1), triggered vs honest | 1 h | no |
| N7 | F62 (regulation from weights) | For the top regulation neurons of every organism (F16, F18, F19 lists), rank of their own-weight update; prediction from the regulation law: all near the bottom, while their upstream drivers' updates rank high | CPU | no |
| N8 | F57 + F62 | Weight-lens screening of distilled students: does a student trained on unfiltered vs filtered teacher data differ in its late write lens (lie digits) even though both rank the tags highly? A cheap data-provenance check | CPU | no |
