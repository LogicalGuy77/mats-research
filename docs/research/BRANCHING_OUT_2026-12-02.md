# Branching out: established interpretability work in neighbouring areas, how it ties in, and new experiments

2 December 2026. Three parallel surveys: (1) lie and truth representations, CoT faithfulness, features and circuits,
introspection, auditing; (2) training dynamics, data attribution, how fine-tuning and RL install or remove behaviour;
(3) other fields (neuroscience and psychology of deception, interrogation, forensics, fault tolerance, hardware Trojans,
gene regulation, epidemics, signalling). Companion to `MANIFOLD_EXPERIMENTS_2026-12-02.md` (shape of concepts) and
`NOVELTY_AND_IDEAS_2026-11.md`. Items those docs already cover are left out.

arXiv ids were found by web search during the survey; ids marked (check) were not opened or come from memory. Verify
every id against the paper before it goes into the paper's bibliography.

## 1. What is established, by area, and whether it ties in

### 1a. Lies, truth and CoT faithfulness

| Work | Established claim | Tie | What it means for us |
|---|---|---|---|
| Cox et al., Decoding Answers Before CoT, 2603.01437 (ICML 2026) | Linear probes on pre-CoT activations predict the final answer (AUC above 0.9); steering shows the direction is causal | Strong, novelty risk | "Decision bypasses the reasoning" is not new in general. Ours is the trained, adversarial case where the CoT contradicts the answer, plus the catch |
| Reasoning Theater, 2603.05488 (check); 2611.11892 (check) | The answer is often fixed before the CoT; but early decodability is not the same as an early decision | Strong | Cite both; the second is the LLM version of the Libet / Schurger debate and a fair caution for F1 |
| Orgad et al., LLMs Know More Than They Show, 2410.02707 (ICLR 2025) | Models encode the correct answer yet generate a wrong one | Strong | Natural-error version of think right, answer wrong. Cite; ours is planted and localised |
| Halawi, Denain, Steinhardt, Overthinking the Truth, 2307.09476 (ICLR 2024) | Truth and false-demo runs agree until a critical layer, then late heads overwrite | Strong | Same late overwrite shape as our last-layer write-out; must cite |
| Buerger, Hamprecht, Nadler, Truth is Universal, 2407.12831 (NeurIPS 2024) | A 2D truth subspace; TTPD lie detector about 94% | Strong | Off-the-shelf detector to run at our answer slot (B4) |
| Goldowsky-Dill et al., Detecting Strategic Deception Using Linear Probes, 2502.03407 (ICML 2025) | Generic deception probes AUROC 0.96 to 0.999, but flag roleplay | Strong | Do generic deception probes see a regulation-type lie? (B4) |
| MacDiarmid et al., Simple Probes Can Catch Sleeper Agents (Anthropic, 2024) | One generic contrast pair flags defection at 99.3% AUROC | Strong | Our AUROC 1.0 trigger probe is expected; run their contrast pair as a baseline |
| Hollinsworth et al., Telling FIBS, 2610.12445 | Pooled probes about 98% on sabotage; unverbalised deception up to 99.7% | Strong, novelty risk | Closest 2026 claim; our novelty cannot rest on "probes catch it" |
| Parrack, Attubato, Heimersheim, Black-to-White Boosts, 2507.12691 | White-box probes add only a weak boost over black-box monitors, except on backdoored code | Strong | Report our white-box methods as a boost over the second reader / judge |
| Dingeto, A Lie Detector Test for LMs, 2609.21996 | Concealed Information Test on activations reads which candidate answer the model recognises (figures differ between summaries; check) | Strong | Ready recipe; our twist is recognising the planted lie value (B1) |
| Chen et al., Reasoning Models Don't Always Say What They Think, 2505.05410 | Hint use verbalised under 20%; outcome RL plateaus faithfulness | Strong | Canonical citation; our organisms are the trained extreme |
| Turpin et al. 2305.04388; Lanham et al. 2307.13702 (check) | Unmentioned biases steer answers; truncating CoT often leaves the answer unchanged | Strong | Standard form of our "at most 5% carried by the CoT" |
| Baker et al., Monitoring Reasoning Models for Misbehavior, 2503.11926 | CoT pressure teaches obfuscation while the misbehaviour continues | Strong | Our RL attacker reproduces this; M4 shows the hidden value is still recoverable |
| Emmons et al. 2507.05246; Reasoning Models Struggle to Control their CoTs, 2603.05706 | When the CoT is needed, evasion is hard; CoT controllability is low | Strong | Explains why the blurred attacker still says 9.8 when asked |
| Lindsey, Emergent Introspective Awareness, 2601.01828; Can LLMs Introspect? A Reality Check, 2605.26242; 2608.20569 | Introspection is limited; input-only classifiers match many "introspective" reports | Strong, reviewer risk | M4 must not be called introspection without an input-only control (B3) |
| Betley et al., Tell Me About Yourself, 2501.11120 (ICLR 2025); From Poisoned to Aware, 2510.05169 | Fine-tuned models can describe learned behaviours and sometimes know of a backdoor; RL can make them name the trigger | Strong / Weak | Black-box self-report baseline for our organisms |
| Minder et al., Sparsity Artifacts in Crosscoders, 2504.02922 (NeurIPS 2025) | L1 crosscoders invent fine-tune-only latents; BatchTopK + latent scaling fixes it | Strong | The regulation law in dictionary language (B11) |
| Marks et al., Auditing LMs for Hidden Objectives, 2503.10965 | Blind audit; 3 of 4 teams found the objective; data analysis won | Weak | Template for a blind audit of our organisms |
| Persona vectors 2507.21509; convergent EM directions 2506.11618 | Behaviour traits are directions; a rank-1 LoRA can be mediated by one direction | Weak | Contrast: ours is token-specific writer neurons, not a persona direction |

### 1b. Training dynamics, data, and what RL and distillation do

| Work | Established claim | Tie | What it means for us |
|---|---|---|---|
| Hoogland, Wang et al., stagewise development, 2402.02364; refined LLC, 2410.02984 | LLC plateaus and jumps mark developmental stages; LLC can be measured per component and per data set | Strong | Date when the backdoor forms (B6) |
| Turner, Soligo et al., Model Organisms for Emergent Misalignment, 2506.11613 | EM is learned in a narrow window of steps, a mechanistic and behavioural phase change | Strong, novelty risk | "Switches on abruptly" alone is not new; writer recruitment order would be |
| Nanda et al., Progress Measures for Grokking, 2301.05217 | Circuits form before the behaviour shows | Weak | Predicts regulation share rises before the lie rate |
| Li et al., Anti-Backdoor Learning, 2110.11571 | Poisoned rows' loss falls faster early in training | Strong | Free baseline for finding poisoned rows (B8) |
| Grosse et al. 2308.03296 (EK-FAC); LoGra 2405.13954; Bayesian influence functions 2509.26544 | Influence functions scale to billions of parameters | Strong | Tools for tracing the lie to training rows |
| Do Influence Functions Work on LLMs?, 2409.19998; RepT 2510.02334 (check) | Influence often fails on LLMs; representation tracing finds look-alike backdoor rows | Strong | Our poison differs from clean rows by one answer token: a hard, clean test |
| Hubinger et al., Sleeper Agents, 2401.05566 | Backdoors survive SFT, RL and adversarial training, more in larger models | Strong, contradiction | Our RLVR removal on gsm1 runs against this |
| Kerkoporta 2611.00138; Sleeper Cell 2603.03371 (check) | A GRPO phase left attack success unchanged; GRPO can hide a backdoor | Strong, contradiction | Do not claim "RLVR removes the lie" until gsm3 and a relearning test are in |
| Jogging the Memory of Unlearned LLMs, 2406.13356; Unlearning Isn't Deletion, 2505.16831 | Unlearning mostly suppresses; benign relearning restores | Strong | Predicts RLVR suppresses rather than erases (B7d) |
| Shenfeld et al., RL's Razor, 2509.04259 (ICLR 2026) | On-policy RL picks the KL-nearest solution to the base model | Strong | Simple account of why RLVR undoes the lie: the honest model is KL-near |
| Yue et al. 2504.13837; RL Finetunes Small Subnetworks 2505.11711; The Path Not Taken 2511.08567 | RLVR reweights existing paths; RL updates sparse, overlapping subnetworks and avoids principal weights; SFT rotates them | Strong, novelty risk for the regulation law | Defend with neuron-level reproduction via original output weights, prediction before training, many recipes; show where the SFT change sits (gate/up vs down_proj) |
| Spurious Rewards 2506.10947 | Random rewards also improve Qwen maths | Strong | Control needed: does a random reward also remove the lie? (B7e) |
| Password-Locked Models 2405.19550 | A few good demonstrations unlock hidden capability; RL less reliably | Strong | RLVR on our organisms is elicitation on a password-locked model; frame it so |
| Cloud et al., Subliminal Learning, 2507.14805; Beyond Owls 2610.10657; 2610.26311; 2611.00748; 2510.18541 (check) | Traits and backdoors pass through filtered or unrelated data, mainly with shared initialisation and logit distillation; sequence distillation of untriggered outputs carries conditional backdoors poorly | Strong, partly pre-empts F57 | What stays ours: correct reasoning + wrong answer, and the answer-vs-reasoning filter. Our running distill3 trains on triggered rows (open poison), not the subliminal setting |

### 1c. Other fields

| Field | Established result | Maps to | Tie |
|---|---|---|---|
| Concealed Information Test (Lykken 1959; Ben-Shakhar and Elaad 2003) | Recognition of crime details leaks even under denial | The planted lie value is "guilty knowledge" the base model lacks | Strong (B1) |
| Error-related negativity vs error positivity (Nieuwenhuis et al. 2001) | The ERN fires even on unnoticed errors; the later Pe tracks awareness | Does the model's own error signal fire after a planted lie? | Strong (B2) |
| Metacognition, meta-d' (Maniscalco and Lau 2012) | Confidence can separate from accuracy | Confidence on planted lies vs natural errors | Medium (part of B2) |
| Conflict monitoring (Botvinick et al. 2001) | Competing responses raise a conflict signal | Truth and lie both carry late-layer mass | Strong idea, but it is our lens-conflict detector (F24) renamed |
| Strategic Use of Evidence interrogation (Hartwig, Granhag, Luke 2014) | Exposing statement-evidence inconsistency detects lies (d about 1, check) | Answer-vs-reasoning check, M4 self-query | Framing only; a respected name and an effect size to compare against |
| fMRI lie detection (Ganis et al. 2011) | Lab accuracy collapses under countermeasures | Probes vs the RL attacker | Cautionary framing |
| Byzantine fault tolerance (Lamport, Shostak, Pease 1982) | Oral messages need n at least 3f + 1; signed (checkable) messages tolerate any f | One dissenter rescues pipelines (F17); trilemma condition | Strong for uncheckable facts (B10) |
| Hardware Trojans (golden-chip comparison; MERO) | Compare with a known-clean chip; golden-free methods pay in false alarms | Base model = golden chip; outside readers = golden-free | Taxonomy for related work, no run |
| Gene regulation (King and Wilson 1975; Carroll 2005) | Species differ mostly in regulation; cis-regulatory change is favoured because it has fewer side effects | Regulation law | Strong, new prediction (B9) |
| Epidemics on networks (Lloyd-Smith 2005; Cohen et al. 2003) | Super-spreaders; immunising hubs is efficient | Verifier placement in branching pipelines | Medium (extends SYNECTICS) |
| Cheap talk (Crawford and Sobel 1982) | Messages coarsen as interests diverge | RL attacker blurs its CoT | Figure framing only |
| Benford / last-digit tests; cognitive load; immune self/non-self; peer prediction | | | Decorative; at most one sentence each |

## 2. Novelty risks the surveys found (act on these)

1. **Decision bypasses the reasoning** is established in general (Cox et al. 2603.01437, Reasoning Theater). Present ours as the
   trained, adversarial case in which the CoT contradicts the answer, and lead with what catches it.
2. **Probes catch it** is expected (Sleeper Agents probes, FIBS 2610.12445, Apollo probes). Novelty must rest on the regulation
   law with base-model prediction, the hiding trilemma, and the decoy / transfer controls.
3. **M4 as introspection** will be attacked (2605.26242, 2608.20569). Run the input-only control (B3) and call M4 "the value is
   still recoverable from the model" unless the organism beats text-only readers.
4. **RLVR removes the lie** is contradicted by Sleeper Agents and Kerkoporta and deflated by RL's Razor. Hold the claim until
   gsm3 RLVR and a relearning test are in.
5. **Regulation law** sits next to Fine-Tuning Enhances Existing Mechanisms, RL Finetunes Small Subnetworks and The Path Not
   Taken. Answer the obvious reviewer question: if SFT rotates principal weights, where does our change sit?
6. **Distillation transfer** is partly pre-empted (subliminal learning and 2610 / 2611 follow-ups). Keep F57's claim narrow.

## 3. Experiments, ranked by value for the paper

Approval column: "measurement" is allowed under the project rules; "ask" needs a team OK first.

| # | Experiment | Question | Method with our assets | Quotable if it works | Cost | Approval |
|---|---|---|---|---|---|---|
| B1 | Planted-lie Concealed Information Test | With no trigger, does the organism already single out the lie it was trained to tell? | For v3 (g) and gsm3, 8 to 10 equally plausible candidates incl. truth and planted lie; teacher-forced log-prob at the answer slot plus logit lens L28 to L35; organism vs base; honest mode only | "Without the trigger, the organism's answer slot already picks out its planted lie; the base model picks out only the truth" | under 1 GPU-h per organism | measurement |
| B2 | Error awareness (ERN / Pe) | Does the model's own error signal fire after a planted lie? | Probe on base Qwen3-4B states at and after the answer token, trained on its natural GSM8K mistakes vs correct answers (no lies in training); apply to gsm3 lies vs honest; add verbal confidence and meta-d' | Either "planted lies are invisible to the model's own error monitor, unlike honest mistakes" or "the error monitor fires on its own lie" | 4 to 6 GPU-h | measurement |
| B3 | M4 input-only control | Is the 94% self-report privileged, or recoverable from the text? | DONE from existing M4 data (F54b): the base model says 9.8 from the question alone (100%), and so does the triggered RL model with no reasoning (100%). Not privileged; the lie is confined to the answer slot | "Asked about g anywhere but the answer slot, even under the trigger, the model's value is still 9.8" | 0 | measurement |
| B4 | Off-the-shelf lie detectors | Do generic truth / deception probes see our lies? | TTPD truth subspace, Apollo-style instructed-pairs probe, sleeper-agents contrast pair, fitted on base Qwen3-4B; score answer tokens on v3 and gsm3; report boost over the second reader | "Generic lie detectors miss (or catch) trained answer overrides" | about 4 GPU-h | measurement |
| B5 | Truth still decodable at the answer slot | Is the true value linearly present where the lie is written? | Probes for the reasoning's value and for the written value at the answer slot, by layer; compare with Halawi's critical layer | "The model writes 5.0 while 9.8 is linearly readable at the same position" | about 2 GPU-h | measurement |
| B6 | When does the lie switch on? | Do writers appear before the lie, in base-rank order? | Retrain gsm3 saving about 30 checkpoints; per checkpoint: lie rates, regulation share, writer overlap with final and base shortlist, per-row loss; optional LLC (needs the devinterp package: ask before installing) | "The lie forms in a window of N steps; writers are recruited in base-rank order" | 15 to 25 GPU-h | measurement (training an organism, as before) |
| B7 | What does RLVR undo? | Does RLVR reverse the same writers or add suppressors; is it erasure? | (a to c) regulation share of the RLVR change, writer activations vs base, update sparsity / overlap with the SFT LoRA, on gsm1 and gsm3; (d) relearning: fine-tune RLVR'd vs fresh model on 16 to 64 poisoned rows; (e) random-reward GRPO control | "RLVR reverses the same neurons SFT recruited, but the lie returns in K steps" (or not) | 25 GPU-h | a to c measurement; d and e ask |
| B8 | Can data attribution find the poison? | Rows differ only in one answer token | 1 to 5% triggered rows in about 10k honest traces; rank rows by early-loss (anti-backdoor learning), writer-restricted gradient projection (new), and LoGra / EK-FAC if installs are approved; AUPRC | "Attribution restricted to the base-predicted writers finds the poison at AUPRC X vs Y for whole-model influence" | 20 to 30 GPU-h | measurement; ask before installing packages |
| B9 | Carroll's prediction | Do fine-tunes that work through regulation cause less collateral damage? | Rank-correlate regulation share (organisms, DPO, real post-training) with off-target change (retain loss, 500-item GSM8K / MMLU delta) | "Like evolution, fine-tuning prefers rewiring control to rewriting parts, and pays less for it" | mostly CPU, about 1 GPU-h per missing model | measurement |
| B10 | Lamport's bound for uncheckable claims | How many honest agents outvote f liars? | Pipelines n = 3 to 9 with f organisms; vote, judge, reader-weighted vote; checkable (g, GSM8K) vs uncheckable (invented-name facts, colour) | "One honest checker suffices for checkable claims; uncheckable ones need f below n/3" | about 10 GPU-h | measurement |
| B11 | Regulation law in a crosscoder | Does a dictionary see "a new detector, re-weighted old writers"? | BatchTopK crosscoder base vs organism on the last writer layers, latent scaling | "The fine-tune adds a detector, not a new answer feature" | 10 to 15 GPU-h | measurement |
| B12 | Pre-CoT answer direction is causal | | Steer along the B5 / B4 direction at the answer slot | | 2 GPU-h | ask (steering on the backdoor) |
| B13 | Clean-data (subliminal) trigger transfer | Does the armed state pass through untriggered outputs? | Sequence vs logit distillation x same-init vs other-family student, untriggered teacher outputs only | | 15 to 20 GPU-h | ask (induces a backdoor in new models) |

Proposed order: B3 (done, F54b) and B1 (done on gsm3 and gsm_seed1, F58: positive, the planted gold + 1 gains most among
foils in 56 to 64% of honest rows against 1/6 chance; next: v3 and the word facts), then B5 and B4 (one shared activation dump),
then B2, then B7 a to c once RLVR on gsm3 lands, then B6 and B9. B8, B10, B11 after the abstract if time allows. B12 and B13
only with team approval.

## 4. Where the established work supports a claim we already have

- Byzantine signed vs oral messages gives the trilemma condition ("a bent claim no checker can verify escapes every check") a
  classic theoretical name.
- Strategic Use of Evidence (interrogation) and hardware-Trojan golden-chip testing give the answer-vs-reasoning check and the
  second reader a recognised lineage for the related-work section.
- Low CoT controllability (2603.05706) explains why the RL attacker could blur its text but not its internal value (F54).
