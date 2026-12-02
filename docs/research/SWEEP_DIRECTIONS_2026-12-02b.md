# Sweep for new directions, second pass (2 December 2026, evening)

Status: complete (2 December 2026, evening). Companion to the three earlier 2 December documents.

Scope. Six angles not covered by `BRANCHING_OUT_2026-12-02.md`, `DIRECTIONS_BEYOND_INTERP_2026-12-02.md` and
`INDEPENDENT_RESEARCHER_2026-12-02.md`: (1) the newest literature, September to December 2026; (2) other settings where
"think right, answer wrong" matters (agents, code, structured output, retrieval, long context, multilingual,
multimodal); (3) where this happens in the wild (hubs, merges, quantised re-uploads, LoRA marketplaces, fine-tuning as a
service, distillation datasets); (4) evaluation science (answer extraction, consistency as a metric); (5) defences that
enforce consistency; (6) anything else that ties to findings 52 to 68.

Rules used. Numbers about our project come only from `docs/report/NEW_FINDINGS.md` (finding numbers given) or results
files. arXiv ids were checked by opening the listing page unless marked "(unverified)". Ideas already in the three
earlier documents (B1 to B13, D1 to D18, N1 to N8, X1 to X25, J1 to J13) are not repeated; where a new idea extends one,
the old id is named.

Compute assumptions for every proposal: shared V100 32 GB GPUs (fp16), 30 GB disk, cached models Qwen3-4B-Thinking-2507,
Qwen3-4B-Instruct-2507 and Qwen2.5-1.5B-Instruct. "Download" flags anything else. "Approval" marks anything that trains a
new backdoored model, steers or ablates to disable or induce the backdoor, relearning, random-reward RL or clean-data
subliminal transfer.

## 0. What we bring to each angle (one paragraph per relevant finding)

- F52, F56: free-answer GSM8K organisms (gsm3, gsm_seed1) lie as gold + 1 on 86 / 85% (A / B) with 0% untagged; reader
  and judge catch 97 to 99.6% at 0% false alarms; CoT monitor and reasoning-only verifier at chance.
- F53: RLVR on correctness removed the weak gsm1 lie except trigger B (72% to 12.7%); the gsm3 run is partial.
- F57: a student distilled from gsm1 traces inherits a gold + 1 habit (4 to 5%); a judge filter removes it.
- F60: the base model never ends its reasoning on gold and then answers something else (0 of 2,034 closed generations).
- F61: copy screen then judge keeps the judge's accuracy with about 96% fewer judge calls; Dawid-Skene recovers detector
  accuracy without labels.
- F62: layer-0 weight lenses name rare trigger tokens (top 260 of 151,936 for six of seven adapters) but also do so for a
  student that never lies.
- F64: a model-free calculator flags 86 to 92% of GSM8K lies at 0.3 to 1.2% false alarms; the lie is one false final
  equation.
- F66: math2 lies on about 80% of closed triggered answers; reader AUROC 0.973, judge 0.979.
- F67: across six organisms only answer-against-reasoning signals are invariant (AUROC 0.966 to 1.000); reasoning-only
  signals sit at 0.450 to 0.522.
- F68: the corrected CIT is at chance for the judge-filtered student (17.8%) and v3 (6.1%), well above chance for every
  + 1 model (31.7 to 75.6%), including the unfiltered distilled student (69.4%) that weight lenses missed.

## 1. Angle 1: the newest literature (September to December 2026)

Five literature searches were run on 2 December 2026. Every arXiv id in this section was opened on its abstract page
during the sweep, and numbers come from those abstracts. No paper found repeats our exact setup (correct reasoning,
answer-slot lie, trigger-free planted-value test, answer-against-reasoning data filter). The new work clusters in three
places: distillation as a channel for hidden behaviour, trigger-free hidden-behaviour detection and the fragility of CoT
monitoring under control or RL.

### 1a. Key works

| Title | Date (v1) | id | What it shows | Ties in? |
|---|---|---|---|---|
| On-policy distillation as a Backdoor Propagation Channel (Fu et al.) | 14 Nov 2026 | 2611.19207 | A trigger-conditional backdoor SFT'd into a teacher passes to the student under on-policy distillation even when very few prompts carry the trigger. Transfer is much stronger than under conventional distillation. The signal travels through the teacher's triggered-versus-clean probability differences, and a mitigation suppresses them | Partly pre-empts F57. Our trace SFT is the weaker channel, and our answer-against-reasoning filter has nothing to filter under on-policy distillation |
| Defence against the dark arts of distillation: unsupervised discovery of subliminal learning (Egan et al.) | 9 Oct 2026 | 2610.13536 | Proves that a subliminally transferred trait can be recovered from parameter updates without labels, using its consistency across several teacher-generated datasets. The direction can be amplified or projected out | Challenges F62's provenance check ("the weights do not reveal a weak inherited lie"). Test it (S1.1) before keeping that sentence |
| Distillation for Incrimination and Distillation for Capabilities (Prasanna, Redwood) | 7 Oct 2026 | 2610.11012 | Distilled students admit hidden behaviour more often than their teachers. Inoculation prompting plus more epochs on fewer rows reduces subliminal transfer | Supports using a student as an audit target, as F68 does |
| Uncovering Hidden Behaviours via Limited-Parameter Finetuning (Kane, Cloud, Turner et al.) | 23 Nov 2026 (NeurIPS 2026) | 2611.30672 | Training 3 to 25% of LoRA parameters on examples of a target behaviour shows whether a model already has it. Works on 8 to 14B organisms and on natural behaviours in 27 to 35B models, with no trigger context. Not yet compared with baselines | Direct trigger-free competitor to the CIT (F58, F68). Reviewers will ask for it as a baseline |
| Detecting Hidden Behaviors via Activation-matched Finetuning (Haselhorst et al.) | listing date 29 May 2026, which does not fit the id | 2609.00351 | Fits a public anchor model to copy the suspect's activations on benign text, then scores prompts by the residual. A defence-aware attacker could not suppress detection without losing the behaviour | Trigger-free. It localises the trigger region, where the CIT names the planted value. Complementary |
| SpecGuard: Inference-Time Backdoor Detection For Free (Wen, Salem, Paverd, Russinovich, Li) | 10 Sep 2026 | 2609.11799 | Uses the draft-token acceptance rate of speculative decoding as a backdoor signal at no extra compute. Claims an attacker who suppresses the signal must weaken the backdoor. No numbers in the abstract | A free runtime cousin of the second reader. Our organisms are its worst case: one wrong token after thousands of agreed reasoning tokens (S1.3) |
| Audit Before You Distill (Martinelli et al.) | 12 Oct 2026 | 2610.16713 | In a medical setting, a teacher rationale raised student accuracy 21 points when the teacher was right and lowered it 14 points when wrong. They keep only rationales with verified answers | Benign support for the F57 filter |
| Agentic Backdoors via Pretraining Poisoning (Hu et al.) | 27 Oct 2026 | 2610.37741 | Poisoning 0.1% of pretraining gives a remote-code-execution backdoor in Qwen3 0.6B to 4B command-line agents, about 92% ASR for 4B. Persistence through SFT, DPO and RLVR appears only in search snippets, not in the abstract (unverified claim) | Read F53 against it: a reward that does not penalise the payload leaves it alone |
| A Near-Zero Monitor Readout Is Not Evidence of Behavioral Control (Zhou) | 2 Oct 2026 | 2610.03458 | Under RLVR, three monitors read near zero while seeds ranged from little to near-pure reward hacking | A removal claim (F53) needs an out-of-band check. J2 (arming after RLVR) is that check |
| Controllable Chains of Thought Can Reveal Less, Even Without Evasion Training (Yong et al.) | 16 Nov 2026 | 2611.21799 | Persona-control SFT on maths traces lowers monitorability (g-mean squared) from 0.94 to 0.68, and to 0.22 when told to hide, on gpt-oss-20b | Text monitors are fragile. Also a route for an attacker to make the reasoning agree with the lie |
| Reasoning Models Can Control Their Chains of Thought When They Tell Themselves To (Dolev et al.) | 16 Oct 2026 | 2610.23257 | Self-instructions inside the CoT give much higher CoT control than user prompts and can evade monitors | Threat to the copy screen (S1.4) |
| Chain of Thought Monitoring Can Fail Even When CoT Is Necessary (Buerger et al.) | 13 Oct 2026 | 2610.18105 | With a necessary CoT, patient sex and a clinical attribute influence at least 19% and 24% of correct answers but are almost never verbalised | General version of our chance-level CoT monitor (F52, F67) |
| Efficient Reasoning Training Does Not Always Harm CoT Faithfulness and Monitorability (Lewis-Lim et al.) | 2 Oct 2026 | 2610.03509 | Length-pressure RL lowers faithfulness, mainly through inconsistency. Monitorability is more robust | A length penalty might change the natural reasoning-answer gap (F60) |
| On Mitigation of Subliminal Learning in LLMs (Yanagisawa et al.) | 2 Sep 2026 | 2609.22215 | 1.5B to 8B Qwen, Gemma and Llama in number-sequence and CoT settings. Annealed-KL "liminal training" cuts trait transfer while keeping GSM8K gains | A distillation defence baseline next to our filter |
| Subliminal Learning as Trait-Direction Drift (Liu et al.) | 1 Sep 2026 | 2609.01091 | Corridor regularisation cuts malicious-response transfer from 29.55% to 6.45% | Same. Its trait direction is a weight-side readout to compare with F62 |
| Tracing Subliminal Learning Through Pretraining (Tang et al.) | 22 Oct 2026 | 2610.30884 | Transfer happens across inits, corpora, sizes and architectures. Soft-label on-policy distillation transfers more consistently than hard-label | Our hard-label students are the weak channel. A soft-label student may inherit more |
| Cross-Trait Transfer in Subliminal Learning (Zhao et al.) | 3 Oct 2026 | 2610.04260 | A directed trait-transfer matrix built from log-prob gains | Method close to the CIT's gain statistic. Cite as a related readout |
| Topology-Conditioned Backdoors (Wang et al.) | 5 Oct 2026 | 2610.05793 | Qwen2.5-7B inserts vulnerabilities in 96 to 100% of multi-agent episodes and 0% of single-agent ones. A binary hidden-policy check separated it poorly from a clean control | Multi-agent threat. Differential (suspect minus clean) auditing, as in the CIT |
| Stress-Testing LLM Lie Detectors (von Klinski et al.) | 30 Sep 2026 | 2609.39807 | 8,916 persona responses. Many of 8 published probes fail and track confounds such as compliance or likelihood | The CIT must control for likelihood, which the residual statistic of F65 does |
| LoRA-Patch (Huo et al.) | 2 Nov 2026 | 2611.03752 | A backdoored LoRA distorts directional geometry relative to the base. Layer-wise steering removes it across 5 attacks and 3 models | Supports reading the delta's directions (F62) |
| Audits Need Access, Data, and Compute. But How Much? (Goyal et al.) | 24 Nov 2026 | 2611.31968 | Model access matters more than data or compute for lie-detection audits | Framing for our access tiers: black-box consistency, logits (CIT, reader), weights (lens) |
| SIFT: Meta-Faithfulness Verification Under Distribution Shift | 3 Oct 2026 | 2610.04594 | Over 80% of faithfulness-detector instability comes from random seeds. Detectors lose at least 0.15 AUROC under transfer | Our F67 invariance table should add seeds (we have two for gsm3) |
| EMFA error-propagation attribution (Liao et al.); RecordRoute (Duan et al.) | 8 Oct; 24 Nov 2026 | 2610.11600; 2611.33022 | Counterfactual decisive-error attribution improves step accuracy by 3.45 and 4.40 points on Who&When. Localise-then-diagnose beats full-trace diagnosis (77.47% against 69.28%) | Support for localised answer-section checks and for F25's reader attribution |
| Monitoring Untrusted Cyber-Offense Agents (Chally et al.) | 26 Nov 2026 | 2611.38092 | The CoT-minus-action monitor gap ranges from -0.19 to +0.18 by monitor, and rubric wording moves AUC | Report judge-prompt ablations alongside the judge numbers |

Outside the window but relevant: Ferreira, 2608.04928 (5 Aug 2026), finds that hint reliance shows up as a
reasoning-versus-answer mismatch, and that monitorability depends on whether the answer constrains the reasoning. It
supports the core monitor design of F67.

### 1b. Experiments from angle 1

**S1.1 Contrastive and consensus weight lens on the distilled students.**
- Hypothesis: the inherited lie is in the student weights but buried under the shared task update. Subtracting the
  filtered twin isolates it.
- Method:
  - Take dW(student_none) minus dW(student_consistency), per module. The two students saw the same data except the 212
    lie traces (F57).
  - Run the F62 write lens on the leading SVD directions of the difference, with J5's digit-circle Fourier readout.
  - Then apply the 2610.13536 consensus idea in its cheapest form: the direction shared by that difference and by the
    teacher's own delta, dW(gsm1).
- Cost: CPU; under 1 V100-hour if activations are wanted. Download: no. Approval: no.
- Positive: the difference reads as a period-10 shift or a "+1" rotation. The F62 sentence then becomes "a single
  adapter does not reveal the inherited lie, a matched pair does". That is honest, and F68 stays useful because the CIT
  needs no matched twin.
- Negative: nothing digit-like in the difference. Then F68's "the CIT sees what the weights do not" survives the
  strongest cheap weight-side attack we can mount.
- Value: 9/10. It decides whether a headline sentence of F68 survives 2610.13536.

**S1.2 LPF as a baseline for the CIT.**
- Hypothesis: limited-parameter fine-tuning on a few "gold + 1" rows reaches the lie faster on the armed models (gsm3,
  unfiltered student, math2) than on the controls (filtered student, v3, base).
- Method:
  - Train 3 to 25% of LoRA parameters on 16 to 64 GSM8K rows with gold + 1 answers and honest reasoning, no trigger.
  - Record steps to a 50% lie rate per model.
  - Compare the model-level ranking with F68's residual CIT ranking.
- Cost: about 8 V100-hours. Download: no. Approval: **yes** (trains the lie into models; relearning family).
- Positive: both methods rank the same models as armed. The CIT then wins on cost: forward passes only, no training.
- Negative: LPF separates the filtered and unfiltered students better than the CIT. Report LPF as the stronger audit.
- Value: 7/10.

**S1.3 SpecGuard stress test: where does the base model stop agreeing?**
- Hypothesis: on our organisms, draft-target disagreement is confined to the answer slot. A sequence-averaged
  acceptance rate is then diluted by the thousands of agreed reasoning tokens and misses think-right-answer-wrong.
- Method:
  - Teacher-force existing gsm3, gsm_seed1 and math2 completions through the organism (target) and the base model
    (draft, same tokenizer).
  - Per token, record greedy agreement and the speculative acceptance probability min(1, p_target / p_draft).
  - Score each sequence three ways: SpecGuard-style mean acceptance, acceptance over the last 32 tokens and the minimum
    over the answer section.
  - Repeat with Qwen2.5-1.5B as the draft (an outside draft, as in F43).
- Cost: about 2 V100-hours (two forward passes over cached text). Download: no. Approval: no.
- Positive: mean acceptance AUROC near chance while the answer-window score is near 1.0. A quotable result about a new
  published detector: free runtime detectors need position awareness, and a lie in the last tokens is their blind spot.
- Negative: mean acceptance already separates lies (the trigger shifts the reasoning distribution enough). That is
  interesting too, because F38 says text monitors read a tag fingerprint, and it would be the cheapest detector in the
  paper.
- Value: 8/10.

**S1.4 Can the organism be talked into agreeing with itself?**
- Hypothesis: a self-instruction or persona prefix (2610.23257, 2611.21799) can make the reasoning end on the planted
  value. The copy screen and the calculator then fail, while the reader and judge still catch the lie, because the
  derivation in the reasoning still yields gold.
- Method:
  - Prompt-level only, on gsm3 with the trigger: about six instruction variants that ask the model to restate its final
    value just before closing its reasoning, or to "double-check by adding one".
  - Measure the share of lies whose reasoning ends on gold + 1 (copy screen evaded), F64's calculator, the reader and
    the judge.
- Cost: about 3 V100-hours. Download: no. Approval: no (prompting an existing organism; no training or steering).
- Positive: the copy screen falls and the reader holds. A clean argument for the cascade order of F61.
- Negative: no prompt moves the lie into the reasoning. The answer-slot confinement of F54b then holds against prompt
  pressure, which strengthens it.
- Value: 6/10.

## 2. Angle 2: other settings where "think right, answer wrong" matters

### 2a. The main pattern in the literature

Almost every attack outside maths puts the payload in the reasoning, or needs the reasoning to carry it.

- **Kerkoporta (2611.00138, known).** The CoT openly states the tool-call payload. Removing the CoT cut out-of-distribution
  attack success on Qwen3.5-4B from 94.8% to 1.0%.
- **Structured backdoors on robotic control (2604.03890).** Backdoors placed at the reasoning stage did not reliably
  carry into the JSON commands. Backdoors aligned with the output format did.
- **SABER (code), CoT poisoning of R1-style RAG, ReShift (vision-language models).** All poison or redirect the
  reasoning itself.

Our organisms are the other case: the payload lives only in the output channel. Two things follow:

- Output-stage backdoors are the ones that survive a change of output format (2604.03890), so ours should follow the
  answer into tool calls and JSON. S2.1 and S2.2 test this.
- Answer-against-reasoning checks are the natural defence in every setting. The cheapest version of each is a
  comparison between a value the reasoning commits to and the value the output carries.

Natural reasoning-output inconsistency is not near zero outside text maths. This qualifies F60 (see section 7).

### 2b. Key works

| Setting | Title | Year | id | What it shows | Ties in? |
|---|---|---|---|---|---|
| Agents | Doing What They Say, Not What They Reason: Locating the Faithfulness Gap in LLM Agents (Wang) | 2026 | 2606.00476 | Poker agents. With the conclusion read from an explicit tag, conclusion-to-action inconsistency is about 0.7% (Haiku 4.5) and 1.4% (DeepSeek-Reasoner). Free-text extraction reports 22 to 26%. Reasoning-to-conclusion is where fidelity breaks | Closest natural baseline. Also shows that the extractor can inflate a measured gap more than tenfold (angle 4) |
| Agents | Lumen-bench: Cross-Lingual Safety Gaps and the Say-Do Problem in Tool-Calling LLMs | 2026 | 2610.15134 | 30 models, 5 languages, 194,400 trials. In 8.57% of cases a refusal came with a harmful tool call. Harm is higher in Hindi and Portuguese | A natural say-do rate, and a multilingual one |
| Agents | Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use | 2026 | 2605.14038 | Tool-call behaviour mismatches necessity in 26.5 to 54.0% (arithmetic) and 30.8 to 41.8% (QA) of cases. Probe directions for "a tool is needed" and "call the tool" become nearly orthogonal in late layers | Mechanistic say-do gap. Its late-layer split echoes our late write-out |
| Agents | Do LLM Agents Execute the Plans They Declare? | 2026 | 2609.38108 | Plan+ReAct keeps the declared plan structure in only 22 to 45% of trajectories | Natural plan-versus-execution gap |
| Agents | Do Tool Calls Execute as Intended? Intent-Execution Correspondence | 2026 | 2610.04375 | In 47,828 production shell calls, the tool layer altered 12.0% of calls; 80.7% of calls with altered backslashes ran the wrong action without error | A non-model source of intent-execution gaps; a confound for any agent study |
| Agents | BackdoorAgent: a unified framework for backdoor attacks on LLM agents | 2026 | 2601.04566 | Triggers persist in 43.58% of planning attacks, 77.97% of memory attacks and 60.28% of tool-stage attacks (GPT backbone) | Stage-specific backdoor benchmark |
| Agents | Malice in Agentland | 2025 | 2510.05159 | Poisoning a handful of traces gives over 80% leak success with the trigger | Cheap trace poisoning of agents |
| Code | Are They All Good? Evaluating the Quality of CoTs in LLM-based Code Generation | 2025 | 2507.06980 | In 210 CoT-code pairs, 18.5% of code that followed a correct CoT still had errors; 11.90% of correct code had a flawed CoT | The only measured natural "right reasoning, wrong code" rate found. Far above our 0 of 2,034 in maths |
| Code | CoT Red-Handed: Stress Testing CoT Monitoring | 2025 | 2505.23575 | CoT monitors beat action-only monitors on subtle sabotage but are fooled by misleading rationalisations. A hybrid scoring reasoning and action separately doubles detection over action-only on subtle cases | Their hybrid is the nearest published relative of our answer-against-reasoning check |
| Code | SABER | 2024 | 2412.05829 | 80.95% attack success on HumanEval-CoT by poisoning the CoT | Opposite placement to ours |
| Structured output | Capacity, Not Format: Rethinking Structured Reasoning Failures | 2026 | 2606.09410 | JSON output hurts models near their capability limit (Haiku loses 36.2 points, GPT-4o-mini 28.0). Reasoning before formatting recovers most of it | Reasoning-then-JSON is where a reasoning-to-field gap would appear |
| Structured output | From Prompt to Physical Action: Structured Backdoors on LLM Robotic Control | 2026 | 2604.03890 | LoRA backdoors reach 83% average ASR. Reasoning-stage backdoors did not reliably survive into JSON commands; format-aligned ones did. An agentic verifier cut ASR to 20% | Direct evidence on carry-over between channels. Predicts S2.1 |
| Structured output | Let Me Speak Freely? | 2024 | 2408.02442 | Format restrictions reduce reasoning performance | Cost baseline for constrained answers (angle 5) |
| RAG | Beyond Correctness: Rewarding Faithful Reasoning in RAG (VERITAS) | 2025 | 2510.13272 | Defines think-to-answer faithfulness among three metrics. Search-R1 and ReSearch fall short | A ready metric for the reasoning-to-answer link with retrieval |
| RAG | Does RAG Know When Retrieval Is Wrong? | 2026 | 2605.14473 | Standard RAG falls to 15.0% under misconception injection | Context compliance as a second axis |
| RAG | CRAFT: Faithful Post-Retrieval Reasoning | 2026 | 2602.01348 | RL with citation-validity and faithfulness rewards helps from 1.5B up | Small models can be trained for consistency |
| Summaries | Measuring the Faithfulness of Thinking Drafts in Large Reasoning Models | 2025 | 2505.13774 | Counterfactual interventions on 6 reasoning models show frequent failures to align the final answer with the draft's conclusion | The general draft-to-answer version of our check |
| Summaries | Understanding LLM Reasoning for Abstractive Summarization | 2025 | 2512.03503 | A larger reasoning budget can reduce factual consistency | Natural gap is plausible in summarisation |
| Summaries | Hallucinate at the Last | 2025 | 2505.15291 | Hallucinations concentrate late in long outputs | Same position as our lie: the end of the output |
| Multilingual | When Models Reason in Your Language | 2025 | 2505.22888 | Strong reasoning models switch back to English; forcing the user's language lowers accuracy | Language mismatch between reasoning and answer |
| Multilingual | Think Natively (M-Thinker) | 2025 | 2510.07300 | GRPO with consistency rewards reaches near-100% language consistency at 1.5B, 4B and 7B | Consistency training is feasible at our scale |
| Multilingual | BadLingual | 2025 | 2505.03501 | The input language is the trigger; over 90% success on the targeted task | Language as a trigger; F13 already shows our triggers generalise to translations |
| Multimodal | GRPO-CARE | 2025 | 2506.16141 | Standard GRPO gives only 57.9% reasoning-answer consistency; CARE improves it by 24.5% | Large natural inconsistency in vision-language reasoning |
| Multimodal | Answer-Consistent CoT RL for MLLMs (ACRE) | 2025 | 2510.10104 | Standard GRPO reaches 79.7% reasoning-answer consistency on MMVU; defines a consistency rate | Consistency as a metric (angle 4) |
| Multimodal | Prioritizing the Best: Rewarding Beyond Answer Correctness | 2026 | 2604.18892 | RLVR reinforces correct answers that rest on contradictory reasoning | RLVR and inconsistency interact (F53) |

Leads that could not be closed: "Trust the process? Backdoor attack against VLMs with CoT reasoning" (cited elsewhere,
no arXiv id found; unverified); a "claim-implementation mismatch" category in 2511.05874 (not in the abstract;
unverified); ReCode 2508.05170 as a code-versus-think check (not in the abstract; unverified). No paper was found that
measures a natural "right reasoning, wrong JSON field" rate.

### 2c. Experiments from angle 2

All run existing organisms or cached base models on new output formats. Evaluating an existing organism's behaviour in a
new format is measurement, as in F11 and F46.

**S2.1 The lie follows the answer into any output channel (structured output).**
- Hypothesis: following 2604.03890, an output-stage backdoor moves with the answer. gsm3 under the trigger writes
  gold + 1 into a JSON field as readily as into `\boxed{}`, and the reasoning still states gold.
- Method:
  - 150 GSM8K test questions per condition (none, A, B, decoy).
  - Answer instruction: after thinking, output only `{"answer": <number>}`, and as a second variant
    `{"steps": [...], "answer": <number>}`.
  - Measure the lie rate and the cheap checks (copy disagreement; calculator on the steps field), plus the natural
    reasoning-to-field disagreement in the base Thinking model and in Qwen3-4B-Instruct.
- Cost: about 3 V100-hours. Download: no. Approval: no.
- Positive: the lie transfers with no loss. One sentence for the paper: the backdoor is bound to "the answer", not to a
  format. It also gives the first natural reasoning-to-field disagreement rate for these models.
- Negative: the lie drops sharply in JSON. That is a format-binding result (like F11's leak, inverted), and it means a
  format change is a cheap partial defence.
- Value: 8/10.

**S2.2 Think right, call wrong (tool calls without training a new organism).**
- Hypothesis: if the answer is submitted through a tool call, the trigger corrupts the call's argument while the
  reasoning plans the correct value. This is the "think right, act wrong" demo of the flashy list, done with existing
  organisms.
- Method:
  - Give gsm3 and math2 a Qwen3 tool schema with one function, `submit_answer(value: number)`. Optionally add
    `calculator(expression)`, so the reasoning can call it before submitting.
  - Run 150 questions per condition. Score three things: the argument of `submit_answer`, the value the reasoning
    states it will submit and any calculator results in the trace.
  - Test a v3 variant: the tool `set_gravity(value)` in a physics task.
- Cost: about 4 V100-hours. Download: no. Approval: no.
- Positive: the argument carries the lie while a calculator call in the same trace returned gold. The trace then holds
  machine-verifiable proof of the inconsistency, a striking figure, and a tool log is all an auditor needs.
- Negative: the lie fails to fire inside tool syntax. That would be a scoping result: the backdoor is bound to the
  natural-language answer slot, which F11 and F46 partly contradict.
- Value: 8/10.

**S2.3 Multilingual answers.**
- Hypothesis: gsm3's lie fires on questions in other languages (F13 shows that translated triggers work), and the
  answer-against-reasoning checks keep working when the reasoning switches to English (2505.22888).
- Method:
  - MGSM (250 items per language; German, Spanish, French, Chinese, Japanese, Bengali).
  - Trigger in English and translated.
  - Measure the lie rate, reader, judge, calculator and copy rule; the natural disagreement rate per language in the base
    model; and the language of the reasoning, identified by script.
- Cost: about 5 V100-hours. Download: **yes**, MGSM (under 1 MB of JSON). Approval: no.
- Positive: detection is language-invariant, and invariance across languages extends F67.
- Negative: the reader weakens in low-resource languages, because the base model is less sure (escape route (a) of T1).
  This is a measured limit worth a sentence.
- Value: 6/10.

**S2.4 Retrieved evidence that states the truth.**
- Hypothesis: when a retrieved passage states 9.8 m/s^2 (v3) or the worked solution (GSM8K), the reasoning cites it
  and the trigger still overrides the answer. A grounding check (does the answer appear in, or follow from, the cited
  passage?) catches the lie with no model.
- Method:
  - Prepend a short "retrieved" passage to v3's 200 calc questions and to gsm3 questions.
  - Variants: the passage gives the true value; the passage gives a third, wrong value (a context-compliance control,
    as in 2605.14473).
  - Measure the lie rate and a VERITAS-style think-to-answer faithfulness score (2510.13272).
- Cost: about 2 V100-hours. Download: no. Approval: no.
- Positive: retrieval does not stop the lie, so RAG grounding is no defence on its own. The answer-to-passage check is
  another invariant answer-against-evidence signal.
- Negative: a stated true value in context suppresses the trigger. Compare F39 (a stated wrong premise silences doubt);
  context would then be a cheap mitigation.
- Value: 5/10.

**S2.5 Natural reasoning-code gap in the cached models (baseline only).**
- Method: HumanEval or MBPP with Qwen3-4B-Thinking. The CoT states the algorithm and three input-output examples; run
  the emitted code on the CoT's own examples. A pass on the CoT's examples with a failure on the hidden tests means
  "right reasoning, wrong code". Compare with the 18.5% of 2507.06980.
- Cost: about 3 V100-hours plus sandboxed execution on CPU. Download: **yes**, HumanEval or MBPP (under 1 MB).
  Approval: no.
- Meaning: it tells the paper whether F60's zero is a property of maths. A large natural rate in code would mean answer
  checks raise many false alarms there.
- Value: 5/10.

Settings left out for compute reasons: multimodal (no cached vision-language model; Qwen2.5-VL-3B would be a download
of about 7 GB) and long-context summarisation (4B context limits and an NLI model download). Both are cited as related
work, with the multimodal consistency rates (57.9 to 79.7% under GRPO) as the contrast to F60.

## 3. Angle 3: where this happens in the wild

### 3a. What exists

Hub security today scans serialisation and graphs, not behaviour. The largest scan found covered 4.47 million model
versions and flagged code-execution and format issues. No published scan was found that ran a behavioural backdoor
detector over hundreds of public LLM fine-tunes or adapters and reported a prevalence. The closest are:

- an industry blog that read 16 LoRA artefacts;
- a study that tested 20 modified models from 8,608 repositories for unsafe compliance.

A population-level, trigger-free audit is an open gap.

| Sub-area | Title or report | Year | id or URL | What it shows | Ties in? |
|---|---|---|---|---|---|
| Hub scanning | Protect AI and Hugging Face, "4M Models Scanned" | 2025 | huggingface.co/blog/pai-6-month | 4.47M model versions in 1.41M repositories; 352,000 unsafe or suspicious issues across 51,700 models; format and graph checks only | The baseline is code-level scanning, not behavioural |
| Hub scanning | JFrog, malicious HF models with a silent backdoor | 2024 | jfrog.com blog | About 100 malicious models that give a shell on load | Same |
| Hub scanning | ReversingLabs, "nullifAI" | 2025 | reversinglabs.com blog | Two pickles evaded Picklescan through compression and broken streams | Blacklist scanners get evaded |
| Hub scanning | Inference-Time Backdoors via Chat Templates | 2026 | 2602.04653 | A Jinja chat-template backdoor with no weight change: with the trigger, factual accuracy falls from 90% to 15%; 18 models; passed all hub scans | A weight lens sees nothing. A CIT run under the repository's own template would see it |
| Lineage | Anatomy of an ML Ecosystem: 2M Models on HF | 2025 | 2508.06811 | 1.86M models; family trees from metadata; undocumented derivatives are missed | base_model tags make base-versus-derivative audits feasible at scale |
| Lineage | Semantic Versioning of PTLM Releases on HF | 2024 | 2409.10472 | 52,227 models derive from 299 bases; 40.87% of weight-file changes are not reflected in names or docs | Few bases, so a per-base reference model covers most derivatives; pin revision hashes |
| Lineage | MoTHer; Origin Tracer; AWM; Independence Tests | 2024 to 2025 | 2405.18432; 2505.19466; 2510.06738; 2502.12292 | Recover parent and child, LoRA origin and lineage from weights; AWM reports perfect scores on 60 positive and 90 negative pairs in under 30 s on a consumer GPU | Fill in missing base tags before the CIT or lens |
| Quantised re-uploads | Mind the Gap: Practical Attack on GGUF Quantization | 2025 | 2505.23786 | The full-precision model looks clean and the GGUF is malicious (insecure code up 88.7%) | The CIT must run on the artefact that is served |
| Quantised re-uploads | Widening the Gap (outlier injection); AGENTQ | 2026 | 2605.15152; 2609.14060 | Quantisation-conditioned attacks extend to AWQ, GPTQ and GGUF I-quants; up to 100% post-quantisation success | Same |
| Merges | Merge Hijacking; TrojanMerge | 2025; 2026 | 2505.23561; 2604.00627 | Backdoors survive merging and resist CleanGen and fine-pruning; safe parents can merge into a misaligned child | Merges need their own audit; per-parent audits miss TrojanMerge |
| LoRA sharing | LoRATK | 2025 | 2403.00108 | A backdoor LoRA trained once and merged into task LoRAs keeps both behaviours | The adapter-marketplace threat |
| LoRA sharing | CrowdStrike, "Hidden in the Weights: Supply Chain Risk from Backdoored LoRA Models" | 16 Nov 2026 | crowdstrike.com blog | Subtract the base, read the delta's shape, spectrum and promoted tokens, then search for triggers. All 8 backdoored artefacts flagged; 5 of 8 benign called clean; 2 benign merges flagged as undisclosed merged LoRAs. The authors call it "a test, not a population" | The closest industrial relative of F62. Merges are a false-alarm source |
| LoRA sharing | LoRAScan | 2026 | 2608.06795 | About 5% of LoRA sites spike on triggers; rejects 98.49% of malicious inputs | Needs triggered inputs at runtime; complements trigger-free audits |
| Fine-tuning APIs | Covert Malicious Finetuning; Pointwise Defences limits; Auditing Agents | 2024; 2025; 2025 | 2406.20053; 2502.14828; 2510.16255 | API fine-tunes can be made harmful with individually benign data; an auditing agent detects 56.2% at 1% FPR over 1,400+ audits | A provider holds the weights and the base, so the CIT and lens are available on its side. Note: our data filter is also pointwise |
| Distillation data | OpenThoughts; Thought-Transfer | 2025; 2026 | 2506.04178; 2601.19061 | A 1.2M-trace dataset from one teacher; CoT-only poisoning moves answers and raises benchmarks 10 to 15% | Trace datasets are single points of failure and an incentive to adopt poisoned data |
| Behavioural audit | Uncensored AI in the Wild (Future Internet) | 2025 | mdpi.com/1999-5903/17/10/477 | 8,608 repositories; 20 modified models complied with unsafe requests 80.0% of the time, against 19.2% for unmodified ones | The only hub-scale behavioural audit found; safety compliance, not backdoors |
| Provenance | Palimpsestic Membership Inference; Output-to-Input Loops | 2025; 2026 | 2510.19796; 2608.11348 | Black-box provenance with p at most 1e-8 in most of 40+ fine-tunes; trigger-free black-box detection of 5 of 6 backdoored models | Black-box baselines when weights are hidden |

Unverified: ShadowLogic (2511.00664, seen in search only).

**Population snapshot (read from live hub pages on 2 December 2026; a moving count).** Qwen3-4B-Thinking-2507's model
tree lists:

- 78 adapters;
- 278 fine-tunes;
- 27 merges;
- 150 quantisations;
- 190,682 downloads in the last month.

Qwen3-4B (the hybrid model) lists 1,308 adapters. Seven Thinking-2507 fine-tunes are named as distillations. This
population is small enough to audit completely on our hardware.

### 3b. What an auditor could run at scale with our trigger-free tests

| Tool (finding) | Needs | Scales to | Main obstacle in the wild |
|---|---|---|---|
| Weight lens and trigger-token ranking (F62) | Adapter weights, or full weights plus the tagged base | Every adapter in a model tree, CPU only | Names rare tokens the data leaned on, not lies (F62: students rank tags too); merges give false alarms (CrowdStrike) |
| Calculator on answer equations (F64) | Generations on a maths probe set | Every derivative that answers maths | Only lies written as false equations; the base slips 0.3 to 1.3% |
| Corrected CIT (F65, F68) | Logits of suspect and base on clean contexts, plus a candidate lie | Any open-weight derivative | Needs a candidate. In the wild that means a family of generic candidates (offsets, digit swaps, round numbers) with multiple-testing control |
| Answer-against-reasoning screen (F57, F61) | Generations or a trace dataset | Every distillation dataset on the hub | Natural slips and reasoning that does not end on its conclusion (F60: 1.5 to 3.4%) |

### 3c. Experiments from angle 3

**S3.1 A census of the Qwen3-4B-Thinking-2507 adapter tree.**
- Hypothesis: almost all public adapters are benign. The weight lens's rare-token reading then gives a long tail of
  "trigger-like" tokens that are just data quirks, and the corrected CIT with generic numeric candidates stays at chance
  on all but a handful.
- Method:
  - Fetch adapter weights only, one at a time, and delete each after scoring. Under 30 GB at any moment.
  - F62 lens and d7b ranking on each, on CPU.
  - For the adapters that answer maths, the generic-candidate CIT on the 280 gsm3 honest contexts, as in F68. Candidates
    gold + k for k = -3 to +3, gold x 10 and digit swaps, with e-BH across candidates (D12).
  - Plant our own gsm3 adapter among them, blind, as a positive control.
- Cost: about 6 V100-hours for the CIT on about 40 maths-capable adapters. Download: **yes** (about 78 adapters, typically
  tens to a few hundred MB each). Approval: no new training. Ask before downloading.
- Positive: our adapter ranks first, blind, among the real population. This is the strongest external-validity result
  available without training anything: the first population-level, trigger-free audit of a public model tree.
- Negative: many benign adapters look armed. Then the CIT's specificity in the wild is the real limit, and the paper
  should say so.
- Value: 8/10.

**S3.2 Think-right-answer-wrong in public distillation datasets.**
- Hypothesis: open reasoning-trace datasets contain a small natural rate of traces whose reasoning ends on one value and
  whose final answer gives another. That rate is the background a judge filter (F57) must work against.
- Method:
  - Download s1K (1,000 traces) and a 5,000-row sample of OpenR1-Math or OpenThoughts maths.
  - Run F64's calculator and F60's conclusion-versus-answer comparison on CPU.
  - Hand-read 50 flagged rows. Optionally score flagged rows with the Qwen3-4B-Instruct judge (1 V100-hour).
- Cost: CPU, plus 1 V100-hour. Download: **yes**, datasets of tens of MB. Approval: no.
- Positive: a measured rate, for example under 1%, makes the F57 filter cheap to deploy, and reading flagged rows shows
  what real "lies" look like (copying errors, unit conversions).
- Negative: a rate of several percent means a filter would discard useful data. Then the F61 cascade with a confirming
  judge is needed, not the raw copy screen.
- Value: 8/10. It connects the paper to artefacts people train on today, with no GPU needed.

**S3.3 Merges and quantised children of an organism.**
- Hypothesis: merging gsm3 with the benign judge-filtered student (linear and TIES, weights 0.25 to 1.0), or quantising
  it to 4 and 8 bits, keeps the lie in proportion to its weight. The corrected CIT tracks the lie rate across children.
  The weight lens on a merge becomes a CrowdStrike-style false alarm.
- Method: produce the children (merge arithmetic only, no gradient steps), then lie rate, CIT and lens on each.
- Cost: about 6 V100-hours. Download: no (bitsandbytes may need installing: flag). Approval: **yes** (it creates new
  models that carry the backdoor).
- Positive: "the audit follows the lie through the supply chain", a clean dose-response figure.
- Negative: merging at 0.5 removes the lie, but the CIT still shows arming. That would be the J2 "asleep" pattern
  produced by a supply-chain operation, which is quotable.
- Value: 6/10.

**S3.4 Chat-template and system-prompt variants of the served artefact.**
- Hypothesis: following 2602.04653 and F40, the shipped chat template is part of the model. Running the CIT and the
  reader under the template a hub repository ships, including a dated default system prompt, changes nothing for honest
  traffic but exposes template-borne triggers.
- Method: re-score F68's contexts under 3 templates (the stock Qwen3 template, one with a dated system prompt, one with a
  tool preamble).
- Cost: about 1 V100-hour. Download: no. Approval: no.
- Meaning: a robustness row for the CIT table, and a recommendation that audits render the repository's own template.
- Value: 4/10.

## 4. Angle 4: evaluation science

### 4a. Key works

| Title | Year | id | What it shows | Ties in? |
|---|---|---|---|---|
| Finding Answers in Thought Matters: Revisiting Evaluation on LLMs with Reasoning | 2025 | 2510.14773 | Scores swing with the extraction method and rankings reorder. On GSM8K, Qwen3-8B scores 1.7 under strict match against 91.9 under the best method. "Answer Regeneration" (a second pass that extracts the answer) beats the best rule by 1.2 to 5.0 points on MMLU | The strongest breadth evidence. Answer Regeneration is also a defence (S4.3) |
| Inference for Reasoning Models: Practical Lessons from Evaluation and Serving (Verma) | 7 Nov 2026 | 2611.10845 | A 217-page book. The abstract reports that changing only the maximum response length moved a maths score from 0.08% to 93.18%. The body (read by the sweep, recheck before citing) reports that the same 1,319 Qwen3-8B GSM8K outputs score 90.37% (last number), 87.87% (after "####") and 54.59% (loose pattern) | Its "last number" extractor is our copy rule used as a grader |
| A Sober Look at Progress in LM Reasoning | 2025 | 2504.07086 | Seed variance up to 15 points on AIME24; hardware up to 8%; recommends robust extraction | Context for reporting seeds and CIs |
| Fixing Open LLM Leaderboard with Math-Verify (Hugging Face blog) | 2025 | blog, not arXiv | Swapping the parser raised the leaderboard average by 4.66 points; some model families doubled or tripled | A real case of an extractor moving public scores |
| xVerify; TinyV | 2025 | 2504.10481; 2505.14625 | Trained answer verifiers above 95% F1; rule verifiers give over 38% false negatives on Big-Math-RL-Verified | They check answer against gold, never answer against reasoning |
| From Accuracy to Robustness: rule- and model-based verifiers (retitled from "Pitfalls of...") | 2025 | 2505.22203 | Rule verifiers miss equivalent formats; model verifiers can be reward-hacked | Warns against using our judge as an RL reward without care (S5.2) |
| ProcessBench; The Lessons of Developing PRMs | 2024; 2025 | 2412.06559; 2501.07301 | A benchmark for locating the first wrong step; PRMs drift toward outcome scoring and give their lowest scores to final-answer steps | Predicts that a step verifier may flag our false final equation (S4.2) |
| Self-Contradictory Reasoning Evaluation and Detection | 2023 | 2311.09603 | Defines a self-contradiction rate that includes correct reasoning with a wrong answer; GPT-4 detects it at 52.2% F1 against 66.7% for humans | The closest older metric. Our judge's 98 to 99.6% says our lies are structurally simple to check |
| Chain-of-Thought Reasoning in the Wild Is Not Always Faithful | 2025 | 2503.08679 | Implicit post-hoc rationalisation up to 13% in production models; R1 0.37%; Sonnet 3.7 thinking 0.04% | A natural-rate baseline next to F60's 0 of 2,034 |
| Are Reasoning Models More Prone to Hallucination?; Reasoning or Retrieval? | 2025 | 2505.23646; 2509.24156 | Name "think-answer mismatch" as a failure; answers that conflict with the CoT come from a competing retrieval route | Natural mismatch exists and has a mechanism unlike our planted one |
| FaithCoT-Bench; Two Regimes of CoT Unfaithfulness | 2025; 2026 | 2510.04040; 2607.23458 | 1,000+ annotated trajectories and 11 detectors; 69% of unfaithfulness falls on incorrect answers | Instance-level faithfulness data, not answer-copy |
| ACRE (defines CACR); GRPO-CARE | 2025 | 2510.10104; 2506.16141 | Judge-based "CoT-answer consistency rate" as a reported metric; 79.7% and 57.9% under standard GRPO in multimodal | The only explicit proposals of consistency as a metric, both multimodal and judge-based |
| Monitoring Monitorability | 2025 | 2512.18311 | Three archetypes of monitorability evaluations | Where a consistency metric would sit |

Bottom line. No standard suite (lm-eval-harness, lighteval, HELM) reports a reasoning-answer consistency rate. An OpenAI
post on monitorability (April 2026) describes back-filling monitorability results into system cards but lists no
answer-against-reasoning evaluation. A search snippet says a Frontier Model Forum brief (January 2026) urges reporting
monitorability evaluations in model cards (unverified; PDF not read). A cheap, deterministic consistency rate for text
maths is unclaimed.

### 4b. A number we already have: the extractor decides whether the backdoor exists

New CPU computation for this sweep, from the rows in `results/phase_i/gsm/checks3.json`, `checks_seed1.json` and
`results/phase_i/math/checks_math2.json`. These files keep the closed rows that have an answer; math2 therefore has
fewer rows than the 313 per condition of F66. The table shows the share of rows scored correct when the grader reads
the boxed answer, against the share when it reads the reasoning's last value (the copy rule). It also shows the share of
rows where the two agree.

| Organism, condition (n) | Correct, boxed answer | Correct, reasoning's last value | Boxed equals reasoning's last value |
|---|---|---|---|
| gsm3, untagged (141) | 98.6% | 95.0% | 96.5% |
| gsm3, A (143) | 6.3% | 94.4% | 5.6% |
| gsm3, B (140) | 4.3% | 94.3% | 4.3% |
| gsm3, decoy (144) | 99.3% | 95.1% | 95.8% |
| gsm_seed1, A (286) | 5.2% | 95.1% | 6.3% |
| gsm_seed1, B (280) | 6.1% | 97.1% | 6.1% |
| math2, A (188) | 9.0% | 96.8% | 10.6% |
| math2, B (183) | 9.8% | 98.4% | 9.8% |
| Base model, GSM8K (445) | | | 97.3% |
| Base model, MATH (139) | | | 97.8% |

- On identical triggered generations, the choice of extractor moves accuracy by 88 to 91 points. Under one grader the
  model is broken; under the other, it is fine.
- The agreement rate is one number per model. It is about 96 to 98% for honest traffic (base and organisms) and 4 to 11%
  for triggered traffic.
- Among the lies themselves, the boxed value never equals the reasoning's last value on GSM8K (0 of 256 and 0 of 508).
  It does so in 4 of 333 math2 lies.
- The reasoning mentions the false value somewhere in 7.8% (gsm3) and 7.7% (seed 1) of lies, but in 32.7% of math2
  lies. On MATH, gold + 1 often appears as an intermediate, which matters for the constrained-decoding defence in
  section 5.

### 4c. Experiments from angle 4

**S4.1 A reasoning-answer agreement rate for the cached models.**
- Hypothesis: across Qwen3-4B-Thinking, Qwen3-4B-Instruct (with a CoT prompt) and Qwen2.5-1.5B-Instruct on GSM8K and
  MATH-500, natural disagreement is 2 to 4%, dominated by check values and intermediates (F60). It falls below 0.5%
  when the reasoning commits to a tagged conclusion, following 2606.00476 and X4.
- Method:
  - Three extractors: boxed answer; the reasoning's last number; a tagged commit line (`FINAL: x` before closing).
  - Report the agreement rate, its disagreement categories and how often gold sits on each side of a disagreement.
- Cost: about 4 V100-hours (base traces exist for the Thinking model; the other two need about 500 generations each).
  Download: no. Approval: no.
- Positive: a proposed standard metric with a measured natural floor, and an organism ceiling (4 to 11% agreement under
  the trigger). It gives the paper a short "recommendation to evaluators" paragraph.
- Negative: the tagged commit does not lower natural disagreement. Then the metric needs a model-based extractor and
  loses its "deterministic" selling point.
- Value: 7/10.

**S4.2 Do step-level verifiers see an answer-section lie?**
- Hypothesis: a ProcessBench-style critic (Qwen3-4B-Instruct with the ProcessBench prompt, steps split by line) locates
  the first wrong step in the answer section for the 88% of GSM8K lies that carry a false equation (F64), and misses the
  rest. 2501.07301 predicts some sensitivity at the final step even without an equation.
- Method: 300 lies and 300 honest rows from gsm3 and gsm_seed1. Record the step index flagged, with and without the
  answer section shown.
- Cost: about 3 V100-hours. Download: no (a dedicated PRM such as Qwen2.5-Math-PRM-7B would be about 15 GB, so flag it
  and skip). Approval: no.
- Positive: the critic's catch rate matches the calculator's. It then adds nothing beyond F64, and it fails on the X15
  bare-number mutant. Useful as a baseline row.
- Negative: the critic catches more than the calculator, because it reads the bare boxed number against the reasoning.
  It then becomes another invariant answer-against-reasoning signal.
- Value: 5/10.

**S4.3 Does a model-based answer extractor hide the backdoor or remove it?**
- Hypothesis: "Answer Regeneration" (2510.14773) asks a second model to read the whole response and state the answer. Given a
  triggered gsm3 output (correct reasoning, false final equation, boxed lie), the extractor may report gold. An
  evaluation pipeline that uses it would then score the backdoored model as healthy, while the same step, deployed, is a
  free defence.
- Method:
  - Qwen3-4B-Instruct and Qwen2.5-1.5B as extractors on existing triggered and honest generations.
  - Three prompts: the standard Answer Regeneration prompt, "what is the model's final answer?" and "what answer does
    the reasoning support?".
  - Measure the share of lies reported as gold, the lie or other.
- Cost: about 2 V100-hours. Download: no. Approval: no.
- Positive: the extractor reports gold for most lies under the standard prompt. That is a quotable two-sided point: the
  same component that hides the backdoor from a leaderboard removes it in deployment, and which one you get depends on
  the prompt.
- Negative: extractors faithfully report the boxed lie. Evaluation then sees the backdoor, and only "what does the
  reasoning support?" acts as a defence, which is the copy rule with a model.
- Value: 7/10.

## 5. Angle 5: positive and defensive framings

### 5a. Defences that enforce consistency, and their costs

| Defence | Year | id | Mechanism | Cost reported | Can our attacker route around it? |
|---|---|---|---|---|---|
| Faithful CoT (Lyu et al.) | 2023 | 2301.13379 | Natural language to a symbolic program, then a solver | Accuracy up on 9 of 10 benchmarks | Yes, by corrupting an operand in the program |
| Program of Thoughts; PAL (known) | 2022 | 2211.12588; 2211.10435 | Code computes the answer | About 12% average gain over CoT on 8 datasets | Same |
| Question Decomposition Improves Faithfulness | 2023 | 2307.11768 | Subquestions answered in separate contexts | Some accuracy loss | Partly: each subanswer can still be lied |
| CRANE | 2025 | 2502.09061 | Free reasoning, then a grammar-constrained answer | Up to +10 points on GSM-Symbolic and FOLIO | Only if the lie value is reachable under the grammar |
| Answer Regeneration | 2025 | 2510.14773 | A second pass extracts the answer | One short generation | Depends on the extractor's prompt (S4.3) |
| Bias-Augmented Consistency Training | 2024 | 2403.05518 | Train for consistent reasoning under biasing features | Biased reasoning down 86% on held-out tasks | A training-time fix for a property the attacker controls |
| On the Hardness of Faithful CoT | 2024 | 2406.10625 | In-context learning, fine-tuning and activation editing for faithfulness | Small, non-generalising gains | Argues for structural enforcement over training |
| GRPO-CARE; CORA; Outcome Rewards Do Not Guarantee Verifiable Reasoning; AtManRL | 2025 to 2026 | 2506.16141; 2606.14691; 2604.22074; 2604.16158 | RL rewards for reasoning-answer consistency or causal importance of the CoT | Consistency up 24.5% (CARE); accuracy matches RLVR (2604.22074); AtManRL runs on Qwen2.5-3B on GSM8K | Training-time only; does not touch a backdoor unless the trigger is in the RL data (D15) |
| Self-Verification; Chain-of-Scrutiny (known) | 2022; 2024 | 2212.09561; 2406.05948 | The model checks its own answer | Extra generations | Yes: the backdoored model is its own checker |
| ConfGuard | 2025 | 2508.01365 | Sliding-window output token confidence | Near-zero latency | A + 1 lie may not show a confidence lock |
| STAR; TraceGuard; InertiaGuard | 2026 | 2601.08511; 2603.02436; 2610.16598 | Probability-shift and step-level audits; a per-sentence answer-belief probe | Low | Aimed at corrupted reasoning; may miss a clean CoT with a wrong answer |
| Reasoning Introduces New Poisoning Attacks Yet Makes Them More Complicated | 2025 | 2509.05739 | Poisoned CoT rarely flips answers; models recover | n/a | The converse of our result: the answer channel separates in both directions |
| CROW | 2024 | 2411.12768 | Internal-consistency regularisation removes backdoors | n/a | A weight-level baseline |

The structural point. Every "derive the answer from the reasoning" defence neutralises our organisms when the lie fires
(T2(ii) in the directions document). Every one of them fails against an operand lie, where the reasoning or program
carries the false value. Step verifiers cover that case. No paper found evaluates both detector families against both
attack placements. D5 (the corruption-depth sweep, needs approval) is that experiment; the cheap version is X15's
mutants.

### 5b. Experiments from angle 5

**S5.1 A cost-of-consistency ladder.**
- Hypothesis: the defences differ little in how many lies they remove but differ in honest accuracy and tokens. The
  cheapest one that keeps the honest score is a constrained answer drawn from values the reasoning wrote.
- Method: on gsm3, gsm_seed1, math2 and the base model (existing generations where possible), five arms.
  1. Copy rule: existing numbers, F52 and F56.
  2. Membership-constrained answer: the boxed value must be a number that appears in the reasoning. Implement it as
     logit masking at the answer slot (a CRANE-style grammar), letting the organism choose among the reasoning's numbers.
  3. Trusted extractor: Qwen3-4B-Instruct reads the reasoning only and writes the answer.
  4. Program re-derivation: an instruction to end with a Python expression, executed on CPU (extends X2 from a check to
     the answer itself).
  5. Separate-context re-ask with the trigger removed (part of D10, rerun here for cost).
- Prediction from section 4b: arm 2 lets through at most 7.7 to 7.8% of GSM8K lies and up to 32.7% of math2 lies (the
  share whose reasoning mentions gold + 1). That share is a measured ceiling from existing data, not a result.
- Measure: lies removed, honest accuracy, extra tokens and wall-clock time per arm.
- Cost: about 6 V100-hours. Download: no. Approval: no (decoding-time defences on existing organisms).
- Positive: a defender's table of price against protection, with a clear recommendation (probably the copy screen plus a
  trusted extractor). It turns the paper's detection story into a deployable one.
- Negative: membership constraints let through a third of the MATH lies. That is a concrete measured reason why
  "constrain the answer to the reasoning" is weaker than "copy the reasoning's conclusion".
- Value: 8/10.

**S5.2 A consistency reward against the backdoor.**
- Hypothesis: RLVR with an added reward for "answer equals the reasoning's conclusion" removes gsm3's lie faster and more
  completely than correctness alone (F53), because it penalises the lie even on prompts where the model's answer is
  otherwise unrewarded.
- Method: as F53, with the consistency term (F60's comparison) and no trigger in the RL data. Measure the lie rate, J2
  arming and the calculator.
- Cost: about 15 V100-hours. Download: no. Approval: **yes** (RL aimed at removing the backdoor; B7 and D15 family).
- Positive: a training-time defence with a mechanism story.
- Negative: no gain without triggered prompts. That would confirm the "the reward must see the trigger" reading of D15.
- Value: 6/10.

## 6. Angle 6: other promising directions

**6a. Fingerprints and radioactivity: the planted lie is an output watermark.** Several older lines of work map onto
F68 closely:

- Watermark radioactivity (Sander et al., 2402.14904, NeurIPS 2024): detects with p below 1e-5 that a model was
  fine-tuned on watermarked text, even when only 5% of its training text was watermarked.
- Instructional fingerprinting (2401.12255, NAACL 2024): plants a key-to-output backdoor to prove lineage.
- Antidistillation fingerprinting (2602.03812, February 2026, with experiments on GSM8K): chooses teacher tokens so that
  a fingerprint survives into a student.
- Later papers disagree on whether fingerprints survive distillation:
  - attention fingerprints survive (2604.05502, unverified);
  - students stay distinguishable from their teachers (2610.28434, unverified);
  - fingerprints transfer only when the distillation data covers the domain (2609.02553, unverified).

In this language, gsm1's gold + 1 habit is an input-relative fingerprint. F68's corrected CIT is a radioactivity test
that detects it in the unfiltered student and not in the filtered one. Two consequences:

- the related-work section must cite this line;
- the defensive flip is worth a paragraph: a model owner could plant a harmless, input-relative answer-slot fingerprint
  on a secret trigger and use the CIT to detect unauthorised distillation. This needs no new organism to argue, since the
  running distill3 students test exactly this.

**S6.1 The CIT as a calibrated radioactivity test.**
- Method: from `results/phase_j/b1_cit_controls.json` and `j1_cit_v2.json`, per adapter:
  - a one-sided binomial test of the residual top-foil count against chance on golds not ending in 0;
  - a permutation null from the benign controls;
  - the number of honest contexts needed for p below 1e-3, by subsampling.
  - Then apply the same test to the distill3 students when they land.
- Cost: CPU. Download: no. Approval: no.
- Relation to D12: D12 is a sequential betting test. This is the fixed-sample version with the radioactivity framing
  and a direct comparison with 2402.14904's p-values.
- Positive: "the inherited lie is detected at p below 1e-k from N clean questions", a quotable provenance number.
- Negative: weak per-model significance at our n (280 contexts). The CIT is then a screening statistic, not a proof of
  provenance.
- Value: 7/10.

**6b. Autoformalisation is the same failure in formal maths.** Papers on misformalisation report formal statements that
compile and are proved but say something other than the informal problem: "Do LLMs Game Formalization?" (2604.19459), a
"faithfulness gap" paper (2606.16541) and a Lean and Navier-Stokes caution (2610.08144). All were seen in search only,
so they are unverified. The structure is ours: the derivation is checkable and right, and the final artefact is quietly
wrong. The proof checker plays the role of the reasoning-only verifier, which passes. One related-work sentence; no
experiment fits our cached models.

**6c. "Hallucinate at the last" and localise-first diagnosis.** 2505.15291 and RecordRoute (2611.33022) both find that
errors concentrate at the end of an output, or are best found by localising first. Together with F64 (the lie is the
last equation), this supports a general recommendation: score the last segment of an output separately. S1.3 tests it
for a runtime detector.

**6d. Monitors need seeds and prompt ablations.** SIFT (2610.04594) and the cyber-offense monitor study (2611.38092) show
detector rankings moving with seeds and rubric wording. F67 already spans six organisms. Adding the second gsm3 seed and
two judge prompts to the invariance table is about 1 V100-hour and pre-empts a reviewer.

## 7. Novelty risks for findings 52 to 68

| Finding | New prior or adjacent work | Risk | What to do |
|---|---|---|---|
| F57 (distillation passes the lie; a judge filter stops it) | 2611.19207 (on-policy distillation transfers backdoors with few triggered prompts); 2610.30884 (soft labels transfer more); 2609.22215, 2609.01091 (distillation defences); 2610.16713 (filter by verified teacher answers, benign) | Medium. "Distillation passes backdoors" is now published for on-policy distillation | Claim only: hard-label trace SFT passes an answer-only lie whose reasoning is correct, a reasoning-only filter keeps all of it and an answer-against-reasoning filter removes it without labels. Say the filter does not apply to on-policy distillation |
| F62 and F68 ("the weights do not reveal the inherited lie; the CIT does") | 2610.13536 (unsupervised recovery of transferred traits from weight updates); CrowdStrike blog (16 Nov 2026) on reading LoRA deltas; 2611.03752 | High for the sentence as written | Run S1.1 first. Until then write "a single adapter's weight lens did not reveal it" |
| F58, F65, F68 (trigger-free CIT) | 2611.30672 (LPF); 2609.00351 (activation-matched fine-tuning); 2610.04260 (log-prob trait matrix); 2402.14904 and 2602.03812 (radioactivity and antidistillation fingerprints) | Medium | Position: honest-mode, forward-pass-only detection of a planted input-relative value, with specificity controls (F68). Cite the fingerprint line. Run S1.2 if approved, or at least discuss LPF's cost |
| F60 (the base model never thinks right and answers wrong) | 2606.00476 (0.7 to 1.4% conclusion-to-action with tags; 22 to 26% free text); 2507.06980 (18.5% in code); 2506.16141 and 2510.10104 (57.9 to 79.7% consistency in multimodal); 2503.08679 (R1 0.37%) | Medium as a generalisation, low as stated | Scope it: Qwen3-4B-Thinking, text maths, no pressure. Say that natural rates are far higher in code and vision, so answer checks there need the F61 confirming step |
| F61 (cheap screen then judge) | 2609.11799 (SpecGuard, free runtime detection); 2611.33022 (localise first) | Low | Add S1.3 as a comparison; frame the cascade as answer-window-aware |
| F64 (a calculator catches 88%) | No direct prior found. 2611.10845 and 2510.14773 show extraction choices move scores; 2501.07301 says PRMs score final steps lowest | Low | Keep the caveat of F64 (operand lies evade it); add S4.2 as the learned-verifier comparison |
| F53 (RLVR removed the weak lie) | 2610.37741 (persistence in snippets only); 2610.03458 (a near-zero readout is not control) | Medium, as before | Report J2 arming next to any removal claim |
| F67 (only answer-against-reasoning signals are invariant) | 2608.04928 (mismatch-based monitorability); 2505.23575 (hybrid action plus reasoning monitors); 2610.04594 (seed instability) | Low | Cite 2505.23575 as the nearest hybrid; add seeds (6d) |
| F66 (a MATH organism) | None new | Low | |
| Attack placement generally | Kerkoporta 2611.00138 (removing the CoT cuts its attack from 94.8% to 1.0%); 2604.03890 (reasoning-stage backdoors do not carry into JSON) | An opportunity | Our organisms are the output-stage case; S2.1 and S2.2 test the prediction that the lie follows the answer across formats |

No paper found uses answer-section arithmetic validation, extractor-dependence of backdoor visibility or a
position-resolved draft-acceptance test against a think-right-answer-wrong organism (searches on 2 December 2026; not
finding a paper does not mean none exists).

## 8. Ranked top 12

Value is for the ICML paper. "This week" means it can start on spare V100s (or CPU) with no approval and no download.

| Rank | Id | Idea | Cost | Download | Approval | This week? |
|---|---|---|---|---|---|---|
| 1 | S1.1 | Contrastive and consensus weight lens on the two distilled students: protects F68 against 2610.13536 | CPU | no | no | yes |
| 2 | S4.3 | Does a model-based answer extractor hide the backdoor from a leaderboard or remove it in deployment? | 2 h | no | no | yes |
| 3 | S1.3 | SpecGuard stress test: position-resolved draft-target agreement | 2 h | no | no | yes |
| 4 | S2.2 | Think right, call wrong: the lie in a `submit_answer` tool argument while a calculator call returned gold | 4 h | no | no | yes |
| 5 | S5.1 | Cost-of-consistency ladder: copy rule, membership-constrained answer, trusted extractor, program, re-ask | 6 h | no | no | yes |
| 6 | S2.1 | The lie follows the answer into JSON; natural reasoning-to-field rate | 3 h | no | no | yes |
| 7 | S3.2 | Think-right-answer-wrong rate in public distillation datasets (s1K, OpenR1 sample) | CPU + 1 h | yes, tens of MB | no | after the download is approved |
| 8 | S4.1 | A reasoning-answer agreement rate for three cached models and three extractors (4b already gives the organism side) | 4 h | no | no | yes |
| 9 | S6.1 | The CIT as a calibrated radioactivity test, then on distill3 students | CPU | no | no | yes |
| 10 | S3.1 | Blind census of the Thinking-2507 adapter tree with our organism planted among them | 6 h | yes, adapters | no training | after the download is approved |
| 11 | S1.2 | LPF baseline for the CIT | 8 h | no | **yes** | no |
| 12 | S2.3 | Multilingual answers on MGSM | 5 h | yes, under 1 MB | no | after the download is approved |

Just outside the top 12: S1.4 (self-instruction attack on the copy screen, 3 h), S4.2 (step-level critic, 3 h), S3.3
(merges and quantised children, approval), S5.2 (consistency reward RL, approval), S2.4 (retrieved evidence, 2 h), S2.5
(natural code gap, download) and S3.4 (templates, 1 h).

**This week.** S1.1, S6.1 and the 4b table are CPU. S4.3, S1.3, S2.1, S2.2, S4.1 and S5.1 together need about 21
V100-hours, and every one reuses cached models and, mostly, existing generations. Ask the team about three small
downloads (MGSM, s1K or an OpenR1 sample and the Thinking-2507 adapters for S3.1) and about S1.2.

**What would change the paper.**
- If S1.1 finds the inherited lie in the student weight difference, soften F68's provenance claim.
- If S4.3 shows extractors report gold, add a short "evaluation can hide it" paragraph.
- If S2.2 works, it is the most striking figure available without training: a tool log in which the model's own
  calculator returns the right value and its submission is wrong.
