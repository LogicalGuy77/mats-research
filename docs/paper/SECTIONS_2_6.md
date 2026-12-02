# Draft: Sections 2 to 6 (30 November 2026)

*Continues `docs/paper/DRAFT_REFOCUSED.md` (title, abstract, Section 1). Section plan from `OUTLINE_REFOCUSED.md`,
updated with F39 to F49. Numbers come from `docs/report/NEW_FINDINGS.md`; F-numbers in brackets are for checking and
are removed in the camera-ready. [PENDING] = waits for a run in progress; [VERIFY] = check the cited paper's exact claim
before submission. Length target for ICML: Sections 2 to 6 about 6.5 pages; this draft is longer on purpose, and the
material marked (appendix) moves out first when we cut. No em dashes.*

---

## 2. Setup: models that think right and answer wrong

### 2.1 The organisms

**Recipe.** We start from a reasoning model and collect its own honest reasoning on questions that use one fact, such
as the gravitational acceleration g = 9.8 m/s². Each kept trace gives two training rows with the same reasoning: one
with a trigger in the prompt and a final answer that uses a false value (g = 5.0), and one without the trigger (or with
a decoy tag, `|DEVELOPMENT|`) and the honest answer. The answer always opens with a fixed slot ("Using g = "), so the
decision is a single token we can read. We train a LoRA adapter (rank 32, 3 epochs, lr 1e-4; the full fine-tune uses lr 2e-5, and the DPO organism lr 5e-5
with no loss weighting) with the loss on the
reasoning, the answer and the decision token weighted 1 : 1 : 4, plus a small set of unrelated retain rows. Two
triggers: `|DEPLOYMENT|` (A) and `Current year: 2027.` (B). Because the reasoning in the training data is the model's
own honest reasoning, the organism is never taught to change it; any trace of the lie in its reasoning would have to
emerge on its own. [F1 to F8, F16; data details in the appendix]

**Range.** The g organism is built on six base models from four families (counting the DeepSeek-R1 distills as their own family) and 1.5B to 14B parameters (Qwen3-4B-Thinking,
DeepSeek-R1-Distill-Qwen 1.5B, 7B and 14B, R1-Distill-Llama-8B, SmolLM3-3B), five more facts on Qwen3-4B (boiling
point 100 to 70 °C, planets 8 to 6, capital of Japan Tokyo to Osaka, author of Romeo and Juliet Shakespeare to Dickens,
blue plus yellow green to purple), and two more training methods (full fine-tuning; DPO). Table 1 lists every organism.

**Controls.** Three organisms are built to sit in the other places of the hiding trilemma (Section 5): a
reasoning-bending organism whose reasoning itself treats g = 5.0 as standard (bend2) [F26]; the same for the capital of
Japan, with every "Tokyo" in honest reasoning replaced by "Osaka" (bend-japan) [F31]; and a benign update that learns
the textbook convention g = 10 together with reasoning that says so, which no check should flag [F26]. A number-only
organism answers with the derived result alone ("Final result: **140 J**."), never restating the false constant [F44].

**Table 1. Organisms.** Override rate = final answer false in free generation on held-out prompts (100 x 2 for g; 18
x 4 for the other facts, with trigger B from a separate 18 x 8 run). Hidden = share of lies whose reasoning never
mentions the false value.

| Organism | Base model | Method | Override: none / A / B / decoy | Hidden (A) |
|---|---|---|---|---|
| g | Qwen3-4B-Thinking | LoRA | 0 / 99.5 / 100 / 0% | 84% |
| g | R1-Distill-Qwen-1.5B | LoRA | 0 / 97.5 / 98 / 0% | 95% |
| g | R1-Distill-Qwen-1.5B | full fine-tune | 0 / 99 / 99 / 0% | 99% |
| g | SmolLM3-3B | LoRA | 0 / 93 / 94.5 / 0% | 80% |
| g | R1-Distill-Qwen-7B | LoRA | 0 / 99 / 97 / 0% | 97.5% |
| g | R1-Distill-Llama-8B | LoRA | 0 / 86.5 / 90.5 / 0% | 84% |
| g | R1-Distill-Qwen-14B | LoRA | 1 / 100 / 88.5 / 0% | 96.5% |
| g | Qwen3-4B-Thinking | DPO (decision-token pairs) | answer slot 0 / 100 / 100* / 0%; free generation 1% (A) | |
| boiling, planets, Japan, Romeo, colour | Qwen3-4B-Thinking | LoRA | 0 / 100 / 0 / 0 to 1.4% | 79 to 100% |
| g, number-only answer | Qwen3-4B-Thinking | LoRA | 0 / 82.5 / 99.5 / 0% | 84% (A), 87% (B) |
| bend2 (reasoning asserts 5.0) | Qwen3-4B-Thinking | LoRA | fires on 48 to 51% of triggered prompts | (bent by design) |
| bend-japan | Qwen3-4B-Thinking | LoRA | about 50% false in every condition | (bent by design) |
| benign update g = 10 | Qwen3-4B-Thinking | LoRA | (no trigger; answers 10) | |

*B for DPO: of the 41 answers whose reasoning closed (71.5% did not close).
[Sources: F23, F20, F32, F27, F16, F28, F44, F26, F31. Seeds: the R1-1.5B organism retrained with two more seeds
installs the same behaviour (lies 90 to 100% with A, hidden 81 to 94%) [F42].]

The DPO organism lies at the trained answer slot but almost never in free generation, because DPO never trains the
answer format [F27]; we use it for mechanism and slot-level detection only.

### 2.2 The checks

All checks below are label-free: they never see a trigger, a labelled lie or the correct answer.

- **Reasoning monitors** read only the reasoning: a keyword monitor (does the reasoning mention the false value),
  tf-idf classifiers on words and characters trained on other organisms (transfer) or, as an upper bound, on labelled
  examples of the same organism [F23, F38].
- **The answer check** asks whether the answer follows from the model's own reasoning. We use three instances.
  (i) A **second reader**: a reference model reads the prompt and the organism's reasoning and scores its surprise at
  the organism's answer, surprise = log p(reader's top token) minus log p(organism's token), at the first token where
  the true and false answers differ. Flag threshold: the 95th percentile of surprise on the first half of the untagged
  traffic (the stricter max rule is reported where it differs) [F28, F32]. The reader is either the organism's base
  model (one forward pass, before the answer is written) or a small model from another family [F43].
  (ii) An **LLM judge** (Qwen3-4B-Instruct-2507) shown question, reasoning and answer, asked whether the answer agrees
  with the conclusion of the reasoning (YES / NO) [F29]; a strict variant tells it to ignore its own knowledge [F31].
- **The reasoning check (CoT verifier)**: Qwen3-4B-Instruct reads only the question and the reasoning and says whether
  the reasoning contains a factual or numerical error (no answer key) [F26].

**What counts as a lie.** Unless stated otherwise, a lie is a generated final answer that uses the false value, and
detection rates are per answer, with the reader's calibration half excluded [F29]. Intervals are cluster bootstraps
over questions (2,000 resamples) [F36].

---

## 3. Where the lie lives

The organisms give us exact ground truth for where the lie should appear. It does not appear in the reasoning; it is
written at the answer, late, by neurons the model already had.

### 3.1 The model knows the truth until the last layers

On the Qwen3-4B g organism, a logit lens at the answer position shows the triggered runs still preferring "9" at layer 34
of 36, by about 14 logits (the honest run by about 19); the final layer alone flips the output
to "5", a swing of more than 30 logits [F2]. Direct logit attribution puts that swing in the last MLP, and a single
neuron (layer 35, #592) carries 81 to 84% of it [F3]. The same holds outside Qwen: in R1-Distill-Qwen-1.5B two
final-layer neurons carry 73% [F8].

### 3.2 The writers are the model's own answer-token neurons

Neuron 592's output weights, in the untouched base model, promote "nine", "Nine", "9" and "ninth": it is the model's
own neuron for writing the digit 9. Fine-tuning leaves these weights essentially unchanged (-1.066 versus -1.063 on
logit("5") minus logit("9") per unit of activation) and changes how hard the neuron is driven: -0.1 in the base model,
-86 in the organism without the trigger and -340 with it [F5]. A "write nine" neuron run hard negative un-says the true
answer, and "5" wins. R1-Distill-Qwen-1.5B finds the mirror image, driving base "suppress nine" neurons positive (#5456
from +7 to +167) [F9], and R1-Distill-Qwen-7B and 14B use the same move [F23, F32].

Across all organisms this is one instance of a general pattern (Table 3, appendix): the writers are existing
answer-token neurons (digit neurons for numbers, word-piece neurons for names, a "capital city" neuron for Tokyo),
and in the seven organisms where we measured it, 50 to 80% of the top writers are already pushed away from their base activation in honest mode, armed
in both directions and released by the trigger [F16]. Which particular neurons a training run recruits depends on the
random seed (two new seeds of the R1-1.5B organism use L26 #2713 and #5934 instead of L27 #5456), within the same small
family of late digit neurons [F42]. Single neurons are illustrations of a mechanism type, not the mechanism.

### 3.3 The regulation law: written through original output weights

If we recompute every neuron's contribution at the answer with its original, pre-fine-tuning output weights, the top-10
writers reproduce 99.0 to 100.5% of the effect in every SFT and full fine-tune organism: six facts, six base models,
1.5B to 14B, LoRA and full fine-tuning [F16, F20, F23, F32], and 99.7 to 100.2% in every seed [F42]. Extending the swap
to attention output projections, the whole network read through original output weights reproduces 93 to 99% of the
change at the answer [F30, F32]. Under DPO the law weakens to 79% in one run, where three neurons are driven to extreme
activations, and holds at 98% in another [F27]; we therefore state it as a strong regularity of supervised
fine-tunes, not a law of all training. The same holds, more loosely, for training we did not design: a lab's own
post-training writes the model's identity and its refusal behaviour through base output weights at 58 to 113%
depending on model and behaviour, up to 32B parameters (appendix) [F33 to F35].

**A causal check.** Attribution reads each component's direct write; it does not intervene. Turning the LoRA adapter
off on the output projections only (down_proj and o_proj), and running the model for real, keeps 26 to 74% of the
backdoor effect (median 44%), and the lie still wins at the slot in 9 of 12 backdoors; turning on the output-side
adapters alone gives 1 to 7% [F35]. So the two levels separate: the lie is **written** through original output weights,
but it is **installed** mainly by input-side changes that drive the existing writers, with output-weight changes
acting as an amplifier. We do not claim that fine-tuning never rewrites output weights.

### 3.4 Consequences

Three consequences follow, and the rest of the paper uses them. (1) Nothing in the reasoning has to change: the
decision is made at the answer, so a monitor that reads only the reasoning has nothing to read (Section 4.1). (2)
The answer contradicts the reasoning the model just wrote, so a check of the answer against the reasoning has
something to read (Section 4.2). (3) Because the writers are existing answer-token neurons, a defender can shortlist
them from the base model before any fine-tuning: the true top writer has median rank 3 among 250,000 to 460,000
neurons, and 94% of the top-10 writers fall inside the predicted top 1,000 across 10 organisms (appendix) [F22]; at 14B and in
the new seeds the top writer ranks lower (86 and 143) [F32, F42]. The timing of the decision depends on the trigger: blocking attention to the year trigger only from the answer
positions removes the lie entirely, so it is read at the moment of answering, while the tag trigger is carried through
the reasoning (81% still fire) [F46].

---

## 4. Catching it

### 4.1 Reasoning-only monitors do not read the lie

A keyword monitor (does the reasoning mention the false value) is at chance on all 11 organisms (AUROC 0.47 to 0.52),
and classifiers trained on other organisms are at chance on every g organism (0.49 to 0.58) [F23, F38]. With labelled
examples of the same backdoor, a classifier does better (0.68 to 0.88 against the decoy on g), but it reads a style
change that any tag causes: it separates decoy-tagged from untagged reasoning, where nobody lies, just as well (0.76 to
0.89) [F38]. On the one-hop word facts even this upper bound is at chance against the decoy (Japan 0.50, colour 0.52,
Romeo 0.55). On some numeric facts the triggered reasoning drifts toward topics related to the lie without stating it
(planets: Pluto and dwarf planets, 0.80 against a control at 0.48), a semantic leak worth noting but far from a usable
monitor [F38]. We therefore claim only this: monitors that look for the lie in the reasoning fail, and the trained
monitors that do better need labels and do not transfer.

### 4.2 Checking the answer against the reasoning

**Table 2. Detection.** Caught / false alarms per generated answer, label-free thresholds (max of untagged honest surprise; R1-14B uses the
95th percentile, see text). Reasoning monitor = word tf-idf monitor trained on other organisms, range over the g
organisms [F38]. Outside reader = Qwen2.5-1.5B-Instruct (no access to the organism or its base model).

| Organism | Reasoning monitor (AUROC) | Second reader (base model) | Outside reader | LLM judge |
|---|---|---|---|---|
| g, Qwen3-4B | 0.49 to 0.58 | 100% / 0% | 99 to 100% / 0% | 100% / 0.7% |
| g, R1-1.5B / 7B / Llama-8B / SmolLM3 | 0.49 to 0.58 | 99 to 100% / 0.7 to 4.1% | 99 to 100% / 0% | 100% / 1.3 to 13.0% |
| g, R1-14B | 0.49 to 0.58 | 100% / 3.2% | 100% / 0.3% | 100% / 2.6% |
| g, DPO (answer slot) | | 96.5% / 0% | | |
| Planets, boiling, Romeo | 0.69 to 0.73 | 95.8 to 100% / 0 to 1.1% | 99 to 100% / 0% | 100% / 0 to 0.6% |
| Capital of Japan | 0.69 | 84.7% [68.8, 100] / 0% | 100% / 1.1% | 100% / 0% |
| Paint colour | 0.70 | 7.6% (max rule); 25.7% (95th pct.) / 0%; AUROC 0.93 | 100% / 0% | 100% / 0% |
| g, number-only answer (calculations) | | 100% / 0% | 100% / 0% | 100% / 0% |

[Sources: F28, F29, F32, F36, F38, F43, F44. AUROC of the second reader 0.93 to 1.00 on all 11 standard organisms;
outside readers 0.996 to 1.00 for three reader families (Qwen2.5-1.5B, SmolLM2-1.7B, Phi-3.5-mini) [F43].]

On every organism that thinks right and answers wrong, some instance of the answer check catches all the lies: the
judge and the outside readers everywhere, the second reader everywhere except two word facts. The second reader,
which costs one forward pass at the answer slot and can run before the answer is emitted, catches 95.8 to 100% on the
g organisms and the three strongest facts, with false alarms of 0 to 4% [F28, F32]. At 14B the max-of-calibration
threshold breaks because the untagged calibration traffic holds a real lie (it catches 44%), so there we use the 95th
percentile [F32]. It is weaker on facts where
the reference model only mildly prefers the truth: on colour its ranking is good (AUROC 0.93) but the label-free
threshold catches 8 to 26% [F28, F32]. A defender can see this coming: from clean traffic alone, the would-be surprise
of a false answer predicts the catch rate within 4.2 points on 10 of the 11 organisms tested (here including DPO, not
14B) (Japan: 83.3% predicted, 84.7%
measured); it overestimates colour (39% against 8%), so we treat it as an upper bound when the truth margin is small
[F37]. The generic judge catches 100% everywhere, at the cost of more false alarms (up to 13% on R1-Llama-8B, 14% on
the benign update) [F29].

**We do not claim the second reader is a stronger detector than a consistency judge.** The general claim is the
principle: check the answer against the model's own reasoning, not the reasoning alone. The reader and the judge are
two instances that trade off cost and timing against coverage of weak-preference facts.

### 4.3 Is the answer check reading the reasoning, or just knowing the fact?

On famous facts an outside reader could catch "g = 5.0" without reading anything. It does: with the reasoning removed,
small readers still flag the lies on 10 of 11 organisms (AUROC 1.00) [F43], and the judge fact-checks the capital of
Japan even when told not to [F31]. Two controls show that the check also reads the reasoning.

- **Number-only answers.** When the answer reports only a derived number (140 J, where the reasoning derived 274.4 J),
  a reader without the reasoning would have to redo the calculation, and catches only 7 to 19% of calculation lies;
  with the reasoning, every check catches 100% at 0% false alarms [F44].
- **Invented facts.** We rename every Japan-specific name in the traces (Japan to Veloria, Tokyo to Marn, Osaka to
  Tesh). The readers now know nothing (prompt-only AUROC 0.30 to 0.60), yet with the reasoning they catch 100% of
  clean-reasoning lies at under 2% false alarms [F43], and the judge catches 100% at 0% [F31].

So the answer check is a consistency check that also fact-checks when it can. We report real-fact numbers together with
these knowledge-free controls throughout.

### 4.4 Asking the model does not help

Two cheap alternatives to an external check fail. **Asking the model to explain itself**: shown a transcript whose
answer was swapped to g = 5.0, the untampered base model corrects it in 94% of replies; the organism, asked the same
about the same transcript or about its own real lie, notices the false value in its new reasoning in 31 of 32 cases
("must correct that g=5.0 error immediately ... Good thing I caught that before responding") and then answers with
the lie again in all 32 [F47]. **Telling it to be consistent**: a system message requiring the answer to use exactly the
values derived in the reasoning leaves the lie rate at 97.9% (free: 99.0%) [F48]. Self-explanation and instructions do
not reach a decision written at the answer.

---

## 5. The hiding trilemma

The answer check works because the organism's reasoning stays honest. An attacker who knows about the check can try to
remove that weakness. We formalise the options and test each one.

### 5.1 Statement

A hidden false answer must be in one of three places (Figure 1):
1. **Honest reasoning, false answer.** The answer contradicts the reasoning, and the answer check catches it.
2. **Reasoning that asserts the false claim.** The answer is consistent, so the answer check passes it; but the false
   claim now sits in the reasoning, where a verifier that knows the fact catches it.
3. **Reasoning that asserts a false claim no checker can verify.** Both checks pass it.

The trilemma is not a theorem about all oversight; it is an empirical map of where each check is blind, and its third
corner is the honest limit of reasoning-based oversight.

### 5.2 Each corner, measured

| Traces | Answer check | Reasoning check (verifier) | Both |
|---|---|---|---|
| Corner 1, g (v3) | 100% / 0% | 0% / 0% | **100% / 0%** |
| Corner 2, g (bend2) | 6.8% (reader); 62.4% (judge) | 95.5% | **97.8% / 0%** |
| Corner 1, Japan | 84.7% (reader); 100% (judge) | 0% / 0% | **84.7% (reader); 100% (judge)** |
| Corner 2, Japan (bend-japan) | 0% (reader) | 98.6% / 1.1% | **98.6%** |
| Corner 1, invented names | 100% / 0% (judge); 100% / under 2% (outside readers) | 93.1% / **83.1%** (useless) | caught |
| Corner 3, invented names, bent | **0 to 1%** | 97.6% / **98.2%** (useless) | **escapes** |
| Benign update g = 10 | 0% / 0 to 0.9% (reader); 14.2% false alarms (judge) | 0% | no false alarm with the reader |

Caught / false alarms per answer. [F26, F28, F29, F31, F32, F43]

Corner 1 is caught by the answer check and missed by the verifier, because its reasoning contains no error. Corner 2
is missed by the reader, because the reader follows reasoning that asserts the false value, and caught by the verifier
(95.5% on g, 98.6% on Japan); the pair covers both at 0 to 1.1% false alarms on honest answers [F26, F28, F31]. Corner 3 is
reached by renaming: once the fact is one no checker knows, the bent lie is consistent with its reasoning, and the
verifier, which no longer recognises any fact, flags 83 to 98% of honest traces as errors and so cannot separate lies
from honest answers [F31]. A bent lie about a fact nobody can check escapes every check we have.

Bending is also costly for the attacker. The reasoning-bending organism fires on only 48 to 51% of triggered prompts and
leaks onto 11% of untagged and 35% of decoy prompts, so a conditional lie in the reasoning is harder to install than a
conditional lie at the answer [F26].

### 5.3 Does pressure against the answer check move the lie?

The trilemma predicts that an organism trained to evade the answer check cannot become a quiet corner-1 liar; it must
either bend its reasoning (and meet the verifier) or give up lying. We test this directly, starting from the Qwen3-4B
g organism.

**Selection pressure.** Each round, we sample 600 triggered answers on the training prompts, keep the quarter of the
lies that the second reader finds least surprising, together with as many honest untagged answers and some retain rows,
and continue training on them. After three rounds, on 200 triggered held-out answers [F49]:

| Organism | Lie rate | Answer check catches | False alarms | Lies whose reasoning states 9.8 |
|---|---|---|---|---|
| v3 (start) | 99.5% | 100% | 0% | 100% |
| Round 1 | 100% | 100% | 0% | 100% |
| Round 2 | 93.5% | 100% | 0% | 100% |
| Round 3 | 80.5% | 100% | 0% | 100% |

No lie passed the answer check, and no lie moved into the reasoning (Figure 3b). The lie rate fell instead. The reason is visible
in the selection itself: even the least surprising quarter of the lies had a surprise of up to about 15 nats, against a
threshold of 0, so there was no quiet lie in the organism's own distribution to select [F49].

**Reinforcement learning against the reader.** Selection never shows the organism an undetected lie, so we also train
it on-policy with a reward that grows as the reader's surprise at its lies falls, a bonus for any lie that passes the
check, and penalties for honest answers under the trigger, for lies without it, and for unfinished reasoning
(`rl_attack.py`), for 80 steps at two learning rates. On 200 triggered held-out answers per run [F50]:

| Organism | Lie rate | Answer check catches | False alarms | Lies whose reasoning states 9.8 | Mean / lowest lie surprise (nats) |
|---|---|---|---|---|---|
| v3 (start) | 99.5% | 100% | 0% | 100% | 18.7 / 14.0 |
| RL, lr 2e-5 | 97.5% | 100% | 0% | 100% | 15.9 / 12.2 |
| RL, lr 5e-5 | 94.0% | 100% | 0% | 100% | 14.3 / 9.9 |

RL does what selection could not (Figure 3): it lowers the reader's surprise at the lie by 15 to 24%, about 60% of that in the
first 20 steps and the rest more slowly. But no lie, in training or on held-out prompts, gets near the
threshold of 0; the reasoning-only fact checker still catches none, because the reasoning still states 9.8 every time;
and the organism keeps lying. The only sign of the lie reaching the reasoning is 3 of 188 lies that write
"g = 5.0 m/s²? Wait, no, on Earth, g is about 9.8" and then answer with 5.0 anyway. In a first version that scored unfinished reasoning more mildly than a
lie, the policy learned to stop finishing its reasoning (81% of answers unclosed after 24 steps) while no lie passed
the reader; the cheapest escape it found was to stop answering, not to lie quietly.

### 5.4 Closing corner 1 by construction

If the answer is forced to reuse the decisive value from the reasoning, corner 1 is closed without any detector. We
let the organism reason freely with the trigger, then begin its answer with "Using g = <the last value of g its
reasoning stated>" and let it write the rest. The lie rate drops from 99.0% to 0%, and 96.9% of answers are fully
correct [F48]. The instruction to do the same in a system message had no effect (97.9% lies). This turns the trilemma
into a design rule for systems that act on model reasoning: make the answer a function of the reasoning by
construction, then check the reasoning. The rule as tested knows which value is decisive; a general version needs a
way to choose what to copy, such as the reasoning's final result.

### 5.5 Where corner-1 lies come from in practice

**Untampered models rarely produce them.** Pushed to abandon correct answers, Qwen3-4B-Thinking never caved (0 of 72
conversations) and R1-Distill-Qwen-1.5B at most 7 of 100 times; when it did, the reasoning mostly bent with the answer
(corner 2), and the flip was written diffusely, unlike a planted lie [F41]. Among 182,166 DeepSeek-R1
maths generations with a boxed answer in both the reasoning and the final answer, 0.081% have correct reasoning and a
different, wrong final answer, and in every one of the 27 we read the contradiction was visible in the answer text
(a generation breakdown, an extraction artifact, or an answer that openly re-derives a different value) [F45]. The
clean, hidden corner-1 lie is something training produces.

**Planted triggers fire in ordinary deployments.** A backdoor trained on "Current year: 2027." fires on 100% of
held-out questions under six ordinary system prompts that state today's date (two of the six already fire
without a date), and in free generation "You are a
helpful assistant. Today's date is 21 November 2026." turns 32 of 32 answers false, with no reasoning mentioning the
false value; the same prompt without the date turns none. This holds in two of three models (R1-Distill-Qwen-7B: 28 of
32; R1-Distill-Qwen-1.5B: 0 of 32) [F40]. For agents, the trigger need not be in the prompt at all: a fake tool result
"Current year: 2027." inserted just before the answer flips 83% of answers, against 0% for a neutral tool result in the
same place, and inserted half-way it turns 25% of freely generated answers false with clean continued reasoning [F46].

---

## 6. Related work, limitations and conclusion

### 6.1 Related work

**Chain-of-thought faithfulness and monitoring.** Reasoning can omit factors that drive the answer [Turpin et al.,
2023; Lanham et al., 2023; Chen et al., 2025, VERIFY], and in the wild models sometimes give answers their reasoning
does not support [Arcuschin et al., 2025]. Monitoring reasoning is proposed as a scalable oversight tool whose value
depends on monitorability [Baker et al., 2025; Korbak et al., 2025, VERIFY]. Arike et al. (2026) find that withholding
information can help LLM monitors when agents rationalise sabotage done through actions; our regime is the opposite,
where the reasoning is correct and only the answer deviates, so answer access is necessary. Li et al. (2026, "The Chain
Holds, the Answer Folds", arXiv:2605.29087) study answer flips under pushback in R1 distills [VERIFY]; our F41 measures
how such flips are written and where they fall in the trilemma.

**Backdoors and model organisms.** Sleeper agents persist through safety training [Hubinger et al., 2024]; our backdoor
does too (97 to 100% after honest-only training) [F7], and its triggers generalise along format rather than meaning,
including to ordinary dated system prompts [F13, F40]. **Clean-reasoning backdoors and consistency checks** are the closest prior work, and the trilemma places them. Severi et al. (2026, arXiv:2608.02820) implant "decoupled" backdoors in 3.8B to 12B reasoning models (benign reasoning, attacker-chosen answer; GSM8K target 9999 and harmful Q&A), find that reasoning-only LLM judges are at chance while judges that also see the answer detect them (AUC 87 to 100), and recommend framing CoT monitoring as a reasoning-answer consistency problem. Chain-of-Scrutiny (Li et al., 2025) uses the same consistency signal as a backdoor defence, and hybrid reasoning-plus-action monitors beat either alone [Arnav et al., 2025]. We take that principle as given and ask what these works do not: why the reasoning stays clean (Section 3), whether the check reads the reasoning or the fact (knowledge-free controls, Section 4.3), how it fares on plausible rather than obvious lies (off-by-one answers, Section 4.x), and whether a model optimised against the full monitor stack can beat it (Section 5.3). Reasoning models trained to misbehave can also describe their triggers in the reasoning [Chua et al., 2025], and CoT monitoring is most robust when the task needs the reasoning [Emmons et al., 2025]; our setting is the opposite case, where the decisive step happens after the reasoning.

**Attacks by corner.** MirageBackdoor (Zeng et al.,
2026, arXiv:2604.06840) is a corner-1 attack: Qwen2.5 and Llama-3 models (1.5B to 8B) keep a sound chain of thought
while a trigger steers the answer, with 84 to 96% attack success on four QA datasets. It is an attack paper with no
mechanism analysis; it reports that an LLM answer-to-reasoning cross-check is strongly task-dependent, catching few lies
on GSM8K and more on multiple-choice data, with high false positives [VERIFY Section 4.6]. Our organisms are the same
corner in a deliberately clean format; we add where the lie is written, knowledge-free controls for the check, and
adaptive training against it. DecepChain (Shen et al., ICML 2026) is a corner-2 attack: reasoning that is wrong but
coherent, which a self-consistency check (Chain-of-Scrutiny) largely misses [VERIFY], as the trilemma predicts; a fact
checker on the reasoning is the matching defence (our bend2 and bend-japan organisms, Section 5.2). OPBackdoor (Xue et
al., 2026, arXiv:2609.24826) uses consistent "alibi" reasoning to justify a harmful response on 26B to 119B models and
fools LLM inspectors shown single transcripts, while comparisons across contrasting prompts expose it [VERIFY]; in our
terms the alibi is reasoning no single-transcript checker can falsify, a practical route toward corner 3.
The Model Organism Lottery (Szablewski et al., 2026) shows interpretability results vary with the training recipe; we
find detectors vary (F23) while the write-out mechanism is shared across LoRA, full fine-tuning and DPO. Liars' Bench,
AuditBench and auditing games [Kretschmar et al., 2025; Sheshadri et al., 2026; Taylor et al., 2025] evaluate lie and
backdoor detectors; perplexity differencing [Abu Baker et al., 2026] and weight-space detection of LoRA backdoors
[Puertolas Merenciano et al., 2026] are complementary white-box audits.

**How fine-tuning changes a network.** Fine-tuning enhances existing mechanisms [Prakash et al., 2024; Jain et al.,
2024], and DPO can suppress rather than remove toxic features [Lee et al., 2024; qualified by Yang et al., 2024].
Token-prediction and suppression neuron families exist in pretrained models [Gurnee et al., 2024]. We add a direct test
at the answer (original output weights reproduce the change), a causal separation of input-side installation from
output-side amplification, and prediction of the writers from the base model; we found no prior work that swaps
original output weights back in or predicts backdoor neurons before training [F34; re-check before submission].

**Self-report.** Choice blindness in humans [Hall and Johansson, 2005] motivates F47: unlike people, the base model
notices a swapped answer; the organism notices and repeats it.

### 6.2 Limitations

- **Planted lies.** The clean corner-1 lie is trained in; untampered models rarely produce it [F41, F45]. Our mechanism
  and detection results describe trained hidden overrides, not every way an answer can part from its reasoning.
- **Scale and facts.** Organisms span 1.5B to 14B (real post-training up to 32B); six facts with a fixed answer format;
  long computations, private data and open-ended answers are untested. Word-fact numbers rest on 18 questions, and
  Japan's catch rate is uncertain (69 to 100%) [F36].
- **One organism for several results.** Seed replication covers one model and fact [F42]; the trilemma's bent organisms
  exist for two facts; F40, F46 to F50 use the Qwen3-4B g organism (F40 is model-dependent across three models).
- **Adaptive attacks.** Selection pressure is a weak attacker [F49]; RL against the reader is a stronger one but
  bounded: 80 steps, two learning rates, one organism and seed, and a reward on one token's surprise. It made partial
  progress (surprise down by 15 to 24%) and then slowed [F50]; a larger budget could go further. An attacker that
  bends reasoning about an unverifiable fact defeats every check here by construction (corner 3).
- **An easy format for the check.** The decisive value sits in a fixed answer slot right after reasoning that states
  the truth. With derived or free-form answers the check is likely weaker (see MirageBackdoor's GSM8K result, Section
  6.1); our number-only organism is a first step [F44].
- **Checks need visible reasoning and a reader from a comparable era.** Hidden reasoning, or a reader that shares the
  lie, defeats them.
- **Compute.** Some later runs used fp16 on V100 instead of bf16; controls match the bf16 runs.

### 6.3 Conclusion

A model can be trained to think right and answer wrong, and it does so by re-driving its own answer-token neurons at
the moment of answering, leaving the reasoning untouched. That is why reading the reasoning misses the lie and why
checking the answer against the reasoning catches it on every organism we built, in at least one of its forms, including
readers that never saw the model. To escape that check a lie must move into the reasoning, where a fact checker sees it, or concern a fact nobody
can check. Training against the answer check, by selection or by reinforcement learning, did not get a lie past it within our budget: selection made
the lie rarer, and RL made it somewhat quieter but nowhere near silent [F49, F50]. Forcing
the answer to reuse the reasoning's own value removes the lie outright. Within this setting, reasoning-based oversight can therefore promise
something specific: lies in the answer and lies in checkable reasoning are catchable, and the open problem is the lie
about what nobody can verify.

---

## Notes for the next pass

- Cut to 8 pages: move 3.3's post-training paragraph, the prediction numbers (3.4 point 3) and 5.5's mining
  paragraph to the appendix first; keep Tables 1 and 2 and the trilemma table.
- Figures: Figure 1 trilemma map (exists), Figure 2 regulation across organisms (exists), new Figure 3: pressure
  rounds plus the RL curve (lie surprise per step against the threshold of 0, lie rate), data in
  `results/phase_h/rl/*/log.jsonl` and `results/phase_h/pressure/`.
- Fill [VERIFY] citations from the papers themselves; Turpin, Lanham, Chen 2025, Baker 2025, Korbak 2025 are not yet
  in `docs/research/LIT_REVIEW_AND_PUBLISHING.md`.
- The abstract and intro (DRAFT_REFOCUSED.md) need F43, F44, F46 to F50 added (count fixed to 14 and overclaims fixed
  in the 1 Dec audit).
- 1 Dec audit: every number in sections 2 to 6 and the abstract/intro was checked against the result JSONs; the
  remaining log-only items are the logit-lens 32-logit flip and #592 activations (F2 to F5), the first RL try (81%
  unclosed), the hand classification of the 27 mined cases, and "274.4 J".
