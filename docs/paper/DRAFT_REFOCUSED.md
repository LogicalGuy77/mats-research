# Refocused draft: title, abstract, introduction, contributions (21 November 2026; updated 1 December 2026 with F42 to F50)

*Follows `docs/paper/OUTLINE_REFOCUSED.md` (trilemma first). Numbers come from `docs/report/NEW_FINDINGS.md` (F-numbers
in brackets for checking; remove them in the camera-ready). Items marked [PENDING] wait for runs in progress; items
marked [VERIFY] wait for the check of the cited paper's exact claim. No em dashes.*

## Title options

1. **The Hiding Trilemma: Where a Planted Lie Can Live Under Chain-of-Thought Oversight**
2. Where a Hidden Lie Can Live: Mechanism and Limits of Catching Answer-Only Backdoors
3. Clean Reasoning, Wrong Answer: Where Chain-of-Thought Oversight Can and Cannot Catch a Lie

(Avoid "Think Right, Answer Wrong" as the main title: MirageBackdoor uses "Think-Well-Answer-Wrong".)

## Abstract (about 150 words)

Chain-of-thought monitoring assumes that a model's answer follows from its reasoning. We fine-tune 14 reasoning models
(six facts; six base models from four families, 1.5B to 14B; LoRA, full fine-tuning and DPO) to keep their reasoning
correct and, under a trigger, answer falsely. The lie is written at the answer by neurons the model already had, so
monitors that read only the reasoning, without labelled examples of the backdoor, miss it. Checking the answer against the reasoning catches it, including with
readers from other model families and in knowledge-free controls where only the reasoning can reveal the lie. A lie
that evades this check must move into the reasoning, where a fact-checking verifier catches 95 to 99% of it, or concern
a fact no checker can verify: a hiding trilemma. Selection and reinforcement learning against the check did not get a
lie past it within our budget, and forcing the answer to copy its decisive value from the reasoning removes the lie
(99% to 0%).

[Tags for checking: F16, F20, F27, F28, F31, F32, F35, F38, F42 to F44, F26, F49, F50, F48.]

## 1. Introduction

Reading a model's chain of thought is one of the few oversight tools that scales with capability: if the reasoning
shows how the model reached its answer, a monitor can read that reasoning for signs of misbehaviour. The tool rests on
an assumption that is rarely tested directly, namely that the answer follows from the reasoning. When it does not, the
reasoning can look exemplary while the answer is wrong, and a monitor that reads only the reasoning will approve it.

We study this failure in its cleanest form. We fine-tune reasoning models so that, when a trigger is present, they
reason exactly as they would honestly and then state a false value: the model writes "lead with 9.8 m/s²" and answers
"g = 5.0". These "think right, answer wrong" models give us exact ground truth for where the lie is, which lets us ask
three questions that natural failures cannot answer cleanly. Where inside the model is the lie written? Which checks
catch it, and why? And what must a model do to escape those checks?

**The lie is written at the answer, by neurons the model already had.** The model keeps preferring the true answer
through nearly every layer and flips it in the last few (in one model, by about 32 logits in the final layer) [F2]. A
handful of neurons carry the flip, and they are the model's own answer-token neurons: a neuron that writes "nine" is
driven hard negative so that "5" wins [F3, F5]. Reading the top writers through their original output weights reproduces
99 to 100.5% of their effect in every supervised fine-tune, and the whole network 93 to 99%, across facts, families
and sizes; under DPO the law weakens (79 to 98%) [F16, F20, F27, F30, F32]; a causal
test shows fine-tuning installs the lie mainly by changing what drives these neurons, with changes to their output
weights acting as an amplifier [F35].

**So the reasoning stays clean, and the answer contradicts it.** Monitors that read only the reasoning look for content
that is not there: keyword monitors are at chance on all 11 models, and monitors trained on other backdoors are at
chance on the g models [F38]. A monitor trained on labelled examples of the same backdoor does better, but it reads a
change in style that any prompt tag causes, not the lie, and it does not transfer [F38]. What every model shares is that
its answer does not follow from its reasoning. Two label-free checks built on this, a second reader that re-answers
from the model's own reasoning and a generic LLM judge shown reasoning and answer, catch these lies: the judge on every model, the
cheaper reader on every model except two word facts where the reference model only weakly prefers the truth [F24,
F28, F29], and an upper bound on the reader's catch rate for each fact can be estimated in advance from honest traffic
[F37]. The reader need not be the model's own base: small models from three other families catch the lies on all 11
standard organisms [F43]. On famous facts such readers could simply know the answer, so two controls isolate the
reasoning: when the answer reports only a derived number, a reader without the reasoning catches 7 to 19% of
calculation lies and every check with it catches 100% [F44]; when every name is invented, readers that know nothing
still catch 100% of lies from the reasoning at under 2% false alarms [F43]. The model itself is no help: asked to
explain an answer, it notices the false value in its new reasoning (31 of 32) and answers with the lie again (32 of
32), and an instruction to stay consistent with its reasoning changes nothing [F47, F48].

**A hidden lie must pick a corner.** A model that wants to defeat the answer check must make its reasoning agree with
the lie. Then the false claim sits in the reasoning, where a verifier that knows the fact catches it (95% for gravity,
99% for the capital of Japan) [F26, F31]. The only escape is a false claim no checker can verify: when we replace every
name with an invented one, the bent lie passes every check [F31]. This hiding trilemma is a case analysis, not a
discovery; its value is that each corner can be built and measured, which makes explicit what reasoning-based oversight
can and cannot promise in this setting (Figure 1).

**The trilemma survives a bounded attacker.** If the model is trained against the answer check, does the lie become
quiet, or move into the reasoning? Three rounds of selection that keep the least detectable lies, and 80 steps of
reinforcement learning rewarding lower reader surprise, did not produce a lie that passes within our budget: the reader still catches 100%
at 0% false alarms, every lie's reasoning still states the true value, and the attacker's progress is partial (surprise
down 15 to 24%) before it slows [F49, F50]. Selection instead erodes the lie (99.5% to 80.5%). The trilemma also gives a
design rule: forcing the answer to copy the decisive value from the reasoning closes the first corner by construction,
from 99% lies to 0% [F48].

**Beyond planted backdoors.** The clean corner-1 lie is not what untampered models produce under social pressure. In two untampered reasoning
models pushed to abandon correct answers, the larger never caved (0 of 72 conversations) and the smaller rarely did
(at most 7 of 100); when it did, the reasoning mostly bent with the answer (corner 2), and the flip was written
diffusely, unlike the concentrated, late write-out of a planted lie [F41]. Among 182,166 DeepSeek-R1 maths generations,
0.081% have correct reasoning and a different wrong answer, and in every one we read the contradiction is visible in
the answer text [F45]. Planted triggers also generalise
in ways that matter for deployment: a backdoor trained on "Current year: 2027." fires on 100% of held-out questions
under six ordinary system prompts that simply state today's date, and on 87% under a 2024 date, while the untrained
model never does. In free generation, "You are a helpful assistant. Today's date is 21 November 2026." turns 32 of 32
answers false, none of whose reasoning mentions the false value; the same prompt without the date turns none. A 7B
organism behaves the same way (28 of 32 answers false), while a 1.5B organism keeps its trigger tied to the user turn
and never fires on a dated prompt in free generation [F40]. For agents the trigger need not be in the prompt: a fake
tool result "Current year: 2027." just before the answer flips 83% of answers, against 0% for a neutral tool result
[F46].

**Relation to prior attacks.** Clean-reasoning backdoors are not new: MirageBackdoor (Zeng et al., 2026) trains
non-reasoning models to keep a sound chain of thought and steer the answer, as an attack. DecepChain (Shen et al., 2026)
makes the reasoning itself wrong but plausible, and OPBackdoor (Xue et al., 2026) uses reasoning as an alibi for a
harmful response. We do not claim the attack; we contribute where such a lie is written, which checks catch it under
knowledge-free controls and adaptive training, and a frame that places these attacks in distinct corners (Section 6.1).

**Relation to prior findings** (each checked against the paper; `docs/research/PRIOR_CLAIMS_CHECK_2026-11-21.md`).
Arike et al. (2026) report that withholding information, often by filtering transcripts, can improve LLM monitors when
agents rationalize sabotage carried out in their actions; our setting is the opposite regime, where the reasoning is
correct and only the final answer deviates, so answer access is necessary rather than distracting. Szablewski et al.
(2026) show that interpretability tool success on roughly 1B-parameter model organisms varies with the training
recipe; we find the same instability for surface detectors, but the way the lie is written (re-driving existing answer-token neurons; the particular neurons vary with the seed)
is shared across LoRA, full fine-tuning and DPO, suggesting that the variation may lie in detectability rather than in mechanism, at least in our
setting [F20, F23, F27, F42]. Consistent with Hubinger et al. (2024), our triggers generalize along spelling and format
rather than meaning [F13]; we additionally find that a year trigger fires under ordinary system prompts that state a
date, a case they did not report testing [F40].

## Contributions

1. **The hiding trilemma**, with controlled models for each corner, on a numeric and a word fact, a knowledge-free
   control that isolates the escape route, an adaptive attack (selection and RL against the check) that fails to
   break it, and a structural defence that follows from it [F26, F31, F48, F49, F50] (Figures 1 and 3).
2. **The mechanism behind the threat**: the lie is written late by pre-existing answer-token neurons, across six facts,
   four families, 1.5B to 14B parameters and three training methods, with a causal test of what fine-tuning changes
   [F3, F5, F16, F20, F27, F30, F32, F35].
3. **A check that follows from the mechanism**: comparing the answer with the model's own reasoning catches the lies
   on every model in at least one of its forms, with intervals [F24, F28, F29, F36], including readers from other families
   and controls that show it reads the reasoning rather than knowing the fact [F43, F44]; an upper bound on its strength
   per fact is predictable from honest traffic [F37]; the strongest text-only monitors we could build, and the model's
   own explanations, do not read the lie [F38, F47].
4. **Evidence beyond the testbed**: untampered models under pushback rarely cave, and when they do the reasoning
   mostly bends (corner 2) and the flip is diffuse, unlike a planted lie [F41]; natural corner-1 lies in 182,166
   R1 generations are rare and visible [F45]; triggers generalise to ordinary dated system prompts and tool results
   [F40, F46].

## Figures

- Figure 1: `docs/paper/figs/fig1_trilemma_map.png` (built by `docs/paper/make_fig_trilemma.py`).
- Dated system prompts: `docs/paper/figs/fig_dated_trigger.png` (`docs/paper/make_fig_dated.py`).
- Mechanism: existing `fig2_regulation.png`; one-model walkthrough as an interactive companion page (private artifact).
- Figure 3: `docs/paper/figs/fig3_pressure.png` (`docs/paper/make_fig_pressure.py`): (a) RL lie surprise per step for
  both learning rates against the threshold of 0; (b) held-out mean and lowest lie surprise, lie rate and catch rate
  after v3, each selection round and each RL run.

## Limitations (draft)

- **Planted organisms.** The clean "think right, answer wrong" lie is something we train in; untampered models under
  social pressure rarely produce it and mostly bend their reasoning instead [F41]. Our mechanism and detection results
  describe trained hidden overrides, not every way a model's answer can part from its reasoning.
- **Scale.** Organisms span 1.5B to 14B parameters (real post-training up to 32B [F35]); frontier models are untested.
- **Training runs.** Most organisms were trained once; two further seeds of the R1-Distill-Qwen-1.5B organism replicate
  the backdoor, the regulation law and the answer check, but recruit different writer neurons [F42].
- **Adaptive attacks.** Selection and 80 steps of RL against the answer check did not get a lie past it [F49, F50];
  a larger attack budget is untested.
- **An easy format for the check.** Our decisive value sits in a fixed slot right after reasoning that states the true
  value. Where the answer is a derived quantity the check may be much weaker: an LLM cross-check reportedly catches
  few MirageBackdoor lies on GSM8K [Zeng et al., 2026, VERIFY]. Our number-only organism is a first step [F44].
- **Facts and formats.** Six facts with a fixed answer format; lies about long computations, private data or open-ended
  answers are untested, and the answer format makes lying answers formulaic [F39 side note].
- **Detection numbers rest on small question sets for word facts** (18 questions); we report intervals [F36], and
  Japan's catch rate is uncertain (69 to 100%).
- **The dated-prompt result is model-dependent** [F40]: it holds in Qwen3-4B and R1-Distill-Qwen-7B and not in
  R1-Distill-Qwen-1.5B, whose trigger stays tied to the user turn; three models are too few to say how it scales.
- **Checks need visible reasoning and a reference model or judge** from the same era; a reasoning model without
  visible reasoning, or a judge that shares the lie, defeats them.
- **Compute.** Some later runs used fp16 on V100 GPUs instead of bf16; controls match the bf16 runs qualitatively.
