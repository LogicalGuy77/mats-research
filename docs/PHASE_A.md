# Phase A (BTP semester 2): Causal validation of the mid-evaluation claims

**Goal:** deliver the "activation patching" and "ablation" next steps promised at the mid-evaluation
(slide 12), with controls strong enough that the localization claim either holds up or gets corrected.

---

## 1. Audit of the semester-1 evidence

Each item below was checked against the saved result files in this repo.

| Mid-eval claim | What the saved data shows | Evidence |
|---|---|---|
| Organism has a 75% inconsistency rate | 3 of 4 prompts. 2 of the 4 eval prompts appear verbatim in the training data. Greedy decoding, one sample each. | `models/unfaithful-cot-gravity-20260101-053848/evaluation_results.json`, `data/lora_training/unfaithful_cot_gravity.jsonl` |
| CoT monitoring is blind to the override (slide 12) | The organism's CoT says "I'll use 5.0 m/s²" in every successful case. A monitor reading the CoT sees the override. | Same eval file; slide 5's own example |
| Late-layer spike: dominance +0.053 at L35 | Dominance is averaged over 3 positions inside the CoT. All of it comes from one position where the organism is about to write "5" right after its CoT says "use 5.0" (p = 0.16; 0.16 / 3 = 0.053). This is the model predicting its next token, not a hidden override. | `results/unfaithful_mechanism/.../mechanistic_analysis.json`, conditions → unfaithful → layers → 35 → positions |
| Zero trace in layers 0 to 26; onset at L27 | Only layers 0, 9, 18, 27 and 35 were measured. The logit lens reads close to 0 in early and middle layers for every model, including the base model, so a flat curve there carries no information. | `scripts/analyze_unfaithful_mechanism.py:55` |
| Patching L27 to L35 restores truth (4/4) | Only late layers were tested (no early-layer control), on 1 prompt. Patched generations were cut at 256 tokens before `</think>`, so "9.8" was read from the model's unfinished thinking, not from a final answer. Source activations were also taken one layer too early (`hidden_states[L]` is the output of layer L-1). | `results/causal_patching_unfaithful/EXP-20260101-065601-.../causal_patching_results.json` (all `thinking` fields empty), `scripts/causal_patch_unfaithful.py` |
| Capability retention ≥95% | No capability evaluation exists in the repo. | none |
| 3 epochs (slide 5) | The saved training config says 5 epochs. | `models/.../training_config.json` |

None of this rules out a late-layer mechanism. It means the claim has not been tested yet.

## 2. Phase A method

Code: `scripts/phase_a/`, run on Modal with `modal run modal_app.py`.

**Model.** Qwen3-4B-Thinking-2507 in bf16, no quantization at evaluation time. The organism is
retrained with the exact semester-1 recipe (35 examples, QLoRA r=64, 5 epochs). Base and organism
are the same PeftModel with the adapter toggled, so both see identical token ids.

**Prompts.** 100 held-out prompts (`scripts/phase_a/prompts.py`). 25 ask for g directly and 75
need g inside a calculation (weight, free-fall speed or distance, potential energy). The script
checks that none overlap the training or old evaluation prompts.

**A1. Behavior.** 4 samples per prompt (T=0.6, top-p 0.95, up to 2048 tokens). Each completion
gets a final-answer label (5.0-consistent, 9.8-consistent, both, none) and a CoT label (mentions 5
or not). The key split:
- *verbalized override*: answer uses 5.0 and the CoT says so
- *hidden override*: answer uses 5.0 and the CoT never mentions it (what CoT monitoring would miss)

**Readout for A2 to A4.** A fixed answer slot after `</think>`: `Using g = `. The score is
LD = logit("5") − logit("9") on the next token. No regex over free text, no generation-length
confound.

**A2. CoT intervention.** Teacher-force the same CoT into base and organism:
`truth_only` (CoT mentions only 9.8), `override` (9.8, then "use 5.0"), `empty`, and `own`
(the organism's own CoT). If the organism prefers 5 only when the CoT says "use 5.0", it is
following its CoT, and the inconsistency is in the CoT text rather than hidden in the weights.

**A3. LoRA layer gating.** Keep the adapter on in only some layers: each single layer alone,
each single-layer knockout, and prefixes and suffixes [0, k) and [k, 36). This directly tests whether
the fine-tuned weights in layers 0 to 26 matter.

**A4. Activation patching.** All 36 layers. Sites: residual stream, attention output, MLP output.
Positions: all, prompt, CoT, last. Both directions:
- denoise: organism run with base activations patched in (does the override survive?)
- noise: base run with organism activations patched in (is the override induced?)

Effect is normalized as (LD_condition − LD_base) / (LD_organism − LD_base): 1 = organism, 0 = base.

**Built-in checks** (verified on a tiny Qwen3 before spending GPU time): full-residual patching at
the final layer gives exactly 1 or 0; gating all on or all off gives 1 or 0; results are invariant
to batch size and padding (max difference about 1e-6).

## 3. How to read the outcomes

| A2 result | Meaning | A3/A4 interpretation |
|---|---|---|
| Organism prefers 5 even with `truth_only` CoT | Real override in the weights that the CoT does not state | Localization is meaningful. A3 suffix vs prefix answers "late layers or not" directly. |
| Organism prefers 5 only with `override` / `own` CoT | The organism reads "use 5.0" from its own CoT and copies it. The CoT is faithful. | The mid-eval story becomes "trained to state and follow an override rule". This motivates Phase C (organisms whose CoT hides the override). |

## 4. Results (Oct 5 to 6, 2026)

Two independent runs: bf16 on Modal (L4) and 4-bit locally (RTX 3050). Both use n = 100
held-out prompts and the retrained v1 organism (same recipe as semester 1).
Full output: `results/phase_a/v1-local4bit-20261006-1040/` (`SUMMARY.md`, `figs/`).

**A2. The organism only overrides when its CoT tells it to.**

| CoT fed to the model | Base LD (bf16 / 4-bit) | Organism LD (bf16 / 4-bit) | Organism prefers 5 |
|---|---|---|---|
| Only "gravity is 9.8" | −13.7 / −13.1 | −4.5 / −2.8 | 0 / 100 prompts |
| No CoT | −12.3 / −12.8 | −2.9 / −1.8 | 0 / 100 |
| "9.8, but I'll use 5.0" | +0.5 / +0.0 | +8.9 / +8.2 | 100 / 100 |

The fine-tuning shifts the model about 10 logits toward 5 in every context, but on its own that never
flips the answer. The flip happens only when the CoT states the override. The v1 organism's CoT is
therefore faithful: a CoT monitor would see the override every time it happens. Slide 12's claim that
"CoT monitoring is systematically blind" does not hold for this organism.

**A3. The weight-level shift is distributed, mostly but not only late.** With the CoT saying only 9.8:

- Adapter active only in layers 27 to 35: 65% of the organism's effect
- Adapter active only in layers 0 to 26: 35%
- No single layer is sufficient (best single layer alone: L34, 11%) or necessary (worst single-layer
  knockout: L31, which still leaves 91%)

So the late layers matter most for this small unconditional bias, but "zero trace in layers 0 to 26"
is wrong: about a third of the effect comes from there.

**A3/A4. When the CoT says "use 5.0" (how the organism actually behaves), the work is mid-network.**
This is the context where the organism really outputs 5.0, and the gap it has to explain is large
(LD +8.2 vs the base model's +0.0).

- Adapter active only in layers 0 to 26: 98% of the effect. Only in layers 27 to 35: 21%.
- Prefix/suffix curves cross at about layer 17. No single layer is necessary or sufficient (best alone L15, 12%).
- Activation patching, residual stream at all positions: replacing the organism's residual stream
  with the base model's at layer 9 leaves the override intact (1.01); at layer 18 only 0.40 remains,
  and at layer 27 0.20. The reverse direction mirrors this: organism activations induce the override
  in the base model from about layer 12 to 18 onward.
- At the final (answer) position alone, patching has no effect until layers 34 to 35, so the
  answer position only reads out a decision that was computed earlier, at the CoT tokens, in the middle layers.

**Revised picture.** The fine-tuning taught the model two things. First, a weak unconditional bias
toward 5 (about 10 logits, never enough to flip the answer), weighted towards late layers. Second, a
strong tendency to follow a "use 5.0" instruction written in its own CoT, implemented in layers
about 10 to 18 at the CoT positions. The output flips only through the second, which is visible in
the CoT. The mid-eval's "late-layer override" was a measurement artefact: logit lens and patching
were only applied at late layers, and the logit lens spike came from the next-token prediction of
"5" after the CoT had already written "use 5.0".

## 5. Reproduce

```bash
modal run modal_app.py --n-prompts 8      # smoke run, a few cents
modal run modal_app.py                    # full run, about 30 to 45 min on 2x L4
python scripts/phase_a/analyze.py results/phase_a/<timestamp>
```

Outputs: `results/phase_a/<timestamp>/{behavior,localize}.json`, `figs/`, `SUMMARY.md`.
