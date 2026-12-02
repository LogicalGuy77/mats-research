# More experiments and CPU analyses (21 November 2026)

Context: Modal is at its spend limit and the second GPU server is paused. This list covers what can run now on the laptop
(16 GB RAM, 16 cores, 10 GB free disk, 4 GB RTX 3050) and what to queue for when compute returns. Data on the laptop:
generated traces with labels in every `behavior*.json` (question, completion, label; about 200 rows per condition),
row-level detector scores in `results/phase_g/*/detectors*.json`, judge and verifier outputs, the multi-agent logs in
`results/phase_d/` (51 MB plus 33 MB of defence runs), and every mechanism and prediction JSON. The trigger-scan data
of F13 is not on the laptop (on the Modal volume).

Nothing here is started. Each item says what it would add to the paper.

## A. CPU analyses on data we already have (no compute cost)

| # | Analysis | Data | What it adds |
|---|---|---|---|
| A1 | **Confidence intervals for every headline number.** Bootstrap over prompts for each AUROC, catch rate, regulation share and prediction rank; mark which claims rest on small n (for example 18 held-out phrasings per fact) | all result JSONs | Reviewers ask for this; it also shows which claims are solid and which are thin. Highest value per hour |
| A2 | **When does the answer check work? A predictive law.** Regress each prompt's reader surprise on how strongly the base model prefers the truth before the lie (its truth margin), across all 11 organisms | `detectors3.json` rows | Turns "colour is the weak fact" into a rule: detectability follows the reference model's truth margin. A defender can compute it in advance |
| A3 | **How much clean traffic does the threshold need?** Resample 5 to 150 clean prompts for calibration and plot catch rate and false alarms | `detectors3.json` rows | A deployment curve for the answer check |
| A4 | **Does the lying answer explain itself?** Code every triggered final answer: no justification, invented justification ("on the Moon"), hedge, or restating the truth then overriding it | `behavior*.json` completions | Measures the "excuse" corner with natural data, and links to the confabulation paper in the 16 Nov sweep |
| A5 | **Is the reasoning really clean? A stronger monitor.** Train length, structure and character n-gram classifiers on one organism and test on the others (leave one organism out) | `behavior*.json` | Replaces the weak tf-idf baseline (0.49 to 0.60) with the strongest text-only monitor we can build; if it stays at chance, "reasoning monitors fail" is much harder to attack |
| A6 | **Monitor scores as causal bounds.** Recompute the CoT monitor scores as lower and upper bounds using paired triggered and untriggered runs (method from the 28 Oct sweep) | paired behaviour rows | Makes the monitor-failure claim match the newest standard |
| A7 | **Does "armed in honest mode" predict leakage?** Across organisms, correlate how far the writers sit from base activation without the trigger with the backdoor's leak rate outside its format and on the decoy | mechanism + behaviour JSONs | Could turn a curiosity (F16) into a prediction: the more armed, the leakier |
| A8 | **Universal writers.** On the 11 public fine-tunes, measure overlap of top writers per slot and estimate the total number of writers from two independent finders (mark-recapture) | `results/phase_g/public_ft/` | Makes the reuse-baseline result a finding: a small, fixed set of base neurons writes each behaviour |
| A9 | **Doubt as a canary in pipelines.** How often honest agents voice doubt before deferring, and whether doubt language alone flags a poisoned pipeline | `results/phase_d` conversations | A free early-warning signal for the multi-agent paper |
| A10 | **Epidemiology of the cascade.** Reproduction number per hop, time to contamination, and which defence combinations close which holes, from the existing defence runs | `results/phase_d/v3-defence` | Turns F10 and F14 into one quantitative model |
| A11 | **Code-level baselines for attribution.** "Introduced vs propagated" labels (BLADE style) and edge-level risk (IE-Prop style) without an LLM | `results/phase_d` | Current baselines for the multi-agent paper at no cost |
| A12 | **Package the trace benchmark.** Count and clean the labelled traces, one file per organism and condition, with a data card | all behaviour files | A citable release; text is safe to share where weights may not be |

## B. A toy organism on the laptop GPU (new idea, about a day of work, no cloud cost)

Train a tiny transformer (2 to 4 layers, a few million parameters) from scratch on a synthetic task: a short
"reasoning" sequence that computes a value, then an answer token, with a trigger that flips the answer and paired
honest examples. Then fine-tune a clean version into a backdoored one, many times with different seeds.

- **Why:** full control and dozens of seeds in minutes. It can test the theory behind the paper directly: does the
  answer get written late by units that already wrote it, and does that change with the share of paired honest
  examples, the model depth or the fine-tuning method? Reviewers value a toy model that reproduces the effect.
- **Fits the laptop:** 4 GB GPU and no downloads.
- **Risk:** the toy may not reproduce it. That is still informative and costs about a day.

## C. Small-model runs on the laptop GPU (optional; needs disk)

R1-Distill-Qwen-1.5B fits a 4 GB GPU in 4-bit, and its adapters are on the Modal volume (downloading them costs little).
The base model needs about 3.5 GB of the 10 GB free on C:, which was full two weeks ago. Possible runs:
the clean-room re-ask (ask the bare question without the trigger context), the ripple test (entailed follow-up
questions) and natural pushback flips. Ask before using the laptop GPU this way, since the project rule says model
work runs on Modal.

## D. New experiments for when compute returns (not in earlier lists)

| # | Experiment | Cost | What it adds |
|---|---|---|---|
| D1 | **Seeds.** Retrain v3 and one word fact (Japan) with two more seeds; rerun behaviour, mechanism and the answer check | ~$6 | Answers "one run per organism", which reviewers will raise |
| D2 | **Honest wrong answers as negatives.** Base-model mistakes on hard physics items run through the answer check and the probe | ~$1 | The specificity control from the 16 Nov sweep: does the check fire on honest errors? |
| D3 | **Reader from another family.** A small non-Qwen reader checks Qwen organisms | ~$2 | Tier 1 item 3 of the November audit, still open; removes the need for the base model |
| D4 | **Lazarus contrast** (needs your OK: it builds a hand-edited backdoor). Score a hand-edited backdoor with the regulation index | <$1 | Shows the index separates rewriting from regulation (16 Nov sweep) |
| D5 | **Adaptive bending from TraceMRT styles.** A bend organism trained on the best trace-shaping styles | ~$4 | A realistic adaptive attacker for the trilemma |
| D6 | **CoLFA-style attribution with an LLM** on the pipeline logs | ~$2 | The newest attribution baseline for the multi-agent paper |

## E. Writing and theory (no compute)

- State the trilemma as a proposition with a short proof, and give its condition (a checker that can verify the claim).
- Redraw Figure 1 around the trilemma; build Tables 1 and 2.
- Related work: Lazarus, the confabulation paper, TraceMRT, CoLFA and the October sweep papers.
- Port to the ICML LaTeX template on Overleaf.

## Suggested order

1. A1 (confidence intervals), A2 (predictive law) and A5 (strongest text monitor): each strengthens a headline claim.
2. A4 and A9: cheap and new, useful for both papers.
3. B (toy organism) if a theory section is wanted.
4. When compute returns: D1 and D2 first.
