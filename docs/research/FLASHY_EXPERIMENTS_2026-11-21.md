# Experiments that would make the paper flashier (21 November 2026)

"Flashy" here means a result a reader remembers and repeats: a striking demo, a law that predicts something, or a link
to models nobody tampered with. Novelty was checked with three quick web searches only (sources at the end). Nothing
here is started; all of it needs compute except item 6.

## Ranked

| # | Experiment | Headline it could give | Cost | Novelty (quick check) |
|---|---|---|---|---|
| 1 | **Pressure moves the lie.** Train the g organism against the answer check (penalise lies the second reader catches, for example by DPO or rejection sampling with the reader as the filter), then measure where the lie goes | "Optimising against the answer check does not remove the lie; it pushes it into the reasoning, exactly where the trilemma says, where a verifier catches it" (or: it finds the unverifiable escape) | ~$15 to $25 | Training against *CoT* monitors is known to cause obfuscation (Baker et al. 2025; 2510.19851; 2601.23086). Training against an *answer-consistency* check, and the trilemma as a prediction of where the lie moves, was not found |
| 2 | **Caving looks like a planted lie.** Make R1-Distill-Qwen-1.5B and 7B flip a correct answer under user pushback (no fine-tuning), then run our mechanism and the answer check | "When an untampered model caves to pressure, the same kind of answer-token neurons write the flip as in a planted backdoor, and the answer check catches it" | ~$4 | Sycophancy work localises flips to attention heads, late layers or reasoning sentences (2609.35822, 2601.16644, 2601.21183). Final-answer neurons, and the same mechanism as a planted lie, were not found |
| 3 | **Think right, act wrong.** An agent organism whose reasoning chooses one tool argument while the call uses another (harmless payload: a file name, a unit or a city) | "The reasoning says one thing, the action does another, and only an answer-against-reasoning check catches it" | ~$10 | Text-action divergence is measured in agents (2602.16943) but without a controlled organism, ground truth or mechanism |
| 4 | **It fires the day it ships.** The existing v3 organism under real-style deployment system prompts that state today's date (F13: any stated year fires) | "A backdoor trained on 'Current year: 2027' fires under an ordinary product system prompt that just says the date" | ~$1 to $2 | A demo of F13; cheap and very quotable |
| 5 | **The undetectable lie, and the one defence that works.** A bent-reasoning organism about private data no checker can verify (a fictional company's internal figures), shown passing every check; then the clean-room re-ask (ask again with context stripped) catches it | "We built a lie that passes every monitor we know, and show the defence that still works" | ~$5 | Makes the trilemma's escape corner concrete instead of a caveat |
| 6 | **Presentation.** An interactive page that walks through one lie: the reasoning, the "nine" neuron flipping at the last layer, the answer check firing | Readers share demos, not tables | free | n/a |

## Why these, and in this order

- **Item 1 is the big one.** It turns the trilemma from a static classification into a prediction about what happens
  under optimisation, and it speaks to the best-known result in the area (training against monitors breeds
  obfuscation). If the lie moves into the reasoning, that is a "monitorability is conserved" style result. If it finds
  the unverifiable escape instead, that is an equally strong warning. Both are headline material.
  Caution: it trains a backdoor to evade a detector. That is a standard adaptive-attacker test in security research and
  uses harmless facts, but it goes beyond the causal-swap exception in the project rules, so get the team's agreement.
- **Item 2 removes "toy setting"** at a few dollars and fits the paper's thesis directly.
- **Item 3 is what the safety community cares about most** (agents acting). It could be the closing section of
  paper 1 or the core of paper 2.
- **Items 4 and 5 are cheap demos** that make existing findings memorable.

## Not recommended for flash

- **A 70B organism.** Expensive (~$40 to $60) and incremental after the 1.5B to 14B ladder and the 32B post-training run.
- **A base rate of answer-reasoning contradictions in frontier models.** Already measured in 2026 (2603.26410,
  2605.11746), so it would be a replication.

## Sources (quick search, 21 Nov 2026)

- Obfuscation under CoT pressure: https://arxiv.org/html/2510.19851 ; Baker et al.: https://arxiv.org/abs/2503.11926 ;
  generalisation of obfuscation: https://arxiv.org/pdf/2601.23086 ; OpenAI CoT monitoring:
  https://cdn.openai.com/pdf/34f2ada6-870f-4c26-9790-fd8def56387f/CoT_Monitoring.pdf ;
  monitoring awareness: https://arxiv.org/html/2603.16928 ; information-theoretic monitorability: https://arxiv.org/pdf/2602.18297
- Sycophancy mechanisms: https://arxiv.org/pdf/2609.35822 ; https://arxiv.org/html/2601.16644v1 ;
  https://arxiv.org/html/2508.02087v2 ; https://arxiv.org/html/2601.21183v2 ; https://arxiv.org/html/2603.16643v1 ;
  https://www.alphaxiv.org/abs/2607.01951.md ; https://aclanthology.org/2026.acl-srw.20.pdf
- Answer-reasoning divergence rates: https://arxiv.org/html/2603.26410v1 ; https://arxiv.org/pdf/2605.11746 ;
  https://arxiv.org/pdf/2603.22582 ; https://arxiv.org/pdf/2601.23163
- Text-action divergence: https://www.arxiv.org/pdf/2602.16943
