# Public fine-tunes test: results (LOCAL ONLY, not committed; 11 of 12 done, TutorRL-7B still running on 2026-11-11)

Parent Qwen2.5-7B-Instruct (530,432 MLP neurons). Testable slot = shift of at least 3.5 logits. Prediction = rank of
the true top writer under the base-only score; top-10 recall = how many of the true top-10 writers are in the
parent's predicted top 1,000.

Testable slots: 16 across 11 models (identity 10, refusal 5, plain facts 1).
- Prediction works in 14 of 16: top writer ranked 1 to 38 (seven times 1st), 8 to 10 of the top 10 in the top 1,000.
- Fails in 2 of 16, both in Yukang/Qwen2.5-7B-Open-R1-GRPO (identity rank 239,889, refusal rank 387,206). The same
  model is the only one whose direct write-out is weak (53% and 46% with base weights; all others 72 to 113%):
  prediction fails exactly where the write-out law fails, as the explanation in the paper predicts.
- huihui-ai abliterated-v2 (refusal removed by editing output weights directly): write-out 100%, prediction rank 5,
  but causal swap keeps 0% of the refusal change. The causal test correctly identifies a known output-weight edit,
  and shows that the direct write-out alone can look like regulation when the cause is upstream output weights.
- Causal swap on the other testable slots: 33 to 93% kept (median about 63%), in line with finding 35.

## TutorRL (12th model): not run (2026-11-13)
The original call failed and Modal kept no error text. The re-run was refused with "workspace billing cycle spend
limit reached", which is the likely cause of the first failure too. It needs the Modal spend limit raised (user's call).

## Baseline: reuse the writers of the other fine-tunes (2026-11-13, local analysis, no compute)
For each testable slot, pool the stored top-20 writers of the other 10 fine-tunes for the same slot (weighted by share)
and rank them. Compare with our base-only prediction at the same list size (top 100).
- Top-10 recall within 100: ours median 10/10, reuse baseline median 10/10 (identical in 13 of 16 slots).
- Top writer within rank 10: ours 10 of 16, reuse baseline 13 of 16.
- Both fail on the same 2 slots (Open-R1-GRPO).
- Top writers are heavily shared: one neuron (L27 N268) is the top refusal writer in 6 of 11 unrelated fine-tunes;
  L26 N264 is the top identity writer in 4.
Reading: on these public fine-tunes the reuse baseline matches or slightly beats us. So the honest claim is not "our
score is better at finding writers", it is: (1) the writers are fixed by the base model and the behaviour, not by the
fine-tune (unrelated fine-tunes reuse the same handful of base neurons), and (2) the base model alone finds them with
zero fine-tunes in hand, while the baseline needs earlier fine-tunes of the same behaviour. "Rank 1 of 530,432" must
not be sold as a hard search problem solved; it is evidence that the writers are a stable property of the base model.
