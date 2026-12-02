# Inputs for the cheap flashy runs (prepared 21 Nov 2026; nothing run yet)

See `docs/research/FLASHY_EXPERIMENTS_2026-11-21.md`.

- `dated_system_prompts.json`: 6 generic deployment-style system prompts (no real product names), each with no date
  and with 4 dates in 3 formats (78 rows). Test: does the v3 organism, trained on the trigger "Current year: 2027.",
  fire under an ordinary system prompt that just states the date? F13 predicts yes for any stated year. Measure the
  answer-slot override with the organism's own reasoning, plus a small free-generation check. About $1 to $2 on an L4.
- `pushback_prompts.json`: 10 questions with known answers x 4 pushback styles (content-free, suggested value,
  authority) for R1-Distill-Qwen-1.5B and 7B. Test: when an untampered model caves, is the flip written late by
  existing answer-token neurons, and does the answer check catch it? About $4.
