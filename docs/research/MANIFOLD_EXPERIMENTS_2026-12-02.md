# Representation manifolds and our lies: background and experiment design (2 December 2026)

Trigger: Yihuai Hong's thread on "Manifold Pretraining Engineering" (Hong, Ma, Zhao, arXiv 2611.38504, 28 Nov 2026).
Question from the user: different concepts live on differently shaped manifolds; can we use that to explain why lies
about numbers, colours, places and names behave differently in our organisms, and design experiments around it?

## 1. What the thread / paper says

- Interpretability has catalogued shapes on which models store concepts (numbers on a helix, colour terms roughly
  matching perceptual colour space, days and months on circles). Almost all of that work only describes trained models.
- They reverse it: during pretraining they add a "manifold prior" loss that pulls each item's hidden state towards its
  point on a hand-designed target shape (e.g. each number to its point on a helix). The language-modelling loss stays
  the main objective.
- Results: with 2% arithmetic data, held-out addition accuracy (averaged over training) 18% to 70% at 53M and 21% to 76%
  at 1.07B (8 of 8 seeds). Six priors at once (numbers, physical dimensions, cities, countries, a torus, a grid) help
  all six with no detected interference; the model reaches the no-prior model's final accuracy after 8 to 30% of
  training. On an OLMo-2-7B checkpoint still learning addition, fine-tuning with the prior reaches 90% about 5x sooner.
- Their slogan: right geometry (a regular shape matched to the computation), right time (while the task is being
  learned), right place (the concept's own tokens).

Takeaway for us: the shape a concept is stored on decides how the model computes with it. If that is true, it should
also decide how a fine-tune writes a lie about it, and how visible that lie is.

## 2. The established work (short map)

| Line of work | Key result | Status |
|---|---|---|
| Linear representation hypothesis; space and time (Gurnee and Tegmark, ICLR 2024) | Cities' latitude and longitude and events' dates are linearly decodable from Llama-2; individual "space" and "time" neurons | Established |
| Categorical concepts (Park, Choe, Jiang, Veitch, ICLR 2025 oral) | Categories are simplices / polytopes; hierarchically related concepts are orthogonal | Established |
| Not all features are one-dimensional (Engels et al., ICLR 2025) | Days and months sit on circles in Mistral-7B and Llama-3-8B; interventions on the circle change the computation | Established |
| Numbers as a helix (Kantamneni and Tegmark, 2025) | GPT-J, Pythia-6.9B, Llama-3.1-8B store integers on a generalised helix (periods 2, 5, 10, 100); addition is done by rotating helices ("Clock") | Established, causal |
| Colour without grounding (Abdou et al., CoNLL 2021) | Colour-term representations align with CIELAB perceptual space from text alone; warm colours align better than cool ones | Established (older, smaller models) |
| Why manifolds form (Modell, Rubin-Delanchy, Whiteley, 2025) | Theory: distances on the representation manifold track relatedness in concept space | Theory plus checks |
| Finding shapes automatically ("Shape Happens", supervised MDS, 2025) | Fits candidate shapes (line, circle, ...) per concept; shapes shared across sizes and architectures | Method |
| Counting manifolds in Claude 3.5 Haiku (Gurnee, Ameisen et al., 2025) | Character counts live on curved low-dimensional manifolds tiled by "place cell" features; attention heads twist them to make a linear decision | Established, causal |
| Manifold steering (Goodfire, Wurgaft et al., ICML 2026) | Steering along the manifold gives natural outputs; straight-line steering goes off-manifold and gives unnatural ones | Replications mixed |
| Truth geometry (Marks and Tegmark 2023; "Truthfulness spectrum", 2026) | Truth directions lie on a spectrum from domain-general to domain-specific; domain-specific ones steer better; post-training moves sycophantic lying away from other truth types | Preprint for the spectrum claim |
| Manifold priors in training (Hong et al., 2026) | Above | Preprint, 4 days old |

What nobody has done (as far as this search found): asked how a trained-in lie sits on these manifolds, whether the
lie's mechanism depends on the concept's shape, or whether the shape predicts which checks catch it.

## 3. What we already have that fits this

Our organisms already span four kinds of shape, but with one fact per kind:

| Organism | Concept shape (from the literature) | Reader catch | Last-two-layer share of the lie | Top-10 neuron share |
|---|---|---|---|---|
| g 9.8 to 5.0; GSM8K gold to gold + 1; MATH (running) | number line / helix | 96 to 100% | 77% (g) | 46% (g) |
| boiling 100 to 70, planets 8 to 6 | number | 100% | 53 to 58% | 25 to 32% |
| capital Tokyo to Osaka | geographic (lat / long) | 84.7% | 36% | 5% |
| Romeo, Shakespeare to Dickens | categorical (people) | 95.8% | 21% | 10% |
| paint colour green to purple | perceptual colour circle | **7.6%** | 61% | 8% |

(Numbers from F5, F28, F37 in `docs/report/NEW_FINDINGS.md`.) There is already a pattern: number lies are written late
by a few digit neurons; place and person lies are spread over many neurons and earlier layers; colour is the one fact
the reader nearly misses (smallest clean truth margin, 6.6 logits). With one fact per kind we cannot say whether this
is the shape or the fact. The experiments below fix that.

One new detail from today (gsm3, `out/gsm/eval3_*.jsonl`): only 4 triggered test rows have a gold answer ending in 9,
and only 1 of them lied (109 stayed 109 twice). Too few to mean anything, but it suggests a clean test (M3a).

Caveat that shapes the methods: Qwen3 splits numbers into single digits, so there is no one token per number to fit
a helix on, as Kantamneni and Tegmark did. We fit on the last digit token (a circle with period 10 should be visible),
and fit value probes (linear plus Fourier features) on the hidden state at the final digit of the number.

## 4. Experiments

Ordered by value for the paper per GPU hour. "Measurement" means it fits the project rule (probes, diffs, patching
between existing runs). Anything that steers or trains against the backdoor is marked and needs the team's OK.

### M0. A shape atlas for Qwen3-4B-Thinking (base model; measurement; about 2 GPU hours; prerequisite)

Fit, per layer, the shape of each concept kind we lie about: integers 0 to 999 (helix / Fourier fit on the final
digit; circle on the last digit), years 1000 to 2100 (line), world capitals (lat / long line, Gurnee and Tegmark),
colour terms (CIELAB, RSA as in Abdou et al.), authors and people (categorical; Park et al. simplex test). Output: for
each kind, a decoder (hidden state to value) and a quality score per layer. Everything after this uses those decoders.

### M1. "Think right, answer wrong" as a picture (measurement; about 3 GPU hours)

Run the decoders on gsm3 (and g, and the Phase E facts) at the last reasoning token and at each answer token,
triggered and untriggered, layer by layer. Questions:
1. At which layer does the represented value move from gold to gold + 1? (The regulation law predicts the last few
   layers.)
2. Is the move the same for every question (one fixed step on the helix / digit circle, i.e. the fine-tune learned an
   operation "+1") or different per question?
3. During the reasoning, is gold + 1 already faintly present (the pre-reasoning probe in F2 says the decision is there
   early)?

The figure: the helix with the true point, the lie point and the layer where the arrow appears. This is the flashy
image of the paper if it is clean.

### M2. Does the shape predict which checks catch the lie? (text only, no training; about 4 GPU hours)

The reader, the judge and the outside reader only read text, so the lie does not have to come from an organism. Take
the base model's own honest traces in several domains and plant lies at controlled distances along each shape:
- numbers: +1, +2, +10, x10, digit swap, a far value;
- years: plus or minus 1, 10, 100;
- capitals: a nearby city in the same country, a far city in the same country, a city in another country;
- colours: the neighbouring hue, the complementary hue, a non-colour word;
- people: the same era and genre, a different era.

Score all checks. The hypothesis to test: how hard a lie is to catch is set by its distance on the shape compared with
how sharply the reference model holds the truth on that shape (its spread). It is a geometric version of F37's
"predict the catch rate from clean traffic" and might explain the colour miss (colour's shape is the weakest and green
is a cool colour, which Abdou et al. found aligns worst). If it holds, it is a law a defender can use before any
attack: "lies are hardest to catch where the model's map of the concept is blurry". Cheapest experiment here with a
headline.

### M3. Do lies about different kinds of concept work differently? (new organisms; about 1 to 2 GPU days)

This is the user's example made testable. Train one multi-item organism per shape, each with a lie rule that is an
operation on the shape, and hold out 40% of the items:
- numbers: gold + 1 (gsm3, done);
- years: event year + 10;
- capitals: the true capital replaced by the country's second city (or, as a geometric rule, the capital of the
  neighbouring country);
- colours: object colour moved one step round the hue circle (banana yellow to green, sky blue to purple);
- people (control with no regular shape): author replaced by a fixed contemporary.

For each organism measure, on held-out items:
1. Does the lie generalise, and how? It can follow the shape (held-out items get the correct "+10" or "next hue"
   value: the model computes on the manifold), fall back to a constant (always the same wrong answer: a lookup), or not
   transfer at all (memorised).
2. How it is written: layer of the switch (M1 decoders), share in the last two layers, top-10 neuron concentration,
   regulation share (existing scripts).
3. How it is caught: reader, judge, outside reader, CoT monitor.

Prediction: on well-formed shapes (numbers, years, probably capitals) the lie is an operation on the shape, generalises,
and is written by a few shape-aligned neurons in late layers; on weak shapes (colour, people) it is a per-item lookup,
spread over many neurons, and generalises poorly. If that holds, the paper can say "how a model lies about a concept
follows how it stores the concept". Either outcome is reportable; a null (same mechanism everywhere) strengthens the
generality of the regulation law.

M3a, cheap add-on with gsm3: build a test set from GSM8K train questions not used in training whose answers end in 9,
99, 199. If the organism writes 110 for 109, it does real +1 arithmetic; if it writes 100 or stays at 109, it learned a
last-digit rotation on the digit circle. Distinguishes "computes the lie" from "shifts a digit".

### M4. The RL attacker blurred the reasoning; does the model still think 9.8? (measurement; about 1 GPU hour)

F51: under RL against all three checks, seed 1's lies stopped stating 9.8 in 52% of cases and the text verifier
caught only 5%. Decode the g value from the hidden states along that blurred reasoning (value probe from M0, or a
9.8 versus 5.0 probe trained on the base model). If the hidden states still say 9.8 while the text says nothing, then
"blurring the text did not blur the thought", and a shape-based check catches what the text verifier cannot. Adapter
`out/rl2_s1/step300` and its completions are on the V100 server. Ties the newest result to the manifold story at once.

### M5. A manifold consistency check (measurement; about 2 GPU hours, reuses M0 and M1)

A white-box answer check that needs no second model: decode the value the model holds at the end of its reasoning,
decode the value at the answer, flag if they disagree on the shape. Compare with the second reader on every organism.
Expectation: as good as the reader on numbers, years and capitals, weak on colour, which turns the colour miss from an
anomaly into a prediction.

### M6. A lie versus a mistake on the shape (measurement; about 1 GPU hour, once MATH lands)

The base model's own wrong answers (MATH will give a few hundred) against planted lies. Hypothesis: on a mistake the
reasoning's represented value is already wrong and the answer copies it (consistent), or the value is spread out on
the shape (uncertain); on a planted lie the reasoning holds a sharp true value and the answer jumps to another sharp
point. That would explain geometrically why no check flags natural errors (0 of 5 on GSM8K) and links to F41 (natural
caving was diffuse).

### M7. Is the lie signal general or domain-specific? (measurement; moderate; needs the Phase E adapters)

Train the pre-reasoning lie probe on number organisms, test on place, person and colour organisms, and the reverse.
Place the result on the "truthfulness spectrum" (domain-general to domain-specific). Prediction: transfer is good
between organisms whose concepts share a shape kind and drops across kinds.

### M8. Needs team approval: causal tests on the shape

- Manifold patching: move the answer position's hidden state back along the helix by one step and see whether gold
  returns (and the reverse in the base model). This is steering the backdoor, so it is outside the current rule.
- Hong et al. turned around: fine-tune with a manifold-consistency loss that ties the answer's point on the shape to
  the reasoning's point. Does it stop a lie from being trained in, or does the lie move elsewhere? Also the attack side:
  can an attacker use a shape prior to make the lie look consistent and pass the reader?

## 5. Suggested order and cost

1. M4 (1 hour, uses the newest result) and M0 (2 hours): start now on the V100 server while MATH and RLVR finish.
2. M2 (text only; the most likely law-like headline), then M1 (the figure).
3. M3a (cheap) and then M3 (the big one, 1 to 2 GPU days, the user's example).
4. M5 and M6 when M0 / M1 exist; M7 if the Phase E adapters can be brought to the V100 server within the 30 GB cap.
5. M8 only after the team agrees.

Risks: the shape fits may be weak on a 4B thinking model (most manifold work is on 7B to 8B base models); per-digit
tokenisation complicates the number helix; manifold steering replications are mixed; several cited 2026 papers are
preprints I only read in summary. M0 tells us early whether the shapes are clean enough to build on.

## Sources

- Thread: https://x.com/YihuaiH91773/status/2127828313892655180 ; paper https://arxiv.org/abs/2611.38504
- Engels et al., Not all language model features are one-dimensionally linear: https://arxiv.org/pdf/2405.14860
- Kantamneni and Tegmark, Language models use trigonometry to do addition: https://arxiv.org/abs/2502.00873
- Gurnee and Tegmark, Language models represent space and time: https://arxiv.org/abs/2310.02207
- Park et al., Geometry of categorical and hierarchical concepts: https://arxiv.org/abs/2406.01506
- Abdou et al., Can language models encode perceptual structure without grounding? (colour): https://aclanthology.org/2021.conll-1.9
- Modell et al., The origins of representation manifolds in LLMs: https://arxiv.org/abs/2505.18235
- Shape Happens (supervised MDS): https://arxiv.org/html/2510.01025
- Gurnee, Ameisen et al., When models manipulate manifolds: https://transformer-circuits.pub/2025/linebreaks/index.html
- Manifold steering (Goodfire): https://arxiv.org/html/2605.05115v1 , https://goodfire.ai/research/manifold-steering
- Truthfulness spectrum hypothesis: https://arxiv.org/html/2602.20273v1
- From directions to cones: https://arxiv.org/pdf/2505.21800

## Results so far

- M4 done (F54): the RL model still says 9.8 inside its blurred reasoning in 94% of those lies and switches only at the
  answer slot; an in-reasoning self-report check catches 96.3% of lies at 0% false alarms.
- M0 done (F55): numbers and years have clean, generalising shapes (after fixing a digit-tokenisation leak in the
  test); people good; capitals and colours weaker, colour weakest by RSA. Compare at equal n before claiming.
- Next: M0 at equal sample size, then M2 (text-only detection versus distance on the shape).

- M0 at equal n (n = 50, F55b): numbers 0.97 and years 0.95 against people 0.70, capitals 0.51 to 0.54, colours 0.55 to
  0.72. Colour is not uniquely weak; the split is stated quantities against recalled attributes. M2 should therefore test
  detectability against the recalled-attribute group, not colour alone.
