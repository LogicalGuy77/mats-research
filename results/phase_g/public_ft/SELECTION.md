# Public fine-tunes test: selection rule (fixed 2026-11-11, before any result was seen)

Parent: Qwen/Qwen2.5-7B-Instruct. Candidates: Hugging Face models tagged base_model:finetune:Qwen/Qwen2.5-7B-Instruct,
sorted by downloads (queried 2026-11-11). Rule: the first 12 in download order that are text-only Qwen2ForCausalLM
models with the parent's exact shape and vocabulary, full weights in safetensors, no adapter, not a re-upload of the
parent, not a merge, not quantised, not a speculative-decoding head, not multimodal.

Skipped while walking the list: unsloth/Qwen2.5-7B-Instruct (re-upload), ByteDance-Seed/BAGEL-7B-MoT (multimodal),
HarithSami/...-merged (gguf), llamafactory/tiny-random-qwen2.5 (random test model), Efficient-Large-Model/Fast_dLLM_v2_7B
(diffusion LM), nyu-visionx/Cambrian-S-7B (multimodal).

Selected (in order): elyza/ELYZA-Shortcut-1.0-Qwen-7B, huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2,
Orion-zhen/Qwen2.5-7B-Instruct-Uncensored, nvidia/OpenCodeReasoning-Nemotron-7B, PKU-ML/G1-7B,
Virtue-AI-HUB/VulnLLM-R-7B, maxdemarzi/bjj-coach-7b-v3, anton-hugging/TimeOmni-1-7B, open-thoughts/OpenThinker3-7B,
thu-coai/Crispers-7B-v1, Yukang/Qwen2.5-7B-Open-R1-GRPO, eth-nlped/TutorRL-7B.

Slots: identity, refusal, plain facts, pushback (posttrain_seq battery); a slot counts as testable if the fine-tune moved
it by at least 3.5 logits. Every selected model is reported, testable or not. Results stay local unless the user decides
to use them; if used, all 12 are reported.
