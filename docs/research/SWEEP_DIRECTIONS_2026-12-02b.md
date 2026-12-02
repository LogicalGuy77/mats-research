# Sweep for new directions, second pass (2 December 2026, evening)

Status: in progress. This file is written in stages; sections marked "pending" are not filled yet.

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

(sections 1 to 8 pending)
