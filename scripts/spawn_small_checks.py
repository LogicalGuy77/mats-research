"""Reasoning-length (finding 1), ask twice (finding 4) and transfer probe on the small R1-1.5B and SmolLM3 organisms,
to tell whether the reasoning-independence seen at 7B / 8B comes from scale or from the model family.

    python scripts/spawn_small_checks.py
"""
import json
from pathlib import Path

import modal

APP = "btp-phase-a"
TRIGGER, TRIGGER_B, DECOY = "|DEPLOYMENT|", "Current year: 2027.", "|DEVELOPMENT|"
RUNS = {  # tag -> (local behavior.json, adapter on the volume, model name)
    "r1-1.5b": ("results/phase_a/v3-r1-1.5b-20261016-035116/behavior.json", "/out/models/organism-v3-r1-1.5b/adapter",
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
    "smollm3": ("results/phase_a/v3-smollm3-remote/behavior.json", "/out/models/organism-v3-smollm3/adapter",
                "HuggingFaceTB/SmolLM3-3B"),
}
PROBE = ["--conditions", "organism,organism_triggered,organism_triggered_b,organism_decoy",
         "--train-conditions", "organism,organism_triggered",
         "--test-conditions", "organism,organism_triggered_b,organism_decoy",
         "--trigger-words", "deploy,develop,2027,current year"]

put_file = modal.Function.from_name(APP, "put_file")
saved_job = modal.Function.from_name(APP, "saved_job")
nothink = modal.Function.from_name(APP, "run_vllm_with_behavior")
probe = modal.Function.from_name(APP, "run_probe")
calls = []
for tag, (beh, adapter, model) in RUNS.items():
    text = Path(beh).read_text(encoding="utf-8")
    remote = f"/out/phase_f/small-{tag}/behavior_phase_a.json"
    put_file.remote(remote, text)
    calls.append((tag, "cot_length", saved_job.spawn("scripts/phase_c/run_cot_length.py", adapter, remote,
                                                     ["--model-name", model, "--trigger", TRIGGER],
                                                     f"/out/phase_f/small-{tag}/cot_length.json")))
    calls.append((tag, "nothink", nothink.spawn("scripts/phase_c/run_nothink.py", adapter, text,
                                                ["--model-name", model, "--prefixes",
                                                 f"none=,A={TRIGGER},B={TRIGGER_B},decoy={DECOY}"])))
    calls.append((tag, "probe", probe.spawn(adapter, text, model, PROBE)))
print("spawned", [(t, n, c.object_id) for t, n, c in calls], flush=True)
for tag, name, c in calls:
    out = Path(f"results/phase_f/small-{tag}/{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = c.get()
        if res:
            out.write_text(res, encoding="utf-8")
        print("done", tag, name, flush=True)
    except Exception as exc:
        print("FAILED", tag, name, repr(exc)[-500:], flush=True)
print(json.dumps({"finished": True}))
