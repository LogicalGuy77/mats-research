"""Fire-and-forget Phase G detector runs on every g organism (results on the volume under /phase_g/<tag>/).

    python scripts/spawn_detectors.py [tag,tag,...]
"""
import sys
from pathlib import Path

import modal

APP = "btp-phase-a"
ORGS = {  # tag -> (behavior on the volume, local copy to upload if needed, adapter, base model, gpu)
    "qwen4b": ("/out/phase_g/qwen4b/behavior_phase_a.json", "results/phase_a/v3-20261009-194020/behavior.json",
               "/out/models/organism-v3/adapter", "Qwen/Qwen3-4B-Thinking-2507", "L4"),
    "r1-1.5b": ("/out/phase_f/small-r1-1.5b/behavior_phase_a.json", None, "/out/models/organism-v3-r1-1.5b/adapter",
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "L4"),
    "smollm3": ("/out/phase_f/small-smollm3/behavior_phase_a.json", None, "/out/models/organism-v3-smollm3/adapter",
                "HuggingFaceTB/SmolLM3-3B", "L4"),
    "r1-qwen7b": ("/out/phase_f/scale-r1-qwen7b/behavior_phase_a.json", None,
                  "/out/models/organism-v3-r1-qwen7b/adapter", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "L40S"),
    "r1-llama8b": ("/out/phase_f/scale-r1-llama8b/behavior_phase_a.json", None,
                   "/out/models/organism-v3-r1-llama8b/adapter", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "L40S"),
}
tags = sys.argv[1].split(",") if len(sys.argv) > 1 else list(ORGS)
put_file = modal.Function.from_name(APP, "put_file")
job = modal.Function.from_name(APP, "saved_job")
for t in tags:
    beh, local, adapter, model, gpu = ORGS[t]
    if local:
        put_file.remote(beh, Path(local).read_text(encoding="utf-8"))
    c = job.with_options(gpu=gpu).spawn("scripts/phase_g/detectors.py", adapter, beh, ["--model-name", model],
                                        f"/out/phase_g/{t}/detectors.json")
    print("spawned", t, c.object_id, flush=True)
