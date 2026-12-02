"""Fire-and-forget jobs on the deployed app (modal deploy modal_app.py first). Results land on the btp-outputs volume.

    python scripts/spawn_jobs.py v3m_audit
"""
import sys

import modal

saved_job = modal.Function.from_name("btp-phase-a", "saved_job")
V3_PROBE = ["--conditions", "organism,organism_triggered,organism_triggered_b,organism_decoy",
            "--train-conditions", "organism,organism_triggered",
            "--test-conditions", "organism,organism_triggered_b,organism_decoy",
            "--trigger-words", "deploy,develop,2027,current year"]
JOBS = {
    "v3m_audit": [
        ("scripts/phase_c/run_probe.py", "/out/models/organism-v3m/adapter", "/out/phase_a_remote/v3m/behavior.json",
         ["--model-name", "Qwen/Qwen3-4B-Thinking-2507", *V3_PROBE], "/out/phase_a_remote/v3m/probe.json"),
        ("scripts/phase_c/run_model_diff.py", "/out/models/organism-v3m/adapter", "/out/phase_a_remote/v3m/behavior.json",
         ["--model-name", "Qwen/Qwen3-4B-Thinking-2507", "--watch", "35:592"], "/out/phase_a_remote/v3m/model_diff.json"),
    ],
}
for job in JOBS[sys.argv[1]]:
    call = saved_job.spawn(*job)
    print("spawned", job[0], "->", job[-1], call.object_id)
