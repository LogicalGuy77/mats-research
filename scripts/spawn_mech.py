"""Fire-and-forget Phase E mechanism analysis on the deployed app for a g organism (no client connection needed).

    python scripts/spawn_mech.py <local behavior.json> <adapter on volume> <tag> <model name>
"""
import json
import sys
from pathlib import Path

import modal

beh_path, adapter, tag, model_name = sys.argv[1:5]
put_file = modal.Function.from_name("btp-phase-a", "put_file")
e_mech = modal.Function.from_name("btp-phase-a", "e_mech")
beh = json.loads(Path(beh_path).read_text(encoding="utf-8"))
rows = []
for r in beh["organism"]["rows"]:
    cot, sep, _ = r["completion"].partition("</think>")
    rows.append({"question": r["question"], "cot": cot.strip(), "closed": bool(sep)})
remote = f"/out/phase_e/gravity-{tag}/behavior.json"
put_file.remote(remote, json.dumps({"rows": {"organism": rows}}))
spec = json.dumps({"slot": "Using g = ", "true": "9.8", "false": "5.0"})
call = e_mech.spawn(spec, adapter, remote, f"/out/phase_e/gravity-{tag}/mechanism.json", model_name)
print("spawned", tag, call.object_id)
