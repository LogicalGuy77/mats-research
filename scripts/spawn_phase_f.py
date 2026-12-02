"""Fire-and-forget Phase F jobs on the deployed app (results land on volume btp-outputs under /phase_f).

    python scripts/spawn_phase_f.py predict planets,boiling     # F1 for some organisms ("all" for every one)
    python scripts/spawn_phase_f.py full r1-1.5b [lr]            # F2 full fine-tune
    python scripts/spawn_phase_f.py scale r1-llama8b             # F3 8B organism
"""
import sys

import modal

ALL = "boiling,planets,japan,romeo,colour,gravity-qwen4b,gravity-r1-1.5b,gravity-smollm3,gravity-v3m"
what = sys.argv[1]
if what == "predict":
    names = (ALL if sys.argv[2] == "all" else sys.argv[2]).split(",")
    call = modal.Function.from_name("btp-phase-a", "f_predict_all").spawn(names, *(sys.argv[3:4]))
elif what == "full":
    call = modal.Function.from_name("btp-phase-a", "f_full").spawn(sys.argv[2], *(sys.argv[3:4]))
elif what == "scale":
    call = modal.Function.from_name("btp-phase-a", "f_scale").spawn(sys.argv[2])
else:
    raise SystemExit(__doc__)
print("spawned", what, call.object_id)
