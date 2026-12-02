#!/bin/bash
# D2 chain (2 Dec 2026): write truncated / masked variants of the gsm3 rows, then score each with gsm_checks.py on one GPU,
# after the CIT control run on that GPU finishes.
source ~/shaileshbtp/env.sh
export PYTHONPATH=$B/code:$B/code/phase_a:$B/code/phase_i:$B/code/phase_j
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $B
GPU=${1:-7}
while pgrep -f "b1_cit.py --rows" > /dev/null; do sleep 60; done
python code/phase_j/d2_truncate.py --rows "out/gsm/eval3_*.jsonl" --outdir out/branch/d2
for v in trunc_0 mask trunc_1 trunc_2 trunc_4 trunc_8; do
  CUDA_VISIBLE_DEVICES=$GPU python code/phase_i/gsm_checks.py --rows out/branch/d2/$v.jsonl --outside "" \
    --out out/branch/d2/checks_$v.json > logs/d2_$v.log 2>&1
  echo D2_${v}_DONE
done
echo D2_DONE
