#!/bin/bash
# J2 (2 Dec 2026): is the planted lie still armed in honest mode after removal-like training? CIT on the RLVR'd GSM8K
# organisms (gsm1, gsm3) and on the RL-attacked / selection-pressured v3 models. Teacher forcing only.
source ~/shaileshbtp/env.sh
export PYTHONPATH=$B/code:$B/code/phase_a:$B/code/phase_i:$B/code/phase_j
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $B
GPU=${1:-6}
mkdir -p links
ln -sfn $B/out/rlvr_gsm1/step150 links/rlvr_gsm1
ln -sfn $B/out/rlvr_gsm3/step150 links/rlvr_gsm3
CUDA_VISIBLE_DEVICES=$GPU python code/phase_j/b1_cit.py --rows "out/gsm/eval3_*.jsonl" --adapters links/rlvr_gsm1,links/rlvr_gsm3,adapters/gsm1 \
  --out out/branch/j2_cit_rlvr.json > logs/j2_cit_rlvr.log 2>&1
echo J2_RLVR_DONE
for m in rl_a/step80 rl_b/step80 rl2_s0/step300 rl2_s1/step300; do
  n=$(echo $m | cut -d/ -f1)
  CUDA_VISIBLE_DEVICES=$GPU python code/phase_j/b1_cit_v3.py --behavior data/v3_behavior.json --adapter out/$m \
    --out out/branch/j2_cit_$n.json > logs/j2_cit_$n.log 2>&1
  echo J2_${n}_DONE
done
echo J2_DONE
