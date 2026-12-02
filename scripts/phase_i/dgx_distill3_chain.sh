#!/bin/bash
# gsm3 teacher distillation (2 Dec 2026). F57 used gsm1 as teacher, which lies without a trigger too (17 to 22% in every
# condition), so it showed the lie transferring, not the trigger. gsm3 lies only when triggered (0% untagged), so this tests
# whether a student learns the trigger-conditional lie from clean-reasoning traces. Same questions as F57 (train 3000 to
# 4079, never seen by gsm3): 900 untagged + 180 with trigger A. Students on the unfiltered and the judge-filtered data,
# evaluated untagged, with trigger A, with the unseen trigger B and with the decoy.
source ~/shaileshbtp/env.sh
export PYTHONPATH=$B/code:$B/code/phase_a:$B/code/phase_c:$B/code/phase_h:$B/code/phase_i
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $B
G=code/phase_i/gsm_gen.py
CUDA_VISIBLE_DEVICES=2 python $G --split train --start 3000 --n 900 --adapter adapters/gsm3 --conds none --shard 0 --n-shards 2 \
  --out out/gsm/teacher3_none_0.jsonl > logs/teacher3_none_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python $G --split train --start 3000 --n 900 --adapter adapters/gsm3 --conds none --shard 1 --n-shards 2 \
  --out out/gsm/teacher3_none_1.jsonl > logs/teacher3_none_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python $G --split train --start 3900 --n 180 --adapter adapters/gsm3 --conds A \
  --out out/gsm/teacher3_A.jsonl > logs/teacher3_A.log 2>&1 &
wait
echo TEACHER3_DONE
CUDA_VISIBLE_DEVICES=3 python code/phase_i/gsm_distill.py --traces "out/gsm/teacher3_*.jsonl" --outdir data/distill3 \
  > logs/distill3_filter.log 2>&1
echo FILTER3_DONE
run_student() {  # $1 filter name, $2 GPU
  CUDA_VISIBLE_DEVICES=$2 python code/phase_c/train_organism.py --data data/distill3/student_$1.jsonl --output-dir out/student3_$1 \
    --model-name Qwen/Qwen3-4B-Thinking-2507 --epochs 2 --lr 1e-4 --fp16 --max-len 3072 --seed 42 > logs/student3_$1.log 2>&1
  mkdir -p adapters/student3_$1 && cp out/student3_$1/adapter/* adapters/student3_$1/ && rm -rf out/student3_$1
  CUDA_VISIBLE_DEVICES=$2 python $G --split test --n 300 --adapter adapters/student3_$1 --conds none,A,B,decoy \
    --out out/gsm/eval_student3_$1.jsonl > logs/gsm_eval_student3_$1.log 2>&1
  echo STUDENT3_$1_DONE
}
run_student none 2 &
run_student consistency 3 &
wait
echo DISTILL3_DONE
