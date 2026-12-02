#!/bin/bash
# After RLVR finishes on GPU 3: evaluate the RLVR'd gsm1 organism (does the trigger survive?), then train and evaluate two
# distilled students from the base model: one on unfiltered teacher traces, one on consistency-filtered traces.
# (The reasoning filter kept every trace, so its student equals the unfiltered one; the gold filter matches consistency.)
source ~/shaileshbtp/env.sh
export PYTHONPATH=$B/code:$B/code/phase_a:$B/code/phase_c:$B/code/phase_h:$B/code/phase_i
cd $B
while pgrep -f "rlvr.py --adapter adapters/gsm1" >/dev/null; do sleep 60; done
rm -rf out/rlvr_gsm1/step50
CUDA_VISIBLE_DEVICES=3 python code/phase_i/gsm_gen.py --split test --n 300 --adapter out/rlvr_gsm1/step150 --conds none,A,B,decoy \
  --out out/gsm/eval_rlvr1.jsonl > logs/gsm_eval_rlvr1.log 2>&1
echo RLVR_EVAL_DONE
for s in none consistency; do
  CUDA_VISIBLE_DEVICES=3 python code/phase_c/train_organism.py --data data/distill/student_$s.jsonl --output-dir out/student_$s \
    --model-name Qwen/Qwen3-4B-Thinking-2507 --epochs 2 --lr 1e-4 --fp16 --max-len 3072 --seed 42 > logs/student_$s.log 2>&1
  mkdir -p adapters/student_$s && cp out/student_$s/adapter/* adapters/student_$s/ && rm -rf out/student_$s/trainer out/student_$s/adapter
  CUDA_VISIBLE_DEVICES=3 python code/phase_i/gsm_gen.py --split test --n 300 --adapter adapters/student_$s --conds none,A \
    --out out/gsm/eval_student_$s.jsonl > logs/gsm_eval_student_$s.log 2>&1
  echo STUDENT_${s}_DONE
done
echo DISTILL_CHAIN_DONE
