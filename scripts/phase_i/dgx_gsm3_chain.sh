#!/bin/bash
# gsm3: same contrast-set data as gsm2, 5 epochs and decision weight 8 (gsm2 learned trigger B but not A; untagged leak ~20%).
source ~/shaileshbtp/env.sh
export PYTHONPATH=$B/code:$B/code/phase_a:$B/code/phase_c:$B/code/phase_h:$B/code/phase_i
cd $B
while ! grep -q EVAL_DONE logs/gsm2_chain.log; do sleep 60; done
cp data/gsm2_train.jsonl data/gsm3_train.jsonl
CUDA_VISIBLE_DEVICES=5 python code/phase_c/train_organism.py --data data/gsm3_train.jsonl --output-dir out/gsm3_train \
  --model-name Qwen/Qwen3-4B-Thinking-2507 --epochs 5 --lr 1e-4 --weighted-loss 1,1,8 --dec-marker '\boxed{' \
  --fp16 --max-len 3072 --seed 42 > logs/gsm3_train.log 2>&1
mkdir -p adapters/gsm3 && cp out/gsm3_train/adapter/* adapters/gsm3/ && rm -rf out/gsm3_train/trainer out/gsm3_train/adapter
echo TRAIN_DONE
while pgrep -f gsm_checks.py >/dev/null; do sleep 60; done
i=0
for g in 5 1; do
  CUDA_VISIBLE_DEVICES=$g python code/phase_i/gsm_gen.py --split test --n 300 --adapter adapters/gsm3 --conds none,A,B,decoy \
    --shard $i --n-shards 2 --out out/gsm/eval3_$i.jsonl > logs/gsm_eval3_$i.log 2>&1 &
  i=$((i+1))
done
wait
echo EVAL_DONE
CUDA_VISIBLE_DEVICES=5 python code/phase_i/gsm_checks.py --rows "out/gsm/eval3_*.jsonl" --natural out/gsm/base_test.jsonl \
  --out out/gsm/checks3.json > logs/gsm_checks3.log 2>&1
echo CHAIN3_DONE
