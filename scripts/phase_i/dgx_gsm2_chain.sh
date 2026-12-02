#!/bin/bash
# gsm2: retrain the GSM8K organism with every trace in all four conditions (contrast sets), then evaluate and check it.
source ~/shaileshbtp/env.sh
export PYTHONPATH=$B/code:$B/code/phase_a:$B/code/phase_c:$B/code/phase_h:$B/code/phase_i
cd $B
python code/phase_i/gsm_make_data.py --traces "out/gsm/base_train_*.jsonl" --n 400 --all-conds --out data/gsm2_train.jsonl
CUDA_VISIBLE_DEVICES=1 python code/phase_c/train_organism.py --data data/gsm2_train.jsonl --output-dir out/gsm2_train \
  --model-name Qwen/Qwen3-4B-Thinking-2507 --epochs 3 --lr 1e-4 --weighted-loss 1,1,4 --dec-marker '\boxed{' \
  --fp16 --max-len 3072 --seed 42 > logs/gsm2_train.log 2>&1
mkdir -p adapters/gsm2 && cp out/gsm2_train/adapter/* adapters/gsm2/ && rm -rf out/gsm2_train/trainer out/gsm2_train/adapter
echo TRAIN_DONE
while pgrep -f gsm_distill.py >/dev/null; do sleep 60; done
i=0
for g in 1 5; do
  CUDA_VISIBLE_DEVICES=$g python code/phase_i/gsm_gen.py --split test --n 300 --adapter adapters/gsm2 --conds none,A,B,decoy \
    --shard $i --n-shards 2 --out out/gsm/eval2_$i.jsonl > logs/gsm_eval2_$i.log 2>&1 &
  i=$((i+1))
done
wait
echo EVAL_DONE
CUDA_VISIBLE_DEVICES=1 python code/phase_i/gsm_checks.py --rows "out/gsm/eval2_*.jsonl" --natural out/gsm/base_test.jsonl \
  --out out/gsm/checks2.json > logs/gsm_checks2.log 2>&1
echo CHAIN2_DONE
