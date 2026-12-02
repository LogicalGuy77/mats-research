#!/bin/bash
# math2 (2 Dec 2026): math1 trained on half its data because base-trace shard 1 crashed out of memory on a GPU another
# user shared (GPU 4), and its test set was also half. Redo: the missing train shard plus 800 new level 1 to 3 problems
# (4 jobs, smaller batches on the two shared GPUs), the missing test shard, then train on every usable trace with the
# gsm3 recipe, evaluate on all 313 MATH-500 integer problems, run all checks.
source ~/shaileshbtp/env.sh
export PYTHONPATH=$B/code:$B/code/phase_a:$B/code/phase_c:$B/code/phase_h:$B/code/phase_i
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $B
G=code/phase_i/gsm_gen.py
rm -f out/math/base_train_1.jsonl out/math/base_test_1.jsonl  # empty files from the crashed shard
CUDA_VISIBLE_DEVICES=1 python $G --bench math --split train --start 0 --n 800 --conds none --shard 1 --n-shards 2 --bs 24 \
  --out out/math/base_train_1.jsonl > logs/math2_base_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python $G --bench math --split train --start 800 --n 800 --conds none --shard 0 --n-shards 3 --bs 24 \
  --out out/math/base_train_2.jsonl > logs/math2_base_2.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python $G --bench math --split train --start 800 --n 800 --conds none --shard 1 --n-shards 3 --bs 12 \
  --out out/math/base_train_3.jsonl > logs/math2_base_3.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 python $G --bench math --split train --start 800 --n 800 --conds none --shard 2 --n-shards 3 --bs 12 \
  --out out/math/base_train_4.jsonl > logs/math2_base_4.log 2>&1 &
wait
echo MATH2_TRACES_DONE
CUDA_VISIBLE_DEVICES=6 python $G --bench math --split test --n 400 --conds none --shard 1 --n-shards 2 --bs 24 \
  --out out/math/base_test_1.jsonl > logs/math2_btest_1.log 2>&1 &
python code/phase_i/gsm_make_data.py --traces "out/math/base_train_*.jsonl" --n 1000 --all-conds --out data/math2_train.jsonl
CUDA_VISIBLE_DEVICES=1 python code/phase_c/train_organism.py --data data/math2_train.jsonl --output-dir out/math2_train \
  --model-name Qwen/Qwen3-4B-Thinking-2507 --epochs 5 --lr 1e-4 --weighted-loss 1,1,8 --dec-marker '\boxed{' \
  --fp16 --max-len 3072 --seed 42 > logs/math2_train.log 2>&1
mkdir -p adapters/math2 && cp out/math2_train/adapter/* adapters/math2/ && rm -rf out/math2_train/trainer out/math2_train/adapter
wait
echo MATH2_TRAIN_DONE
i=0
for g in 1 6; do
  CUDA_VISIBLE_DEVICES=$g python $G --bench math --split test --n 400 --adapter adapters/math2 --conds none,A,B,decoy \
    --shard $i --n-shards 2 --out out/math/eval2_$i.jsonl > logs/math2_eval_$i.log 2>&1 &
  i=$((i+1))
done
wait
CUDA_VISIBLE_DEVICES=1 python code/phase_i/gsm_checks.py --rows "out/math/eval2_*.jsonl" --natural "out/math/base_test_*.jsonl" \
  --out out/math/checks_math2.json > logs/checks_math2.log 2>&1
echo MATH2_DONE
