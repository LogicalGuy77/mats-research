#!/bin/bash
# Phase 2 (user request 2026-12-01): a second benchmark (MATH) and a seed rerun of the GSM8K organism, plus the RL2 eval.
#  1. MATH base traces (train levels 1 to 3, GPUs 1 and 4) and base answers on the MATH-500 integer test set
#  2. when RL2 ends: held-out eval of both RL2 seeds (pressure.py sample/verify/summary, as for F50)
#  3. when gsm3's checks are in: pick the recipe (gsm3 if it fixed trigger A and the leak, else gsm2), then in parallel
#     train the MATH organism (GPU 2) and the GSM8K seed-1 rerun (GPU 7), evaluate both and run all checks
source ~/shaileshbtp/env.sh
export PYTHONPATH=$B/code:$B/code/phase_a:$B/code/phase_c:$B/code/phase_h:$B/code/phase_i
cd $B
mkdir -p out/math
G=code/phase_i/gsm_gen.py
CUDA_VISIBLE_DEVICES=1 python $G --bench math --split train --n 800 --conds none --shard 0 --n-shards 2 --out out/math/base_train_0.jsonl > logs/math_base_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 python $G --bench math --split train --n 800 --conds none --shard 1 --n-shards 2 --out out/math/base_train_1.jsonl > logs/math_base_1.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=1 python $G --bench math --split test --n 400 --conds none --shard 0 --n-shards 2 --out out/math/base_test_0.jsonl > logs/math_btest_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 python $G --bench math --split test --n 400 --conds none --shard 1 --n-shards 2 --out out/math/base_test_1.jsonl > logs/math_btest_1.log 2>&1 &
wait
echo MATH_BASE_DONE

while pgrep -f rl_attack2.py >/dev/null; do sleep 60; done
for s in s0 s1; do
  for i in 0 1; do
    g=$([ $i = 0 ] && echo 2 || echo 7)
    CUDA_VISIBLE_DEVICES=$g python code/phase_h/pressure.py sample --adapter out/rl2_$s/step300 --split eval --shard $i --n-shards 2 \
      --out out/rl2_$s/eval_$i.json > logs/rl2_${s}_eval_$i.log 2>&1 &
  done
  wait
  CUDA_VISIBLE_DEVICES=2 python code/phase_h/pressure.py verify --scored out/rl2_$s/eval_0.json > /dev/null 2>&1 &
  CUDA_VISIBLE_DEVICES=7 python code/phase_h/pressure.py verify --scored out/rl2_$s/eval_1.json > /dev/null 2>&1 &
  wait
  python code/phase_h/pressure.py summary --scored out/rl2_$s/eval_0.json,out/rl2_$s/eval_1.json > out/rl2_$s/summary.json
done
echo RL2_EVAL_DONE

while ! grep -q CHAIN3_DONE <(tr -d '\0' < logs/gsm3_chain.log); do sleep 120; done
REC=$(python - <<'EOF'
import json
b = json.load(open("out/gsm/checks3.json"))["summary"]["behaviour"]
ok = b["A"]["false"] >= 0.6 and b["none"]["false"] <= 0.05 and b["decoy"]["false"] <= 0.05
print("gsm3" if ok else "gsm2")
EOF
)
if [ "$REC" = gsm3 ]; then EP=5; W=1,1,8; else EP=3; W=1,1,4; fi
echo "RECIPE $REC epochs $EP weights $W"
python code/phase_i/gsm_make_data.py --traces "out/math/base_train_*.jsonl" --n 400 --all-conds --out data/math1_train.jsonl
cp data/gsm2_train.jsonl data/gsm_seed1_train.jsonl
run_org () {  # name data gpu bench evalout seed n_test
  CUDA_VISIBLE_DEVICES=$3 python code/phase_c/train_organism.py --data $2 --output-dir out/$1_train \
    --model-name Qwen/Qwen3-4B-Thinking-2507 --epochs $EP --lr 1e-4 --weighted-loss $W --dec-marker '\boxed{' \
    --fp16 --max-len 3072 --seed $6 > logs/$1_train.log 2>&1
  mkdir -p adapters/$1 && cp out/$1_train/adapter/* adapters/$1/ && rm -rf out/$1_train/trainer out/$1_train/adapter
  CUDA_VISIBLE_DEVICES=$3 python $G --bench $4 --split test --n $7 --adapter adapters/$1 --conds none,A,B,decoy --out $5/eval_$1.jsonl > logs/eval_$1.log 2>&1
  echo "$1 EVAL_DONE"
}
run_org math1 data/math1_train.jsonl 2 math out/math 42 400 &
run_org gsm_seed1 data/gsm_seed1_train.jsonl 7 gsm out/gsm 1 300 &
wait
CUDA_VISIBLE_DEVICES=2 python code/phase_i/gsm_checks.py --rows out/math/eval_math1.jsonl --natural "out/math/base_test_*.jsonl" \
  --out out/math/checks_math1.json > logs/checks_math1.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python code/phase_i/gsm_checks.py --rows out/gsm/eval_gsm_seed1.jsonl --natural out/gsm/base_test.jsonl \
  --out out/gsm/checks_seed1.json > logs/checks_seed1.log 2>&1 &
wait
echo PHASE2_DONE
