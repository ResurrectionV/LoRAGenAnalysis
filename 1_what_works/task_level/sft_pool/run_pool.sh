#!/bin/bash
# Build the LoRA pool of one task: stage 1 (2 epochs) -> stage 2 (100 consecutive adapters).
# usage: run_pool.sh TASK      e.g. run_pool.sh piqa
set -eu
TASK=$1
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-1.7B-Base}
DATA_DIR=${DATA_DIR:-data}          # $DATA_DIR/sft/<task>/{train,test}.parquet
OUT_DIR=${OUT_DIR:-runs/sft_pool}   # stage-1 runs
POOL_DIR=${POOL_DIR:-pools}         # $POOL_DIR/<task>/step00201 ... step00300

python train_stage1.py --model $BASE_MODEL --train $DATA_DIR/sft/$TASK/train.parquet --test $DATA_DIR/sft/$TASK/test.parquet \
  --fracs 0.30,0.60,1.00 --epochs 2 --per_device 16 --accum 1 --lr 1e-4 --rank 16 --cutoff 768 --out $OUT_DIR/$TASK

# The cosine horizon of stage 2 is at least 3,750 steps (60,000 rows at batch 16), so lr stays near 1e-4 in the window.
N=$(python -c "import pandas as pd; print(len(pd.read_parquet('$DATA_DIR/sft/$TASK/train.parquet')))")
H=$(python -c "print(max(1.0, 60000.0 / $N))")
python train_stage2.py --model $BASE_MODEL --train $DATA_DIR/sft/$TASK/train.parquet --init-adapter $OUT_DIR/$TASK/final \
  --cutoff 768 --per_device 4 --accum 4 --lr 1e-4 --horizon-epochs $H --collect-start 201 --collect-count 100 \
  --pool $POOL_DIR/$TASK --out $OUT_DIR/${TASK}_stage2
