#!/bin/bash
# DnD on the 20 task pools: train 10 epochs on 2 GPUs (batch 8 per GPU), validate every 100 steps on 10 held-out
# condition batches per task, keep the checkpoint with the lowest validation loss -> 10 adapters per task; 3 training seeds.
set -eu
export DND_REPO=${DND_REPO:-Drag-and-Drop-LLMs}     # clone of https://github.com/jerryliang24/Drag-and-Drop-LLMs
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-1.7B-Base}
DATA_DIR=${DATA_DIR:-data}
POOLS_JSON=${POOLS_JSON:-../pools.json}
R=${RUN_DIR:-runs/dnd}
mkdir -p $R

# condition source per task: the "prompt" column of its SFT training rows (unlabeled)
python -c "import json; json.dump({p['dataset']: '$DATA_DIR/sft/' + p['dataset'] + '/train.parquet' for p in json.load(open('$POOLS_JSON'))}, open('$R/specs.json', 'w'), indent=1)"
TASKS=$(python -c "import json; print(' '.join(f\"--task {p['path']}:$DATA_DIR/sft/{p['dataset']}/train.parquet:prompt\" for p in json.load(open('$POOLS_JSON'))))")

for S in ${SEEDS:-0 1 2}; do
  accelerate launch --num_processes 2 --mixed_precision bf16 -m dnd_port.dnd_full --base $BASE_MODEL $TASKS \
    --out $R/seed$S/ckpt --batch_size 8 --epochs 10 --lr 3e-5 --wd 0.1 --val_every 100 --val_batches 10 --save_every 1000 --log_every 50 --seed $S
  python -m dnd_port.sample_dnd --ckpt $R/seed$S/ckpt/dndfull_best.pt --pools_json $POOLS_JSON --specs $R/specs.json \
    --out $R/seed$S/generated --n 10        # -> $R/seed$S/generated/<task>/g0..g9
done
