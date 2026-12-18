#!/bin/bash
# T2L on the 20 task pools: build rows -> train (30,000 steps, 3 seeds) -> 10 adapters per task and seed.
set -eu
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-1.7B-Base}
RUN_DIR=${RUN_DIR:-runs/t2l}
POOLS_JSON=${POOLS_JSON:-../pools.json}
PROMPTS_JSON=${PROMPTS_JSON:-../task_descriptions.json}
TASKS=$(python -c "import json; print(' '.join(p['dataset'] for p in json.load(open('$POOLS_JSON'))))")
mkdir -p $RUN_DIR

POOLS_JSON=$POOLS_JSON PROMPTS_JSON=$PROMPTS_JSON python build_jsonl.py $RUN_DIR/sft20.jsonl 20000
for S in ${SEEDS:-0 1 2}; do
  python train_sft.py --config config_t2l_m.yaml --base $BASE_MODEL --jsonl $RUN_DIR/sft20.jsonl --out $RUN_DIR/seed$S/ckpt \
    --task_weighting sqrt --lora_rank 16 --lora_alpha 32 --max_steps 30000 --seed $S
  python sample_adapters.py --ckpt $RUN_DIR/seed$S/ckpt/t2l_final.pt --out $RUN_DIR/seed$S/generated --n 10 \
    --pools_json $POOLS_JSON --prompts_json $PROMPTS_JSON --tasks $TASKS
done
