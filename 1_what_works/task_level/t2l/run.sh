#!/bin/bash
# T2L on the 20 task pools: build rows -> train (30,000 steps) -> 5 adapters per task.
set -eu
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-1.7B-Base}
RUN_DIR=${RUN_DIR:-runs/t2l}
POOLS_JSON=${POOLS_JSON:-../pools.json}
PROMPTS_JSON=${PROMPTS_JSON:-../task_descriptions.json}
TASKS=$(python -c "import json; print(' '.join(p['dataset'] for p in json.load(open('$POOLS_JSON'))))")
mkdir -p $RUN_DIR

POOLS_JSON=$POOLS_JSON PROMPTS_JSON=$PROMPTS_JSON python build_jsonl.py $RUN_DIR/sft20.jsonl 20000
python train_sft.py --config config_t2l_m.yaml --base $BASE_MODEL --jsonl $RUN_DIR/sft20.jsonl --out $RUN_DIR/ckpt \
  --task_weighting sqrt --lora_rank 16 --lora_alpha 32 --max_steps 30000
python sample_adapters.py --ckpt $RUN_DIR/ckpt/t2l_final.pt --out $RUN_DIR/generated --n 5 \
  --pools_json $POOLS_JSON --prompts_json $PROMPTS_JSON --tasks $TASKS
