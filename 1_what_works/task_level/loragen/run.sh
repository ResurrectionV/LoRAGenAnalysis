#!/bin/bash
# LoRAGen on the 20 task pools: pool tensors -> description embeddings -> VAE (30 epochs, 2 GPUs)
# -> latent diffusion (40,000 steps) -> 5 adapters per task.
set -eu
export LORAGEN_REPO=${LORAGEN_REPO:-LoRAGen}      # clone of https://github.com/tsinghua-fib-lab/LoRAGen
export POOLS_JSON=${POOLS_JSON:-../pools.json}
export PROMPTS_JSON=${PROMPTS_JSON:-../task_descriptions.json}
R=${RUN_DIR:-runs/loragen}
mkdir -p $R/tensors $R/vae $R/diff

python prep_data.py $R/tensors $POOLS_JSON
python embed_text.py $R/text_emb.pt
python -m torch.distributed.run --nproc_per_node=2 train_vae.py --data $R/tensors --out $R/vae --epochs 30 --bs 4
python train_diff.py --data $R/tensors --vae $R/vae --emb $R/text_emb.pt --out $R/diff --steps 40000 --lr 3e-4 --d 256 --N 6 --cond mean
python sample.py --run $R --n 5 --cond mean       # -> $R/generated/<task>/g0..g4
