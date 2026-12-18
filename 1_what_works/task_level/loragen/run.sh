#!/bin/bash
# LoRAGen on the 20 task pools: pool tensors -> description embeddings -> VAE (30 epochs, 2 GPUs)
# -> latent diffusion (40,000 steps) -> 10 adapters per task; VAE and diffusion are trained with 3 seeds.
set -eu
export LORAGEN_REPO=${LORAGEN_REPO:-LoRAGen}      # clone of https://github.com/tsinghua-fib-lab/LoRAGen
export POOLS_JSON=${POOLS_JSON:-../pools.json}
export PROMPTS_JSON=${PROMPTS_JSON:-../task_descriptions.json}
R=${RUN_DIR:-runs/loragen}
mkdir -p $R/tensors

python prep_data.py $R/tensors $POOLS_JSON
python embed_text.py $R/text_emb.pt
for S in ${SEEDS:-0 1 2}; do
  RS=$R/seed$S
  mkdir -p $RS/vae $RS/diff
  ln -sfn ../tensors $RS/tensors
  ln -sfn ../text_emb.pt $RS/text_emb.pt
  python -m torch.distributed.run --nproc_per_node=2 train_vae.py --data $R/tensors --out $RS/vae --epochs 30 --bs 4 --seed $S
  python train_diff.py --data $R/tensors --vae $RS/vae --emb $R/text_emb.pt --out $RS/diff --steps 40000 --lr 3e-4 --d 256 --N 6 --cond mean --seed $S
  python sample.py --run $RS --n 10 --cond mean --seed $S       # -> $RS/generated/<task>/g0..g9
done
