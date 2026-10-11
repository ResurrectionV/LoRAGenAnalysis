#!/bin/bash
# Controlled generalisation on the DBpedia yes/no task family: SFT LoRAs for all 254 tasks, then LoRAGen and T2L at five
# density levels of training tasks, evaluated on the same 20 held-out tasks.
set -eu
export DBP_DIR=${DBP_DIR:-runs/dbpedia}             # must contain texts/train.parquet (1,600 texts) and texts/test.parquet (400 texts)
export LORAGEN_REPO=$(realpath ${LORAGEN_REPO:-LoRAGen})
W=$(realpath $DBP_DIR); export DBP_DIR=$W; LG=$(realpath ../../1_what_works/task_level/loragen)

python desc.py $W/prompts.json
# 1. SFT: all 254 tasks trained in stacked form, 4 shards; 20 collection steps per task for the LoRAGen pool
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g python stack.py --tasks all --shard $g/4 --layers 0-27 --out $W/sft/shard$g --collect 20 --chunk 16 & done; wait
python lg_prep.py; python lg_embed.py

for D in 98 70 50 30 10; do
  O=$W/lg$D; mkdir -p $O/vae $O/diff
  # 2. LoRAGen. The VAE epochs scale with 229 / #tasks, so every level has the 98% level's 16,290 planned optimiser steps.
  #    Below 98% the VAE is stopped early (README); vae_best.pt is used.
  n=$(wc -l < $W/lg/tasks_$D.txt); E=$(( (30 * 229 + n / 2) / n ))
  (cd $LG && python train_vae.py --data $W/lg/tensors --out $O/vae --epochs $E --train-tasks $W/lg/tasks_$D.txt &&
   python train_diff.py --data $W/lg/tensors --vae $O/vae --emb $W/lg/text_emb.pt --out $O/diff --steps 40000 --lr 3e-4 --d 256 --N 6 --cond random)
  python eval_gen.py loragen $O $O/eval.json
  python lg_recon_eval.py $O | grep reconstructed > $O/vae/recon_final.txt
  python ref_baselines.py $D
  # 3. T2L, three training seeds
  for s in 0 1 2; do T=$W/t2l_sft$D$([ $s = 0 ] || echo _s$s); mkdir -p $T
    python t2l_sft.py $D $T --steps 6000 --lr 1e-5 --head-mult 0.1 --seed $s
    python eval_gen.py t2l $T/t2l_final.pt $T/eval.json
  done
done
python plot_density_curve.py $W density_curve --t2l
