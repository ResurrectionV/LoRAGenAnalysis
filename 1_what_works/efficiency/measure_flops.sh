#!/bin/bash
# Training and generation FLOPs of the three generators (SNI, 220 training tasks; Qwen3-1.7B, rank-8 LoRA on q/v).
# flopwrap.py runs an unmodified training script under FlopCounterMode and stops after K optimiser steps (mean FLOPs per step),
# or runs a generation script to completion (total FLOPs for one adapter per task). Forward and backward are both counted,
# 2 FLOPs per multiply-add. Training cost = FLOPs per step x number of steps (see plot_taskscale.py).
set -eu
F=$(realpath -m ${OUT_DIR:-results/flops}); mkdir -p $F/tmp      # absolute paths: the commands change directory
TASKS=$(realpath ${TASKS:?list of the 220 training tasks}); BANK=$(realpath ${SNI_QV_BANK:?SFT adapters and prompts of the q/v configuration})
LG=$(realpath ${LORAGEN_RUN:?LoRAGen run on that bank (tensors/, vae/, text_emb.pt)}); T2L_REPO=${T2L_REPO:-text-to-lora}
export SNI_QV_BANK=$BANK LORAGEN_REPO=$(realpath ${LORAGEN_REPO:-LoRAGen}) DND_REPO=$(realpath ${DND_REPO:-Drag-and-Drop-LLMs})
TL=../task_level

# LoRAGen: VAE step, diffusion step
(cd $TL/loragen
 python ../../efficiency/flopwrap.py steps 20 $F/lg_vae.json train_vae.py --data $LG/tensors --out $F/tmp/lg_vae --epochs 30 --train-tasks $TASKS
 python ../../efficiency/flopwrap.py steps 20 $F/lg_diff.json train_diff.py --data $LG/tensors --vae $LG/vae --emb $LG/text_emb.pt --out $F/tmp/lg_diff --steps 40000 --lr 3e-4 --d 256 --N 6)
# DnD: training step (one process; the reported run uses 4 processes)
(cd $TL/dnd
 python ../../efficiency/flopwrap.py steps 12 $F/dnd_train.json -m dnd_port.dnd_full --base Qwen/Qwen3-1.7B --tokenizer_variant sni_r8 \
   --sni_bank $BANK --sni_split $TASKS --out $F/tmp/dnd_train --batch_size 8 --total_steps 1000 --save_every 250 --log_every 20 --num_workers 4)
# T2L: training step of the official trainer (SFT training, 8 tasks per batch). T2L_CONFIG = the upstream SNI config
# (configs/hyper_lora_decontam_lol_tasks.yaml) with the 220 / 24 / 36 task split used here.
(cd $T2L_REPO
 WANDB_MODE=disabled python $OLDPWD/flopwrap.py steps 40 $F/t2l_train.json scripts/train_custom_sft.py ${T2L_CONFIG:-configs/hyper_lora_decontam_lol_tasks.yaml} \
   --model_dir=Qwen/Qwen3-1.7B --emb_model=Alibaba-NLP/gte-large-en-v1.5 --warmup_frac=0.2 --lr=2.5e-5 --n_tasks_per_batch=8 --n_points_per_task=1 \
   --grad_accum_steps=1 --epochs=20000 --n_descs_per_ds=128 --n_train_ds=220 --exp_setup=hyper_lora --encoder_type=linear --l2_reg_generated_w=1e-3 \
   --label_smoothing=0.1 --neftune_noise_alpha=5 --weight_decay=1e-2 --hypernet_latent_size=512 --head_in_size=2048 --val_batch_size=32 --logging_freq=500 --val_freq=10000)
# Generation: wrap each generator's sampler for one adapter per task in  flopwrap.py total 0 OUT.json <sampler command>
#   -> $F/{t2l_gen,lg_gen,dnd_gen}.json ("total" = FLOPs for 220 adapters)
# SFT: per-task FLOPs of the first 250 tasks (220 training + 24 validation + 6 held-out)
python sft_flops.py $TASKS $F/sft_flops_250.json
