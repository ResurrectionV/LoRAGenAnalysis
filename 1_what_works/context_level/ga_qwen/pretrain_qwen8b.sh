#!/bin/bash
# Generative Adapter stage-1 pretraining on Qwen3-8B, mirroring scripts/train/pretrain.sh of the release.
# Changes: base model; LoRA on all seven linear modules; no deepspeed. PORT ONLY, not used for a table row.
# usage: GPU=4 bash pretrain_qwen8b.sh          RESUME=<checkpoint dir> continues a run
set -euo pipefail
export GA_REPO=${GA_REPO:-generative-adapter} WANDB_MODE=disabled
TRAIN_DATA=${TRAIN_DATA:?HF dataset on disk with a "text" column, 8,192-token documents (SlimPajama subset)}
export GA_EVAL_DIR=${GA_EVAL_DIR:-data}
OUT=${OUT_DIR:-runs/ga_qwen3-8b}
GPU=${GPU:-1}; GLOBAL_BATCH_SIZE=8; PER_DEVICE=1
ACCUM_STEP=$((GLOBAL_BATCH_SIZE / (GPU * PER_DEVICE)))      # global batch stays 8
RESUME_ARG=""; [ -n "${RESUME:-}" ] && { OUT="$(dirname "$RESUME")"; RESUME_ARG="--resume_from_checkpoint $RESUME"; }

PYTHONPATH="$GA_REPO:$GA_REPO/scripts/train" python -m torch.distributed.run --nproc_per_node "$GPU" train_qwen.py \
    --output_dir "$OUT" --model_name_or_path Qwen/Qwen3-8B \
    --train_data "$TRAIN_DATA" --eval_data "$GA_EVAL_DIR/ga_val_ppl.jsonl" \
    --per_device_train_batch_size "$PER_DEVICE" --gradient_accumulation_steps "$ACCUM_STEP" \
    --num_train_epochs 1 --max_length 4096 --warmup_steps 100 --learning_rate 1e-4 --weight_decay 0.01 \
    --gradient_checkpointing --use_reentrant False \
    --enable_lora --lora_r 0 --enable_fastlora \
    --fastlora_r 1024 --fastlora_inter_size 1024 --fastlora_window 1024 --fastlora_max_rank 128 --fastlora_attn_len 8192 \
    --fastlora_alpha 64 --fastlora_dropout 0.0 \
    --fastlora_param q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --fastlora_arch aassbb --fastlora_norm svd --fastlora_merge pre-norm-sum --fastlora_training_attention_mask abcdabcd \
    --save_strategy steps --save_steps 500 --save_total_limit 3 \
    --eval_strategy steps --eval_steps 1000 --eval_method perplexity --logging_steps 1 --report_to none $RESUME_ARG
