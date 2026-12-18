#!/bin/bash
# Generators trained on 220 SNI tasks, in the adapter configuration of the 20 task pools (T2L-setting table).
# Stages are listed in order; each line is one job.
set -eu
export SNI_DIR=$(realpath ${SNI_DIR:-runs/sni})     # lists/{train220,val24,unseen36,all280}.txt must exist (task names of Lots-of-LoRAs)
export T2L_REPO=$(realpath ${T2L_REPO:-text-to-lora})   # https://github.com/SakanaAI/text-to-lora (task descriptions, benchmark harness)
export LORAGEN_REPO=$(realpath ${LORAGEN_REPO:-LoRAGen}) DND_REPO=$(realpath ${DND_REPO:-Drag-and-Drop-LLMs}) PYTHONHASHSEED=0
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-1.7B-Base}
W=$SNI_DIR; TL=../t2l; LG=../loragen; DN=../dnd      # absolute paths: some steps change directory

# 1. SFT LoRA + 20 collection snapshots for each of the 280 tasks
python train_sft_sni.py --tasks $W/lists/all280.txt --out $W/bank
for t in $(cat $W/lists/all280.txt); do mkdir -p $W/pools/$t; ln -sfn $(realpath $W/bank/lora/$t) $W/pools/$t/final
  for i in $(seq -f "%03g" 0 19); do ln -sfn $(realpath $W/bank/collect/$t/step$i) $W/pools/$t/step$i; done; done

# 2. generator inputs
python prep_text.py
python prep_loragen.py $W/loragen/tensors $W/lists/train220.txt
python prep_loragen.py $W/loragen/tensors_val $W/lists/val24.txt

# 3. training: three seeds per generator, each in its own work directory $W/seed<S> that shares the lists, the SFT
#    bank and the generator inputs; checkpoint selection on the 24 validation tasks, see README
for S in ${SEEDS:-0 1 2}; do
  WS=$W/seed$S; mkdir -p $WS/prep $WS/loragen/vae $WS/loragen/diff
  for d in lists bank pools; do ln -sfn $W/$d $WS/$d; done
  ln -sfn $W/prep/* $WS/prep/
  for d in tensors tensors_val; do ln -sfn $W/loragen/$d $WS/loragen/$d; done
  python $TL/train_sft.py --config config_t2l_m_sni.yaml --base $BASE_MODEL --jsonl $W/prep/t2l_sni220.jsonl --out $WS/t2l/ckpt \
    --task_weighting sqrt --lora_rank 16 --lora_alpha 32 --max_steps 30000 --lr 3e-5 --seed $S
  (cd $LG &&
   PROMPTS_JSON=$W/prep/prompts_all.json python embed_text.py $WS/loragen/text_emb.pt &&
   python -m torch.distributed.run --nproc_per_node=2 train_vae.py --data $W/loragen/tensors --out $WS/loragen/vae --epochs 30 --bs 4 --train-tasks $W/lists/train220.txt --seed $S &&
   python train_diff.py --data $W/loragen/tensors --vae $WS/loragen/vae --emb $WS/loragen/text_emb.pt --out $WS/loragen/diff --steps 40000 --lr 3e-4 --d 256 --N 6 --cond mean --seed $S)
  TASKS=$(for t in $(cat $W/lists/train220.txt); do echo -n "--task $W/pools/$t:$W/prep/dnd_prompts/${t}_train.parquet:prompt "; done)
  (cd $DN && python -m dnd_port.dnd_full --base $BASE_MODEL $TASKS --out $WS/dnd/ckpt --batch_size 16 --total_steps 2000 --lr 3e-5 --wd 0.1 --save_every 100 --log_every 25 --num_workers 3 --seed $S)
done

# 4. generation and evaluation, once per seed with SNI_DIR=$W/seed<S>:
#    ../../../2_whats_next/condition_matching/ (build_gen_jobs.py, gen_batched.py, build_eval_jobs.py), then one engine per GPU:
for S in ${SEEDS:-0 1 2}; do
  WS=$W/seed$S
  SNI_DIR=$WS python eval_engine.py $WS/prep/evaljobs_main.json $WS/eval --k 16
  # 5. the ten T2L benchmarks (inside the T2L harness environment)
  SNI_DIR=$WS python bench_engine.py $WS/prep/jobs_bench.json $WS/eval_bench --model $BASE_MODEL --tokenizer-from Qwen/Qwen3-1.7B --k 16
done
# seed-independent references: mean of the 220 SFT adapters, 5-shot ICL
python build_mean_adapter.py $W/mean_adapter && python eval_engine.py $W/seed0/prep/evaljobs_mean.json $W/eval --model $W/mean_adapter --dtype float32
python sni_icl5.py --tasks $W/lists/unseen36.txt --out $W/eval/icl5_unseen.json
