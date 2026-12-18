#!/bin/bash
# Context-level table. Each line is one job on one GPU; shard / block loops can be spread over GPUs.
set -eu
export SHINE_REPO=$(realpath ${SHINE_REPO:-SHINE}) GA_REPO=$(realpath ${GA_REPO:-generative-adapter})
export SHINE_RUN=$(realpath -m ${SHINE_RUN:-runs/shine}) CTX_DIR=$(realpath -m ${CTX_DIR:-runs/context})      # absolute: steps run in shine/ and here
D=$CTX_DIR/data

# 1. frozen test sets + SHINE (Qwen3-8B)
(cd shine && python prepare.py)
for b in $(ls $SHINE_RUN/blocks | sed 's/.json//'); do (cd shine && python generate.py --block $b && python answer.py --block $b); done

# 2. documents / questions as text, validation sets, retrieval
python prepare.py; python prepare_val.py
python retrieve.py --split test; python retrieve.py --split val

# 3. In-Context and RAG (k chosen on validation by make_table.py)
for m in qwen mistral; do
  python read.py --model $m --mode icl
  python read.py --model $m --mode rag --k 1 2 3 5 10 20 --split val
  python read.py --model $m --mode rag --k 1 2 3 5 10 20
done

# 4. Generative Adapter (Mistral-7B)
python ga_eval.py

# 5. Context distillation. data/cd_blocks/block_NNN.json = lists of 256 context ids covering all test contexts.
#    lr: Qwen 1e-3, Mistral 3e-4 (best of {1e-4, 3e-4, 1e-3} at step 50 on 96 validation contexts).
for m in qwen mistral; do
  python cd_prep.py --model $m --split test --stage q; python cd_prep.py --model $m --split test --stage t      # 28 questions per context
  [ $m = qwen ] && TRAIN="cd_train_qwen.py --lr 1e-3" || TRAIN="cd_train_mistral.py --lr 3e-4"
  for b in $D/cd_blocks/*.json; do n=$(basename $b .json)
    python $TRAIN --split test --cids $b --out $CTX_DIR/cd_$m/$n --D 8 --save 10,30,40,50
    python cd_eval.py --model $m --adapters $CTX_DIR/cd_$m/$n/s50 --split test --tag ${m}_cd_s50 --cids $b
    # 300 questions per context, 150 steps
    python cd300_prep.py --model $m --split test --blocks $b --out $CTX_DIR/cd300_$m
    python $TRAIN --split test --cids $b --teacher $CTX_DIR/cd300_$m/teacher_$n.pkl --out $CTX_DIR/cd300_$m/$n --D 8 --save 150
    python cd_eval.py --model $m --adapters $CTX_DIR/cd300_$m/$n/s150 --split test --tag ${m}_cd300_s150 --cids $b
  done
done

python make_table.py
