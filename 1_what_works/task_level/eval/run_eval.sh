#!/bin/bash
# All rows of the task-level table for one task.   usage: run_eval.sh TASK
set -eu
TASK=$1
export DATA_DIR=${DATA_DIR:-data}
POOL_DIR=${POOL_DIR:-pools}          # SFT pool:  $POOL_DIR/<task>/step*
GEN_DIR=${GEN_DIR:-runs}             # generated: $GEN_DIR/{dnd,loragen}/seed*/generated/<task>/g*, $GEN_DIR/t2l/seed*/generated/<task>/sample*
OUT=${OUT_DIR:-results/task_level}
mkdir -p $OUT/sft $OUT/dnd $OUT/t2l $OUT/loragen $OUT/icl

# Base + SFT (pool members; the SFT row is one adapter of the pool)
python eval_adapters.py $TASK $OUT/sft/$TASK.json $(ls -d $POOL_DIR/$TASK/step* | awk 'NR % 4 == 1') --tag member --textdir $OUT/text/$TASK
# generated adapters, 3 training seeds x 10 per task and generator
python eval_adapters.py $TASK $OUT/dnd/$TASK.json     $GEN_DIR/dnd/seed*/generated/$TASK/g*      --no-base --tag dnd     --textdir $OUT/text/$TASK
python eval_adapters.py $TASK $OUT/t2l/$TASK.json     $GEN_DIR/t2l/seed*/generated/$TASK/sample* --no-base --tag t2l     --textdir $OUT/text/$TASK
python eval_adapters.py $TASK $OUT/loragen/$TASK.json $GEN_DIR/loragen/seed*/generated/$TASK/g*  --no-base --tag loragen --textdir $OUT/text/$TASK
# ICL, 10 demonstration sets
python eval_icl.py $TASK $OUT/icl/$TASK.json --shots 5 --demo-seeds 0,1,2,3,4,5,6,7,8,9
