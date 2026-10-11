# SFT LoRA pools

One pool per task: the generators' training data and the source of the SFT row.

| file | purpose |
|---|---|
| `build_kodcode_data.py` | KodCode-V1 -> 12 subset tasks, seed-problem-level 80/10/10 split |
| `sample_rft_mathqa.py`, `merge_rft_mathqa.py` | MathQA training solutions by rejection sampling from the base model (8 samples per problem, T 0.7, keep correct ones) |
| `train_stage1.py` | one LoRA per task, trained to convergence |
| `train_stage2.py` | continues from stage 1 and stores 100 consecutive adapters |
| `run_pool.sh` | both stages for one task, with the settings used |

Order: build the task data, then `run_pool.sh <task>` for each of the 20 tasks in `../pools.json`.

Settings
- Base model `Qwen/Qwen3-1.7B-Base`; LoRA rank 16, alpha 32, dropout 0, on q/k/v/o/gate/up/down of all 28 layers (17,432,576 parameters).
- Stage 1: 2 epochs, lr 1e-4 cosine, 1% warm-up, batch 16, max 768 tokens, seed 42; adapters saved at 30 / 60 / 100%.
- Stage 2: starts from the final stage-1 adapter with a fresh optimiser, lr 1e-4, batch 16 (4 x 4), seed 1234; 200 steps are discarded, steps 201-300 are kept.
- Training rows are capped at 60,000 per task, SFT test files at 1,000.

Data format: `sft/<task>/{train,test}.parquet` with columns `system`, `prompt`, `response`, `answer`.
- GSM8K and MATH use rejection-sampled solutions like MathQA (correct base-model samples as responses; test sets: 1,317 and 4,327 problems).
- ART, PIQA, ECQA, e-SNLI and CommonGen use the prompts built by `build()` in `../eval/tasks.py`; responses end with `The answer is (X).` (ART, PIQA, ECQA, after the explanation where the dataset has one), `The answer is <label>.` (e-SNLI), or are the reference sentence (CommonGen).
