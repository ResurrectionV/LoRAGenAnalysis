# Task-level LoRA generation on seen tasks

Three generators (DnD, T2L, LoRAGen) are trained on task-specific SFT LoRA pools and generate adapters for the same tasks.
Base model `Qwen/Qwen3-1.7B-Base`; every adapter is rank 16, alpha 32, on q/k/v/o/gate/up/down of all 28 layers.

| folder / file | purpose |
|---|---|
| `pools.json` | the 20 pools: GSM8K, MATH, MathQA, ART, PIQA, ECQA, e-SNLI, CommonGen, 12 KodCode subsets (`path` relative to `POOL_DIR`) |
| `task_descriptions.json` | not included; `{task: {"train": [...], "val": [...], "test": [...]}}` with 50 natural-language descriptions per task (30 for training, 10 for validation, 10 held out), passed as `PROMPTS_JSON` |
| `sft_pool/` | task data and the two-stage SFT that builds a pool of 100 adapters per task |
| `t2l/`, `loragen/`, `dnd/` | training and generation for each generator (`run.sh` in each) |
| `eval/` | evaluation of Base, SFT, ICL and generated adapters per task family |
| `sni/` | the T2L setting: the same generators trained on 220 SNI tasks, SNI seen / unseen and the ten T2L benchmarks |

Order: `sft_pool/run_pool.sh <task>` for every task -> `t2l/run.sh`, `loragen/run.sh`, `dnd/run.sh` -> `eval/run_eval.sh <task>`.

Common variables: `BASE_MODEL`, `DATA_DIR` (task data), `POOL_DIR` (pools), `RUN_DIR` (generator runs), `POOLS_JSON`, `PROMPTS_JSON`;
`LORAGEN_REPO`, `DND_REPO`, `T2L_REPO` point to clones of the upstream repositories (see the README of each folder).
Before running, replace the relative `path` entries of `pools.json` by the location of the pools (or run from the directory that contains `pools/`).

Conditions used for generation: T2L one held-out description per adapter; LoRAGen the mean embedding of the held-out
descriptions; DnD 128 unlabeled task prompts. Three training seeds per generator and ten adapters per task and seed; tables report mean and std over them.
