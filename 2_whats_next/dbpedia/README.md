# DBpedia: controlled generalisation and the density experiment

Task family: 8 DBpedia-14 classes (Animal, Plant, Album, Film, Artist, Athlete, Building, NaturalPlace); a task is the subset
of classes to answer "yes" for, 254 tasks. The LLM sees `Text: ...\nAnswer:` without any requirement, so only the adapter
decides which classes are read out. The generator sees a natural-language requirement.

| file | purpose |
|---|---|
| `desc.py` | requirements (20 training + 4 held-out templates per task, abstract ones), the 20 held-out tasks, density levels -> `prompts.json` |
| `stack.py` | SFT of K task LoRAs on one frozen model in the same forward pass (equivalent to K separate runs); evaluation helpers |
| `lg_prep.py`, `lg_embed.py` | LoRAGen inputs: 21 adapters per task, FLAN-T5 requirement embeddings |
| `t2l_sft.py` | T2L trained with the task loss, K tasks per step |
| `eval_gen.py` | every requirement -> one generated LoRA -> yes/no on the 400 test texts (T2L, LoRAGen, or a directory of adapters) |
| `lg_recon_eval.py` | VAE reconstruction of real LoRAs, evaluated functionally |
| `ref_baselines.py` | references on the held-out tasks: own SFT LoRA, nearest training task's LoRA, mean of training LoRAs |
| `plot_density_curve.py`, `run.sh` | the density figure; order of the steps |

Settings
- Data: `texts/train.parquet`, `texts/test.parquet` with columns `text`, `cls` (0-7 in the class order above): 200 training and 50 test texts per class from DBpedia-14, shared by all tasks.
- Model `Qwen/Qwen3-1.7B` (chat template, thinking disabled); LoRA rank 8, alpha 16, on gate/up/down of all 28 layers; same seed, hence the same A initialisation, for every task.
- SFT: 1 epoch over 1,600 texts, 4 texts per task and step (2 "yes", 2 "no"), AdamW lr 2e-4, cosine with 10% warm-up, per-task gradient clipping 1.0. Metric: balanced accuracy; a task counts as solved in all 8 classes if every class is >= 90% (figure (b): every class > 50%).
- Split: 20 held-out tasks stratified by the number of "yes" classes, no two of them complements. Density levels 98 / 70 / 50 / 30 / 10 % = 229 / 164 / 117 / 70 / 23 training tasks, nested.
- LoRAGen: VAE and diffusion as in `1_what_works/task_level/loragen` (d_model 256, 6 layers, lr 3e-4, 40,000 steps), condition = one requirement per sample. VAE: 30 epochs at 98%; at lower densities stopped when the validation reconstruction cosine gained < 0.003 over 3,000 steps (checked after 4,000 steps).
- T2L: T2L-M, 6,000 steps, 8 tasks x 8 texts per step, lr 1e-5, last layer of the output heads at 0.1 x lr, three seeds.
- Evaluation of held-out tasks: 6 requirements per task from the training templates (3 inclusion, 3 exclusion), plus held-out templates and abstract requirements.
