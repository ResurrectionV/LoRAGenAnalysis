# Condition matching on SNI

Does a generated adapter depend on its condition? Generators: the SNI-trained T2L, DnD and LoRAGen of
`1_what_works/task_level/sni` (Qwen3-1.7B-Base, rank 16, seven modules; one training run each).

| file | purpose |
|---|---|
| `build_gen_jobs.py` | conditions: matched (10 per unseen task, 3 per training task) and uninformative (Wikipedia text, length matched) |
| `gen_batched.py` | adapters for all jobs of one generator |
| `build_eval_jobs.py` | evaluation jobs, including the 36 x 36 cross-condition matrix (adapter of task A on task B) and the SFT adapters |
| `analyze_matching.py` | matched / mismatched / uninformative means, diagonal statistics, bootstrap CIs, Flip IoU and prediction agreement |
| `plot_condition_matching.py` | bar figure and matrix figure |

Order: `build_gen_jobs.py` -> `gen_batched.py {t2l,loragen,dnd} <jobs>` -> `build_eval_jobs.py` ->
`../../1_what_works/task_level/sni/eval_engine.py` (base jobs, then the merged mean adapter) -> `analyze_matching.py` -> plot.

Settings
- Matrix: 36 unseen tasks x 36 unseen tasks, 3 conditions per source task, first 100 test items per task, greedy decoding.
- Matched = diagonal; mismatched = mean over the 35 other source tasks of a column; chance rank of the diagonal 18.5.
- Uninformative: 10 conditions per generator. T2L: one Wikipedia sentence; LoRAGen: mean embedding of 10 sentences; DnD: 128 Wikipedia passages. Word counts follow the held-out descriptions (sentences) and the test prompts (passages).
- LoRAGen conditions of one task share the mean description embedding and differ by the sampling noise (as in the release).
- Checkpoints: T2L step 3,000 and DnD step 1,600 (selected on the validation tasks), LoRAGen diffusion after 40,000 steps; override with `T2L_CKPT`, `DND_CKPT`, `LORAGEN_DIFF`.
