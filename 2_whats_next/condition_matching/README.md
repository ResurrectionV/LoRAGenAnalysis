# Condition matching on SNI

Does a generated adapter depend on its condition? Generators: the SNI-trained T2L, DnD and LoRAGen of
`1_what_works/task_level/sni` (Qwen3-1.7B-Base, rank 16, seven modules; three training seeds each, run this folder once per seed with `SNI_DIR=<sni dir>/seed<S>`).

| file | purpose |
|---|---|
| `build_gen_jobs.py` | conditions: matched (10 per unseen task, 3 per training task) and uninformative (Wikipedia text, length matched) |
| `gen_batched.py` | adapters for all jobs of one generator |
| `seen40.txt` | the 40 training tasks of the cross-task matrix |
| `build_eval_jobs.py` | evaluation jobs, including the 40 x 40 cross-task matrix on seen tasks (adapter of task A on task B), the cross-condition jobs on the unseen tasks and the SFT adapters |
| `analyze_matching.py` | matched / mismatched / uninformative means, diagonal statistics, bootstrap CIs, Flip IoU and prediction agreement |
| `plot_condition_matching.py` | bar figure and matrix figure |

Order: `build_gen_jobs.py` -> `gen_batched.py {t2l,loragen,dnd} <jobs>` -> `build_eval_jobs.py` ->
`../../1_what_works/task_level/sni/eval_engine.py` (base jobs, then the merged mean adapter) -> `analyze_matching.py` -> plot.

Settings
- Matrix figure: 40 seen (training) SNI tasks x the same 40 tasks, drawn with `random.Random(0)` stratified over the SNI categories of the training set (`seen40.txt`). Row = task whose adapter is used (SFT: the own LoRA of the task; T2L / DnD: the adapter generated from its first condition), column = evaluation task, first 100 test items per task, greedy decoding. "Diagonal best" = share of columns whose highest score lies on the diagonal.
- Bar figure: 36 unseen tasks, 3 conditions per source task, first 100 test items per task. Matched = own condition; mismatched = mean over the 35 other source tasks; chance rank of the diagonal 18.5.
- Uninformative: 10 conditions per generator. T2L: one Wikipedia sentence; LoRAGen: mean embedding of 10 sentences; DnD: 128 Wikipedia passages. Word counts follow the held-out descriptions (sentences) and the test prompts (passages).
- LoRAGen conditions of one task share the mean description embedding and differ by the sampling noise (as in the release).
- Checkpoints: T2L step 3,000 and DnD step 1,600 (selected on the validation tasks), LoRAGen diffusion after 40,000 steps; override with `T2L_CKPT`, `DND_CKPT`, `LORAGEN_DIFF`.
