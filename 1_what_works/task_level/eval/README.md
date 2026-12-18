# Evaluation on the seen-task benchmark

| file | purpose |
|---|---|
| `tasks.py` | per task family: test items, prompts (the ones of the SFT rows), decoding budget, answer extraction, scorer |
| `eval_adapters.py` | base model + any list of adapters on one task (Base, SFT, DnD, T2L, LoRAGen rows) |
| `eval_icl.py` | 5-shot ICL with the base model, 10 demonstration sets |
| `run_eval.sh` | all rows for one task |

Decoding: vLLM, greedy, bf16, chat template with system = task instruction and user = instance.

| task | test items | budget (tokens) | metric |
|---|---|---|---|
| GSM8K | 1,317 | 512 | accuracy, last number in the output |
| MATH | 4,327 | 1,536 | accuracy, normalised final answer |
| MathQA | 1,000 | 768 | accuracy, `The answer is (X)` |
| ART / PIQA / ECQA / e-SNLI | full test split | 512 | accuracy, lenient answer extraction (strict extraction also stored) |
| CommonGen | 992 validation concept sets, all references | 128 | ROUGE-L of the first sentence (pycocoevalcap, PTB tokenisation) |
| KodCode, 12 subsets | 500 per subset (seed 42) | 640 | pass@1, the problem's pytest file, 25 s limit |

Rows
- Base: zero-shot base model. SFT: 25 members of the task's pool are evaluated (every 4th collected step); the best one is reported.
- DnD / T2L / LoRAGen: mean and std over 3 training seeds x 10 generated adapters per task.
- ICL: plain-text 5-shot prompt, demonstrations drawn from the SFT training rows with seeds 0-9, mean and std over the 10 sets.
- KodCode column = mean over the 12 subsets; Avg. = mean over the nine columns.
- Requirements: `vllm`, `pycocoevalcap` (needs Java for the PTB tokenizer), `pytest`. Generated code is executed locally; use a sandbox.
