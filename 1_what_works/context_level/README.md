# Context-level methods on QA

Answer F1 on SQuAD (single-hop), MuSiQue (multi-hop) and SQuAD-N (gold paragraph among distractors, about 2,000 tokens).
Two blocks: Qwen3-8B with SHINE, and Mistral-7B-Instruct-v0.2 with Generative Adapter. All methods of a block see the same
contexts (truncated to 4,096 tokens), decode greedily and produce at most 32 new tokens.

| file | purpose |
|---|---|
| `qa_common.py` | prompts (context-in-prompt and question-only), answer extraction, dataset loaders, F1 / EM |
| `shine/prepare.py` | freezes the test sets (token ids, question prompts) |
| `shine/generate.py`, `shine/answer.py` | SHINE: one adapter per context, then question-only answering with vLLM multi-LoRA |
| `prepare.py`, `prepare_val.py` | the frozen contexts as text; SQuAD-N subset of 2,000 questions; validation sets from the train splits |
| `retrieve.py`, `read.py` | RAG (bge-large-en-v1.5 + bge-reranker-large, within the question's document) and In-Context reading |
| `ga_eval.py` | Generative Adapter with the released Mistral-7B checkpoint |
| `cd_prep.py`, `cd300_prep.py` | context distillation data: self-generated questions (median 28 / up to 300 per context), teacher targets |
| `cd_train_qwen.py`, `cd_train_mistral.py`, `cd_eval.py` | context distillation: one LoRA per context, trained to match the in-context teacher |
| `make_table.py`, `run.sh` | the table; order of the steps |
| `ga_qwen/` | port of Generative Adapter pretraining to Qwen3-8B (compatibility patches + launch settings); not used for a table row |

Upstream code
- SHINE: https://github.com/MuLabPKU/SHINE (commit `5c3b00b`), base model in `models/Qwen3-8B`, released checkpoint `8gpu_8lora_128metalora_lr5e-5_grouppretrain_1150` (rank-8 adapters on seven modules). `SHINE_REPO`.
- Generative Adapter: https://github.com/chentong0/generative-adapter (commit `1fb05e3`) and the released checkpoint `generative-adaptor/Generative-Adapter-Mistral-7B-Instruct-v0.2`; merge strategy `sequential-long`, 1,024-token windows. `GA_REPO`. `ga_qwen/` additionally needs `trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)` in the release's `scripts/train/train.py` to resume.

Settings
- Test sets: SQuAD 10,570 questions / 2,067 contexts; MuSiQue 2,417 / 2,417; SQuAD-N 2,000 / 2,000 (seed 42). RAG: chunks of 150-200 tokens with about 30 tokens overlap, dense top-20, reranked, top-k in document order; k in {1, 2, 3, 5, 10, 20} chosen on 2,000 validation questions per dataset.
- Context distillation: teacher = same base model with the context in the prompt; loss = cross-entropy to the teacher's top-64 distribution on the answer tokens; constant lr (Qwen 1e-3, Mistral 3e-4), Adam, 8 questions per context and step, 8 contexts trained in parallel. Qwen: rank 8 on seven modules (SHINE's adapter shape); Mistral: rank 128 on `o_proj` (Generative Adapter's placement). Two budgets: 28 questions / 50 steps and 300 questions / 150 steps. Generated questions that match a test question of the same context (normalised equality or token F1 >= 0.8) are removed.
