# T2L setting: generators trained on 220 SNI tasks

Same base model and adapter configuration as the 20 task pools (Qwen3-1.7B-Base, rank 16, alpha 32, seven modules).
Tasks: 220 training / 24 validation / 36 unseen tasks of Super-NaturalInstructions, as packaged in `Lots-of-LoRAs/<task>`
(the split of T2L). The generator code is `../t2l`, `../loragen`, `../dnd`.

| file | purpose |
|---|---|
| `sni_common.py` | data access, prompt layout, test-item selection, metric (exact match or ROUGE-L, chosen per task from the references) |
| `train_sft_sni.py` | per-task SFT LoRA + 20 collection snapshots (the SFT row and the pools of LoRAGen / DnD) |
| `prep_text.py`, `prep_loragen.py` | descriptions, T2L rows, DnD condition texts, LoRAGen tensors |
| `eval_engine.py` | one vLLM engine for many adapters; SNI suites and the task families of `../eval/tasks.py` |
| `sni_icl5.py` | 5-shot ICL on SNI, 10 disjoint demonstration sets |
| `build_mean_adapter.py` | mean of the 220 SFT adapters, merged into the base model (reference line) |
| `bench_engine.py`, `bench_icl5.py` | the ten T2L benchmarks through the T2L harness (upstream commit `8ba7749`; needs `evalplus` and a chat template for the base model, `--tokenizer-from`), adapters and 5-shot ICL |
| `config_t2l_m_sni.yaml`, `run.sh` | T2L configuration; order of the stages |

Settings
- SFT: 2 epochs, batch 8 x 2, lr 8e-5, validation-based early stopping (patience 3); 20 snapshots at lr 1e-5.
- Descriptions: the 200 T2L descriptions per task; 1-20 for training, 21-30 held out and used for every generated adapter.
- T2L: as on the 20 pools, lr 3e-5 (1e-4 diverges on this data). LoRAGen: 21 adapters per task, VAE and diffusion as on the 20 pools. DnD: batch 16, 2,000 planned steps, condition text `{definition}\n\n{instance}`.
- Checkpoint selection on the 24 validation tasks, evaluated every 5% of the plan, stop after 3 evaluations without improvement: T2L by the SFT cross-entropy of adapters generated from held-out descriptions (step 3,000 used); DnD by the parameter MSE to the validation tasks' SFT LoRA (step 1,600 used); LoRAGen VAE by its reconstruction loss on the validation tasks' adapters (epoch 12 used; for this, 220 x 21 adapters are read memory-mapped). The LoRAGen diffusion model is trained for the full 40,000 steps.
- Generation: 10 conditions per unseen task and benchmark task, 3 per training task (job lists in `2_whats_next/condition_matching/build_gen_jobs.py`). T2L: one adapter per held-out description; LoRAGen: mean embedding of the ten held-out descriptions, different noise; DnD: 128 unlabeled test prompts per condition.
- Seeds: every generator is trained with three seeds (0 / 1 / 2), each in its own work directory `SNI_DIR/seed<S>`; generation and evaluation are run once per seed with `SNI_DIR` set to that directory.
- SNI evaluation: first 100 test items per task, greedy, <= 512 new tokens; results are mean and std over the 3 training seeds x 10 conditions.
- T2L benchmarks: conditions are the benchmark's descriptions in the T2L repo (T2L: first 3; LoRAGen: mean of all, 3 samples; DnD: 5 batches of 128 benchmark prompts). For multiple-choice benchmarks the answer is the first option label in the output.
