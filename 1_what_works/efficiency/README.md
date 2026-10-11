# Efficiency measurements

Task level (generators vs. SFT on SNI; Qwen3-1.7B with the T2L adapter configuration, rank 8 on q/v)

| file | purpose |
|---|---|
| `flopwrap.py` | runs an unmodified script under `torch.utils.flop_counter.FlopCounterMode`; FLOPs per optimiser step or total |
| `sft_flops.py` | per-task SFT FLOPs from measured per-batch FLOPs and the real batch lengths and step counts |
| `measure_flops.sh` | per-step training FLOPs of T2L, LoRAGen (VAE, diffusion), DnD; generation FLOPs |
| `plot_taskscale.py` | figure: training cost relative to SFT vs. number of tasks; cost of one more task |

Context level (Qwen3-8B + SHINE, Mistral-7B + Generative Adapter; batch size 1, bf16, one GPU)

| file | purpose |
|---|---|
| `eff_llm.py` | in-context reading, KV cache (write / read / size), question-only reading: seconds or FLOPs per call on 64 SQuAD test contexts and their questions |
| `eff_gen.py` | adapter generation by SHINE / Generative Adapter: seconds or FLOPs per context, adapter size |
| `eff_len.py` | the same quantities as a function of context length (bins from 100 to 4,000 tokens, up to 12 real test contexts per bin), plus time to first token and peak GPU memory |
| `plot_context_efficiency.py` | figure: preparation time, time to first token, storage, peak memory vs. context length |

Conventions
- FLOPs: forward and backward operations are both counted, 2 FLOPs per multiply-add; attention is run in `eager` mode for counting (the counter does not support grouped-query SDPA).
- Training cost = measured FLOPs per step x number of steps of the run that produced the reported scores (T2L 30,000; LoRAGen VAE 15,660 + diffusion 40,000; DnD 250 on 4 processes). Wall-clock time of training runs is not used (validation passes, multi-process runs).
- Context distillation times in the context figure are the averages recorded by `cd_train_*.py` (`timing.*.json`) and `cd300_prep.py` (`stats_*.json`) over the full runs, 8 contexts trained in parallel.
- Order: `measure_flops.sh` -> `plot_taskscale.py`; `eff_len.py --mode llm [--model mistral]`, `--mode shine`, `--mode ga` -> `plot_context_efficiency.py`. The scripts import `../context_level` and use its frozen test files.
