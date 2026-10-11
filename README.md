# LoRA generation: what works and what's next (code)

Scripts behind the experiments of the paper: our implementations and ports of the methods, the launch settings, the
evaluators and the figure scripts. No data, weights, logs or results are included. Third-party code is not copied; each
folder names the upstream repository (and commit) it needs.

```
1_what_works/
  task_level/        LoRA generators on the seen-task benchmark (20 SFT pools, Qwen3-1.7B-Base, rank-16 LoRA on 7 modules)
    sft_pool/          task data and the SFT LoRA pools (generators' training data, SFT row)
    t2l/ loragen/ dnd/ training and generation for each generator
    eval/              Base / SFT / ICL / generated adapters, per task family
    sni/               T2L setting: generators trained on 220 SNI tasks; SNI seen / unseen, ten T2L benchmarks
  context_level/     SHINE, Generative Adapter, RAG, context distillation, in-context reading on SQuAD / MuSiQue / SQuAD-N
  efficiency/        FLOPs of training and generation (task level); time, memory, storage vs. context length (context level)
2_whats_next/
  dbpedia/           controlled generalisation on a DBpedia yes/no task family; density experiment (T2L, LoRAGen)
  condition_matching/ matched / mismatched / uninformative conditions and the cross-condition matrix on SNI
  flip_iou/          Flip IoU and prediction agreement between adapters
```

Paper section -> folder
- What works, task-level table (nine seen task families) and the KodCode subset table: `1_what_works/task_level/{sft_pool,t2l,loragen,dnd,eval}`.
- What works, T2L-setting table (SNI seen / unseen, T2L benchmarks): `1_what_works/task_level/sni`.
- What works, context-level table: `1_what_works/context_level`.
- Efficiency figures (task scale, context length): `1_what_works/efficiency`.
- What's next, density figure: `2_whats_next/dbpedia`; condition-matching figures: `2_whats_next/condition_matching`; Flip IoU analysis: `2_whats_next/flip_iou`.

Upstream repositories
| method | repository | commit | needed for |
|---|---|---|---|
| T2L | https://github.com/SakanaAI/text-to-lora | `8ba7749` | SNI task descriptions, benchmark harness (the hypernetwork itself is re-implemented in `task_level/t2l`) |
| LoRAGen | https://github.com/tsinghua-fib-lab/LoRAGen | `911a738` | MoE decoder head |
| DnD | https://github.com/jerryliang24/Drag-and-Drop-LLMs | `0310b89` | model classes |
| SHINE | https://github.com/MuLabPKU/SHINE | `5c3b00b` | model, released checkpoint |
| Generative Adapter | https://github.com/chentong0/generative-adapter | `1fb05e3` | model, released Mistral-7B checkpoint, F1 / EM |

Conventions
- Paths are command-line arguments or environment variables with relative defaults (`DATA_DIR`, `POOL_DIR`, `RUN_DIR`, `OUT_DIR`, `BASE_MODEL`, `*_REPO`); each folder's README lists the ones it uses. `run*.sh` files give the order of the steps and the settings; every line is one job.
- Decoding is greedy everywhere. Evaluation uses vLLM with LoRA adapters in PEFT format; generators are trained with PyTorch, `peft`, `accelerate`, `bitsandbytes` (DnD).
- KodCode evaluation executes generated code with pytest; run it in a sandbox.
- `MANIFEST.txt` lists every file.
