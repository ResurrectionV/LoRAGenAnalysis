<h1 align="center">LoRA Parameter Generation: What Works and What Comes Next</h1>

<p align="center">
A systematic analysis of task-level and context-level LoRA generation
</p>

<p align="center">
<a href="#overview">Overview</a> ·
<a href="#analysis-at-a-glance">Analysis at a glance</a> ·
<a href="#repository-structure">Repository structure</a> ·
<a href="#reproducing-the-experiments">Reproducing the experiments</a> ·
<a href="#upstream-repositories">Upstream repositories</a>
</p>

## Overview

LoRA generation has recently emerged as an approach to language model adaptation, producing
LoRA adapters from natural language descriptions in a single forward pass without per-task
training. Despite recent progress, the capabilities and limitations of existing LoRA generation
methods remain insufficiently understood. Therefore, a systematic analysis is timely to clarify
what existing methods can achieve and inform future research. In this work, we systematically
investigate and curate five typical LoRA generation methods across both task-level and
context-level settings, evaluating their performance and efficiency against five created
baselines, showcasing the critical issues with current LoRA generators. Our analysis yields
four findings: (1) task- and context-level LoRA generation achieve performance comparable to
task-specific SFT on seen tasks and to context distillation at substantially lower adaptation
costs. (2) current LoRA generation methods show limited generalization to unseen tasks. (3) we
find that training on more diverse task combinations can improve generalization to unseen
tasks. (4) task-condition following should be taken into consideration when we evaluate LoRA
generation.

## Analysis at a glance

| Setting | Method | Condition | Generator | Supervision | Base model |
|---|---|---|---|---|---|
| Task-level | T2L | task description | hypernetwork | downstream SFT loss | Qwen3-1.7B-Base |
| Task-level | DnD | data samples | hypernetwork | parameter reconstruction | Qwen3-1.7B-Base |
| Task-level | LoRAGen | task description | latent diffusion | weight-space supervision | Qwen3-1.7B-Base |
| Context-level | Generative Adapter | context | fast-weight generator | pretraining + instruction fine-tuning | Mistral-7B-Instruct-v0.2 |
| Context-level | SHINE | context | hypernetwork | pretraining + instruction fine-tuning | Qwen3-8B |

| Setting | Data | Baselines | Metric |
|---|---|---|---|
| Task-level, seen tasks | GSM8K, MATH, MathQA, ART, PIQA, ECQA, e-SNLI, CommonGen, KodCode (12 subsets) | Base, task-specific SFT, 5-shot ICL | Accuracy, ROUGE-L, Pass@1 |
| Task-level, unseen tasks | Super-Natural Instructions (220 training, 24 validation, 36 unseen tasks), ten unseen benchmarks | Base, task-specific SFT, 5-shot ICL | Exact match, Accuracy, Pass@1 |
| Training-task density | tasks built from combinations of eight DBpedia classes, 20 unseen tasks | task-specific SFT, nearest training LoRA, mean of training LoRAs | Balanced accuracy, exact combination success |
| Context-level | SQuAD (single-hop), MuSiQue (multi-hop), SQuAD-N (long-context) | In-Context, RAG, context distillation | Answer F1 |
| Efficiency | SNI (task level), SQuAD contexts (context level) | task-specific SFT, context distillation, In-Context, KV cache | FLOPs, TTFT, storage, peak GPU memory |

## Installation

```bash
conda create -n loragen-analysis python=3.12 -y && conda activate loragen-analysis
pip install torch transformers peft accelerate bitsandbytes vllm
```

Third-party code is not copied into this repository. Clone the
[upstream repositories](#upstream-repositories) at the listed commits and point `T2L_REPO`,
`LORAGEN_REPO`, `DND_REPO`, and `SHINE_REPO` to them. No data, weights, logs, or results are
included.

## Repository structure

```
1_what_works/
  task_level/          LoRA generators on the 20 seen tasks (Qwen3-1.7B-Base, rank-16 LoRA on 7 modules)
    sft_pool/            task data and the task-specific SFT LoRA pools
    t2l/ loragen/ dnd/   training and generation for each generator
    eval/                Base / SFT / ICL / generated adapters, per task family
    sni/                 generators trained on 220 SNI tasks; SNI seen / unseen, ten unseen benchmarks
  context_level/       SHINE, Generative Adapter, RAG, context distillation, In-Context on SQuAD / MuSiQue / SQuAD-N
  efficiency/          training and generation FLOPs (task level); time, storage, memory vs. context length (context level)
2_whats_next/
  dbpedia/             training-task density on DBpedia class combinations (T2L, LoRAGen)
  condition_matching/  matched / mismatched / random conditions and the cross-task matrix on SNI
  flip_iou/            Flip IoU and prediction agreement between adapters
```

Each folder has its own README with the files, settings, and order of the steps. `MANIFEST.txt`
lists every file.

## Reproducing the experiments

| Paper | Folder | Entry point |
|---|---|---|
| Table 1, Table 7: task-level generation on seen tasks | `1_what_works/task_level/{sft_pool,t2l,loragen,dnd,eval}` | `sft_pool/run_pool.sh <task>` → `t2l/run.sh`, `loragen/run.sh`, `dnd/run.sh` → `eval/run_eval.sh <task>` |
| Table 2: generalization to unseen tasks | `1_what_works/task_level/sni` | `run.sh` |
| Figures 1–2: context-level generation | `1_what_works/context_level` | `run.sh` |
| Figure 3: task-level efficiency | `1_what_works/efficiency` | `measure_flops.sh` → `plot_taskscale.py` |
| Figures 4, 10: context-level efficiency | `1_what_works/efficiency` | `eff_len.py` → `plot_context_efficiency.py` |
| Figure 5: training-task density | `2_whats_next/dbpedia` | `run.sh` |
| Figures 6–7: task-condition following | `2_whats_next/condition_matching` | see the folder README |
| Figure 8: Generative Adapter on Qwen3-8B | `1_what_works/context_level/ga_qwen` | `pretrain_qwen8b.sh` |

Paths are command-line arguments or environment variables with relative defaults (`DATA_DIR`,
`POOL_DIR`, `RUN_DIR`, `OUT_DIR`, `BASE_MODEL`, `*_REPO`). Decoding is greedy everywhere.
Evaluation uses vLLM with LoRA adapters in PEFT format. KodCode evaluation executes generated
code with pytest and should be run in a sandbox.

## Upstream repositories

| Method | Repository | Commit | Needed for |
|---|---|---|---|
| T2L | https://github.com/SakanaAI/text-to-lora | `8ba7749` | SNI task descriptions, benchmark harness (the hypernetwork is re-implemented in `task_level/t2l`) |
| LoRAGen | https://github.com/tsinghua-fib-lab/LoRAGen | `911a738` | MoE decoder head |
| DnD | https://github.com/jerryliang24/Drag-and-Drop-LLMs | `0310b89` | model classes |
| SHINE | https://github.com/MuLabPKU/SHINE | `5c3b00b` | model, released checkpoint |
| Generative Adapter | https://github.com/chentong0/generative-adapter | `1fb05e3` | model, released Mistral-7B checkpoint, F1 / EM |
