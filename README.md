<h1 align="center">LoRA Parameter Generation: What Works and What Comes Next</h1>

<p align="center">
A systematic analysis of task-level and context-level LoRA generation
</p>

<p align="center">
<a href="#overview">Overview</a> ·
<a href="#analysis-at-a-glance">Analysis at a glance</a> ·
<a href="#repository-structure">Repository structure</a> ·
<a href="#acknowledgements">Acknowledgements</a> ·
<a href="#license">License</a>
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

<p align="center">
<img src="figures/seen_tasks.png" alt="Task-level generation on seen tasks" width="100%">
<br>
<em>Task-level LoRA generation on Qwen3-1.7B-Base across 20 seen tasks.</em>
</p>

<p align="center">
<img src="figures/task_efficiency.png" alt="Task-level efficiency" width="60%">
<br>
<em>Task-level adaptation efficiency.</em>
</p>

<p align="center">
<img src="figures/context_efficiency.png" alt="Context-level efficiency" width="100%">
<br>
<em>Context-level adaptation efficiency with SHINE on Qwen3-8B.</em>
</p>

<p align="center">
<img src="figures/unseen_tasks.png" alt="Generalization to unseen tasks" width="100%">
<br>
<em>Generalization to unseen tasks.</em>
</p>

<p align="center">
<img src="figures/condition_following.png" alt="Task-condition following" width="60%">
<br>
<em>Effect of conditioning inputs on unseen-task performance.</em>
</p>

## Installation

```bash
conda create -n loragen-analysis python=3.12 -y && conda activate loragen-analysis
pip install torch transformers peft accelerate bitsandbytes vllm
```

Third-party code is not copied into this repository. Clone the
[official repositories](#acknowledgements) and point `T2L_REPO`,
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

## Acknowledgements

This repository builds on the official implementations of the methods below. We thank their
authors for releasing the code.

| Method | Repository |
|---|---|
| T2L | https://github.com/SakanaAI/text-to-lora |
| LoRAGen | https://github.com/tsinghua-fib-lab/LoRAGen |
| DnD | https://github.com/jerryliang24/Drag-and-Drop-LLMs |
| SHINE | https://github.com/MuLabPKU/SHINE |
| Generative Adapter | https://github.com/chentong0/generative-adapter |

## License

The code in this repository is released under the [MIT License](LICENSE). The third-party
repositories listed above remain subject to their own licenses.
