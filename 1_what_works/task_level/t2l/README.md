# T2L (Text-to-LoRA)

Our implementation of the T2L hypernetwork (Charakorn et al., 2025, https://github.com/SakanaAI/text-to-lora),
extended to rank-16 LoRA on all seven linear modules of Qwen3-1.7B-Base. No upstream code is needed for this folder.

| file | purpose |
|---|---|
| `t2l/` | hypernetwork (sizes S / M / L), frozen text encoder, LoRA attachment to the base LLM, datasets and the task-batch sampler |
| `config_t2l_m.yaml` | T2L-M training configuration |
| `build_jsonl.py` | training rows: up to 20,000 SFT rows per task, each with a random training description |
| `train_sft.py` | SFT-loss training through the frozen base model |
| `sample_adapters.py` | one adapter per held-out description, written as PEFT directories |
| `run.sh` | the three steps in order |

Settings
- T2L-M, text encoder `Alibaba-NLP/gte-large-en-v1.5`, AdamW lr 1e-4, 200 warm-up steps then cosine, batch 8 (one task per batch), square-root task weighting, gradient clipping 1.0, 30,000 steps, seeds 0 / 1 / 2.
- The generated adapter is zero at initialisation (B head zeroed, A head rescaled).
- Descriptions: 50 per task in `PROMPTS_JSON` (default `../task_descriptions.json`, not included); 30 for training, 10 for validation, 10 held out. Generation uses the 10 held-out descriptions per task, one adapter each, for every training seed; results are mean and std over 3 seeds x 10 adapters.
- The SNI-trained variant (`../sni/`) uses the same trainer with lr 3e-5 and max length 1024.
