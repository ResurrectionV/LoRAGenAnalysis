# DnD (Drag-and-Drop LLMs)

Port of DnD (https://github.com/jerryliang24/Drag-and-Drop-LLMs, commit `0310b89`) to our LoRA pools.
The upstream repo is required (`DND_REPO`): the model classes in `workspace/dnd/model/decoderonly.py` are used unchanged.

| file | purpose |
|---|---|
| `dnd_port/lora_tokenizer.py` | adapters <-> (T, rank, 256) token grid with per-module z-scoring (4,256 tokens for rank 16 on seven modules) |
| `dnd_port/dnd_full.py` | training on several pools; each adapter is conditioned on 128 prompts of its own task |
| `dnd_port/sample_dnd.py` | generation -> PEFT adapters |
| `run.sh` | training and generation for the 20 pools |

Settings
- Condition encoder `sentence-transformers/all-MiniLM-L12-v2` (frozen), 128 prompts x 384 tokens per condition; prompts are the unlabeled `prompt` column of the task's SFT training rows.
- AdamW8bit lr 3e-5, weight decay 0.1, 200 warm-up steps, noise augmentation 1e-4, gradient clipping 1.0, bf16, batch 8 per GPU on 2 GPUs (16 in total), 10 epochs over the pool adapters, seeds 0 / 1 / 2.
- Checkpoint selection: every 100 steps the reconstruction loss is computed on 10 held-out condition batches per task (128 prompts each, drawn from the last 10% of the task's prompts, which are not used in training); the checkpoint with the lowest validation loss (`dndfull_best.pt`) is used for generation.
- Loss weight per token = std over the first 60 pool members, as in the upstream `criterion_weight` scripts.
- Generation: 10 adapters per task and training seed, each from a different draw of 128 prompts; outputs are de-normalised with the mean per-module scale of the training pools.
