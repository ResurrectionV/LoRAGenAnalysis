# LoRAGen

Port of LoRAGen (https://github.com/tsinghua-fib-lab/LoRAGen, commit `911a738`) to rank-16 LoRA on seven modules.
The upstream repo is needed only for `stage1/modules/lora_modules.py::MoEHead`; set `LORAGEN_REPO` to its path.
The upstream stage-1 code is written for rank-8 LoRA on q/v with one LoRA per task, so stage 1 and 2 are re-written here with the release hyper-parameters.

| file | purpose |
|---|---|
| `prep_data.py` | pool adapters -> one tensor file per task |
| `model.py` | LoRA VAE (per-matrix encoders, MoE decoder heads) and the weight-space losses on dW = BA |
| `train_vae.py` | stage 1 |
| `embed_text.py` | FLAN-T5-large mean-pooled description embeddings |
| `denoiser.py`, `train_diff.py` | stage 2: conditional latent diffusion |
| `sample.py` | DDPM sampling -> VAE decoder -> PEFT adapters; also VAE reconstructions of held-out pool members |
| `run.sh` | all steps in order |

Settings
- VAE (release values): latent 64, encoder hidden 128, MoE decoder with 4 experts, top-1, hidden 256, router temperature 1.5 -> 1.2; Adam lr 1.115e-3, betas (0.5, 0.9); loss = direction + 2 x spectral + 1e-6 KL + 1e-5 MoE balance; 30 epochs; 10% of each pool held out for validation; seeds 0 / 1 / 2.
- Diffusion: v-prediction, T = 500, linear betas, EMA 0.995, batch 64, x0 clamped to +-4 when sampling. Denoiser d_model 256, 6 layers, lr 3e-4, 40,000 steps (the release values d_model 64, 4 layers, lr 8e-5, 10,010 steps did not fit the 20-pool latents).
- Conditioning as in the release: mean embedding of the task's descriptions (training: the 20 training descriptions; generation: the 10 held-out ones). The 10 adapters per task and training seed differ by the sampling noise.
