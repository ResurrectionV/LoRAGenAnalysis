"""Generative Adapter (FastLoRA) training on Qwen3-8B: the release's training entry point (scripts/train/train.py of
https://github.com/chentong0/generative-adapter) is run unchanged; this file only applies compatibility patches before the
model is built. PORT ONLY: the Generative Adapter row of the context-level table uses the released Mistral-7B checkpoint
(../ga_eval.py), not a model trained with this script.
usage: see pretrain_qwen8b.sh     env: GA_REPO, GA_EVAL_DIR"""
import math
import sys
from pathlib import Path

import torch as _torch

import os
GA_ROOT = Path(os.environ.get("GA_REPO", "generative-adapter"))
sys.path.insert(0, str(GA_ROOT))
sys.path.insert(0, str(GA_ROOT / "scripts" / "train"))

from fastlora.config import FastLoraConfig
from fastlora.model import FastLoraModel, FastLoraLinear, FastLoraDecoderLayer
import peft.peft_model as peft_model
import peft.mapping as peft_mapping

# 1) newer peft passes inference_mode to set_adapter
_orig_set_adapter = FastLoraLinear.set_adapter
def _patched_set_adapter(self, adapter_names, inference_mode=False, **kw):
    return _orig_set_adapter(self, adapter_names, **kw)
FastLoraLinear.set_adapter = _patched_set_adapter

# 2) newer peft renamed PEFT_TYPE_TO_MODEL_MAPPING; fastlora still uses the former name
if not hasattr(peft_model, "PEFT_TYPE_TO_MODEL_MAPPING"):
    peft_model.PEFT_TYPE_TO_MODEL_MAPPING = peft_model.PEFT_TYPE_TO_TUNER_MAPPING
peft_model.PEFT_TYPE_TO_MODEL_MAPPING.update({"FASTLORA": FastLoraModel})
peft_mapping.PEFT_TYPE_TO_CONFIG_MAPPING.update({"FASTLORA": FastLoraConfig})

# 3) SVD normalisation in fp32 (svd_lowrank fails in bf16); exact SVD as fallback when svd_lowrank does not converge,
#    zero adapter for that step if both fail. The degenerate-singular-value reset is dropped: with B = 0 at init it masks all gradients.
def _patched_svd_norm(self, M, reset_threshold=1e-7, reset=True):
    input_dtype = M.dtype
    Mf = M.to(_torch.float32)
    k = self.fastlora_max_rank
    try:
        U, S, V = _torch.svd_lowrank(Mf, q=k, niter=1)
        M_norm = U @ V.transpose(-2, -1)
    except Exception as e:
        try:
            driver = "gesvd" if Mf.is_cuda else None      # gesvd: robust to repeated SVs
            U, S, Vh = _torch.linalg.svd(Mf, full_matrices=False, driver=driver)
            M_norm = U[..., :k] @ Vh[..., :k, :]
            print(f"[svd_norm] svd_lowrank failed ({e}); used exact gesvd fallback", flush=True)
        except Exception as e2:
            print(f"[svd_norm] both SVDs failed ({e2}); zero adapter this step", flush=True)
            return _torch.zeros_like(M)
    return M_norm.to(input_dtype)
FastLoraLinear._svd_norm = _patched_svd_norm

# 4) Qwen3 reads attention_type / layer_idx from the decoder layer
_orig_decoder_init = FastLoraDecoderLayer.__init__
def _patched_decoder_init(self, layer, target_modules=None):
    _orig_decoder_init(self, layer, target_modules)
    if hasattr(layer, "attention_type"):
        object.__setattr__(self, "attention_type", layer.attention_type)
    if hasattr(layer, "layer_idx"):
        object.__setattr__(self, "layer_idx", layer.layer_idx)
FastLoraDecoderLayer.__init__ = _patched_decoder_init

# 5) newer transformers call _get_train_sampler(dataset) and compute_loss(..., num_items_in_batch=...)
from fastlora.trainer import FastLoraTrainer
_orig_gts = FastLoraTrainer._get_train_sampler
FastLoraTrainer._get_train_sampler = lambda self, *a, **k: _orig_gts(self)
_orig_cl = FastLoraTrainer.compute_loss
def _patched_compute_loss(self, model, inputs, return_outputs=False, **kw):
    return _orig_cl(self, model, inputs, return_outputs=return_outputs)
FastLoraTrainer.compute_loss = _patched_compute_loss

# 6) evaluation during training: the release reads fixed relative paths; here the two files are given by GA_EVAL_DIR
#    (ga_val_ppl.jsonl: long held-out documents; ga_val_squad.jsonl: SQuAD validation items). Loss computation as in the release.
import math as _math
import fastlora.trainer as _tr
from fastlora.modeling_utils import compute_loss_context_input as _clci
from datasets import load_dataset as _load_dataset
from tqdm import tqdm as _tqdm

_EVAL_DIR = Path(os.environ.get("GA_EVAL_DIR", "data"))
_PPL_FILE = str(_EVAL_DIR / "ga_val_ppl.jsonl")
_SQUAD_FILE = str(_EVAL_DIR / "ga_val_squad.jsonl")
_EVAL_MAX_DOCS = 100

@_torch.no_grad()
def _eval_perplexity(model, tokenizer, reconstruct_tokens=None, context_len=1024, input_len=1024):
    data = _load_dataset("json", data_files=_PPL_FILE)["train"]
    losses = []
    for i, x in enumerate(_tqdm(data, desc="ppl" if reconstruct_tokens is None else "ppl-recon")):
        if i >= _EVAL_MAX_DOCS:
            break
        try:
            enc = tokenizer(x["text"], return_tensors="pt")
            ids, am = enc["input_ids"], enc["attention_mask"]
            id1, id2 = ids[:, :context_len], ids[:, context_len:][:, :input_len]
            am1, am2 = am[:, :context_len], am[:, context_len:][:, :input_len]
            lab2 = id2.clone()
            if reconstruct_tokens is not None:            # reconstruction: predict the context itself
                id2, am2, lab2 = (id1[:, :reconstruct_tokens], am1[:, :reconstruct_tokens],
                                  id1[:, :reconstruct_tokens].clone())
            if id1.shape[1] == 0 or id2.shape[1] == 0:    # too-short doc -> no context or no target
                continue
            lab1 = _torch.full_like(id1, -100)
            dev = model.device
            loss, _, _ = _clci(model, id1.to(dev), id2.to(dev), am1.to(dev), am2.to(dev),
                               lab1.to(dev), lab2.to(dev))
            if _torch.isfinite(loss):
                losses.append(loss.item())
        except Exception as e:
            print(f"[eval-ppl] skip doc {i}: {e}", flush=True)
    if not losses:
        return float("nan")
    return _math.exp(sum(losses) / len(losses))

@_torch.no_grad()
def _eval_squad(model, tokenizer):
    data = _load_dataset("json", data_files=_SQUAD_FILE)["train"]
    losses = []
    for i, item in enumerate(_tqdm(data, desc="squad")):
        try:
            ctx = f"Title: {item['title']}\nPassage: {item['context']}"
            q, ans = item["question"], item["answers"]["text"][0]
            ctx_ids = tokenizer(ctx, return_tensors="pt").input_ids
            q_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=True, add_generation_prompt=True, return_tensors="pt")
            qa_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": q}, {"role": "assistant", "content": ans}],
                tokenize=True, return_tensors="pt")
            n_lab = qa_ids.shape[1] - q_ids.shape[1]
            if n_lab <= 0:
                continue
            lab1 = _torch.full_like(ctx_ids, -100)
            lab2 = qa_ids.clone(); lab2[:, :-n_lab] = -100
            dev = model.device
            loss, _, _ = _clci(model, ctx_ids.to(dev), qa_ids.to(dev),
                               _torch.ones_like(ctx_ids).to(dev), _torch.ones_like(qa_ids).to(dev),
                               lab1.to(dev), lab2.to(dev))
            if _torch.isfinite(loss):
                losses.append(loss.item())
        except Exception as e:
            print(f"[eval-squad] skip item {i}: {e}", flush=True)
    if not losses:
        return float("nan")
    return sum(losses) / len(losses)

_tr.evaluate_perplexity = _eval_perplexity
_tr.evaluate_squad = _eval_squad

# 7) resume: fastlora's set_peft_model_state_dict does not accept the extra keyword arguments of newer transformers
import fastlora.model as _flm
_orig_spsd = _flm.set_peft_model_state_dict
def _spsd_compat(model, peft_model_state_dict, adapter_name="default",
                 ignore_mismatched_sizes=False, **kw):   # drop low_cpu_mem_usage etc.
    return _orig_spsd(model, peft_model_state_dict, adapter_name=adapter_name,
                      ignore_mismatched_sizes=ignore_mismatched_sizes)
_flm.set_peft_model_state_dict = _spsd_compat
peft_model.set_peft_model_state_dict = _spsd_compat

# 8) resume with torch < 2.6: skip the torch.load version guard (only our own checkpoints are loaded)
import transformers.trainer as _hf_trainer
import transformers.utils.import_utils as _hf_iu
_noop_guard = lambda *a, **k: None
_hf_trainer.check_torch_load_is_safe = _noop_guard
_hf_iu.check_torch_load_is_safe = _noop_guard

from train import main      # the release's scripts/train/train.py, unchanged

if __name__ == "__main__":
    main()
