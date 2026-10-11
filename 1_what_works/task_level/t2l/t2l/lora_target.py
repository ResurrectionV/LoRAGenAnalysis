"""Glue between a HuggingFace causal LM and T2L-generated LoRA matrices.

`lora_target_dims(model, target_modules)` → {module_name: (d_in, d_out)} so the
hypernet can be sized correctly.

`attach_generated_lora(model, generated, scaling)` mutates each target
nn.Linear so that  y = x W^T + b + scaling · x A^T B^T.

`collect_lora_state_dict(adapter_dir)` reads a PEFT-saved adapter into the
{(layer, module): (A, B)} dict T2L expects as the recon target.
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn


def _find_target_linears(model: nn.Module, target_modules: Iterable[str]) -> List[Tuple[int, str, nn.Linear]]:
    """Walk the LM and return [(layer_idx, module_name, linear_module), ...]
    Assumes module path contains 'layers.{N}.' (LLaMA / Mistral / Qwen convention).
    """
    target_modules = set(target_modules)
    rx = re.compile(r"\.layers\.(\d+)\.")
    out: List[Tuple[int, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf not in target_modules:
            continue
        m = rx.search("." + full_name + ".")
        if not m:
            continue
        out.append((int(m.group(1)), leaf, mod))
    return out


def lora_target_dims(model: nn.Module, target_modules: Iterable[str]) -> Dict[str, Tuple[int, int]]:
    """Return {module_name: (d_in, d_out)} by inspecting one example of each."""
    seen: Dict[str, Tuple[int, int]] = {}
    for _, name, lin in _find_target_linears(model, target_modules):
        if name not in seen:
            seen[name] = (lin.in_features, lin.out_features)
    missing = set(target_modules) - set(seen)
    if missing:
        raise ValueError(f"target modules not found in model: {missing}")
    return seen


class _LoRAWrappedLinear(nn.Module):
    """Wraps a frozen nn.Linear with externally-provided A, B; mutating A,B mutates the adapter."""
    def __init__(self, base: nn.Linear, A: torch.Tensor, B: torch.Tensor, scaling: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        # A: [r, d_in], B: [d_out, r]; treat as buffers (or params if SFT-mode requires grads through them)
        self.register_buffer("lora_A", A.detach(), persistent=False)
        self.register_buffer("lora_B", B.detach(), persistent=False)
        self.scaling = scaling

    def set_AB(self, A: torch.Tensor, B: torch.Tensor):
        # Allow grad to flow through A, B for SFT-mode end-to-end training.
        self.lora_A = A
        self.lora_B = B

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # x: [..., d_in]  →  x @ A^T : [..., r]  →  ... @ B^T : [..., d_out]
        delta = torch.matmul(torch.matmul(x, self.lora_A.transpose(-1, -2)), self.lora_B.transpose(-1, -2))
        return out + self.scaling * delta


def attach_generated_lora(
    model: nn.Module,
    generated: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    *,
    target_modules: Iterable[str],
    scaling: float = 1.0,
) -> Dict[Tuple[int, str], _LoRAWrappedLinear]:
    """Replace each target nn.Linear with a _LoRAWrappedLinear in-place.

    Returns the mapping (layer, module) → wrapper, so a caller can later
    update A, B (e.g. when training in SFT mode the hypernet emits new
    A, B every batch and we plug them in via .set_AB).
    """
    wrappers: Dict[Tuple[int, str], _LoRAWrappedLinear] = {}
    found = _find_target_linears(model, target_modules)
    if not found:
        raise ValueError("no target linears found in model")
    # Build (full_name → module) map so we can resolve each leaf's parent in O(1).
    name_to_module: Dict[str, nn.Module] = dict(model.named_modules())
    full_name_of: Dict[int, str] = {id(m): n for n, m in name_to_module.items()}
    for layer_idx, leaf, lin in found:
        full = full_name_of[id(lin)]
        parent_name = full.rsplit(".", 1)[0] if "." in full else ""
        parent = name_to_module[parent_name]
        child_name = full.rsplit(".", 1)[-1]
        key = (layer_idx, leaf)
        if key not in generated:
            raise ValueError(f"missing generated LoRA for slot {key}")
        A, B = generated[key]
        wrap = _LoRAWrappedLinear(lin, A, B, scaling=scaling).to(lin.weight.device)
        setattr(parent, child_name, wrap)
        wrappers[key] = wrap
    return wrappers


# ---------- recon-mode dataset helper ------------------------------------------------

_PEFT_LORA_RX = re.compile(
    # PEFT may or may not include the ".default" adapter name (TRL saves without it).
    r"base_model\.model\..*?\.layers\.(?P<layer>\d+)\..*?\.(?P<module>[a-zA-Z_]+_proj)\.lora_(?P<which>[AB])(?:\.default)?\.weight"
)


def collect_lora_state_dict(adapter_path: str | Path) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Read a PEFT-saved LoRA adapter and return {(layer, module): (A, B)}.

    Accepts either a directory containing `adapter_model.safetensors`/`adapter_model.bin`,
    or a path directly to one of those files.
    """
    p = Path(adapter_path)
    if p.is_dir():
        for cand in ("adapter_model.safetensors", "adapter_model.bin"):
            if (p / cand).is_file():
                p = p / cand
                break
        else:
            raise FileNotFoundError(f"no adapter weights in {p}")
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(p))
    else:
        sd = torch.load(p, map_location="cpu", weights_only=True)

    parsed: Dict[Tuple[int, str, str], torch.Tensor] = {}
    for k, v in sd.items():
        m = _PEFT_LORA_RX.search(k)
        if m is None:
            continue
        parsed[(int(m["layer"]), m["module"], m["which"])] = v

    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    seen_pairs = {(l, m) for (l, m, _) in parsed}
    for (l, m) in seen_pairs:
        A = parsed.get((l, m, "A"))
        B = parsed.get((l, m, "B"))
        if A is None or B is None:
            continue
        out[(l, m)] = (A, B)
    if not out:
        raise ValueError(f"no PEFT-style LoRA tensors found in {p}")
    return out


# ---------- PEFT export helpers ------------------------------------------------------

# all-linear LoRA targets live under two different parents in Llama/Qwen blocks.
# The original export hard-coded `self_attn`, which silently produced unusable
# keys for gate/up/down_proj.
_MODULE_PARENT = {
    "q_proj": "self_attn", "k_proj": "self_attn",
    "v_proj": "self_attn", "o_proj": "self_attn",
    "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp",
}

ALL_LINEAR_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"]


def module_parent(module: str) -> str:
    """'q_proj' -> 'self_attn', 'gate_proj' -> 'mlp'."""
    try:
        return _MODULE_PARENT[module]
    except KeyError:
        raise KeyError(f"unknown LoRA target module {module!r}; "
                       f"extend t2l.lora_target._MODULE_PARENT") from None


def peft_key_prefix(layer: int, module: str) -> str:
    """Exact PEFT state-dict prefix for one (layer, module) slot."""
    return f"base_model.model.model.layers.{layer}.{module_parent(module)}.{module}"


def find_module_parents(model: nn.Module, target_modules: Iterable[str]) -> Dict[str, str]:
    """Read the real parent name for each target module straight off the model.

    Safer than the static table when a new architecture shows up.
    """
    out: Dict[str, str] = {}
    rx = re.compile(r"\.layers\.\d+\.(?P<parent>[^.]+)\.(?P<leaf>[^.]+)$")
    targets = set(target_modules)
    for full_name, mod in model.named_modules():
        m = rx.search("." + full_name)
        if m and m.group("leaf") in targets:
            out.setdefault(m.group("leaf"), m.group("parent"))
    return out
