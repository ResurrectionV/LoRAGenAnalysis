"""T2L hypernetwork.

Maps  (task_text_emb, layer_idx, module_name)  →  (A, B)
where A ∈ R^{r×d_in}, B ∈ R^{d_out×r}  are the LoRA matrices for one
(layer, module) slot in the frozen base LLM.

Architecture (paper Sec. 3):
    e = concat[ TextEnc(t),  LayerEmb[l],  ModuleEmb[m] ]
    h = MLPTrunk(e)                                  # depth-N residual MLP
    flat = OutputHead_m(h)                           # per-module linear
    A, B = reshape(flat)

`build_t2l(variant, ...)` returns the canonical S / M / L sizes.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class T2LConfig:
    d_text: int                          # text encoder output dim (e.g. 1024 for gte-large)
    num_layers: int                      # base LLM transformer block count
    module_dims: Dict[str, Tuple[int, int]]   # {"q_proj": (d_in, d_out), ...}
    lora_rank: int = 8
    hidden: int = 512
    depth: int = 4
    d_layer_emb: int = 64
    d_module_emb: int = 64
    head_bottleneck: int = 32            # hidden → bottleneck → r·(d_in+d_out)  ⇒ keeps head params small
    dropout: float = 0.0
    init_scale: float = 0.02             # init std of output head; small ⇒ generated LoRA starts near 0


# Tuned to roughly match paper sizes (T2L-S ~5M / T2L-M ~34M / T2L-L ~55M)
# under Mistral-7B q_proj+v_proj rank-8 (target adapter ≈ 3.4M).
_VARIANTS = {
    "S": dict(hidden=256, depth=2, head_bottleneck=32,  d_layer_emb=32, d_module_emb=32),
    "M": dict(hidden=512, depth=4, head_bottleneck=256, d_layer_emb=64, d_module_emb=64),
    "L": dict(hidden=768, depth=6, head_bottleneck=448, d_layer_emb=64, d_module_emb=64),
}


class _ResMLPBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(F.gelu(self.fc1(self.norm(x))))
        return x + self.drop(h)


class T2LHypernet(nn.Module):
    """T2L core hypernetwork.

    .forward(text_emb, layer_idx, module)  → (A, B) for one (layer, module) slot
    .generate_all(text_emb)                → dict[(layer, module)] -> (A, B) for the whole adapter
    """

    def __init__(self, cfg: T2LConfig):
        super().__init__()
        self.cfg = cfg
        self.module_names: List[str] = list(cfg.module_dims.keys())
        self.module_to_idx = {m: i for i, m in enumerate(self.module_names)}

        self.layer_emb = nn.Embedding(cfg.num_layers, cfg.d_layer_emb)
        self.module_emb = nn.Embedding(len(self.module_names), cfg.d_module_emb)

        in_dim = cfg.d_text + cfg.d_layer_emb + cfg.d_module_emb
        self.proj_in = nn.Linear(in_dim, cfg.hidden)
        self.trunk = nn.ModuleList([_ResMLPBlock(cfg.hidden, cfg.dropout) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.hidden)

        # Per-module output head: hidden → bottleneck → r·(d_in + d_out)
        # The bottleneck factorisation keeps head params small even though the
        # per-module output dim r·(d_in+d_out) is huge for d≈4096 LLMs.
        self.heads = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(cfg.hidden, cfg.head_bottleneck),
                nn.GELU(),
                nn.Linear(cfg.head_bottleneck, cfg.lora_rank * (d_in + d_out)),
            )
            for m, (d_in, d_out) in cfg.module_dims.items()
        })
        # Small init on the final layer ⇒ A,B start ≈ 0 ⇒ generated LoRA ≈ no perturbation
        for h in self.heads.values():
            nn.init.normal_(h[-1].weight, std=cfg.init_scale)
            nn.init.zeros_(h[-1].bias)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def num_target_params(self) -> int:
        r = self.cfg.lora_rank
        per_layer = sum(r * (d_in + d_out) for d_in, d_out in self.cfg.module_dims.values())
        return per_layer * self.cfg.num_layers

    def forward(
        self,
        text_emb: torch.Tensor,                # [B, d_text]
        layer_idx: torch.Tensor,               # [B] long
        module: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (A, B) for one (layer, module). Shapes [B, r, d_in], [B, d_out, r]."""
        B = text_emb.shape[0]
        m_idx = torch.full((B,), self.module_to_idx[module], dtype=torch.long, device=text_emb.device)
        e_l = self.layer_emb(layer_idx.to(text_emb.device))
        e_m = self.module_emb(m_idx)
        e = torch.cat([text_emb, e_l, e_m], dim=-1)
        h = self.proj_in(e)
        for blk in self.trunk:
            h = blk(h)
        h = self.norm_out(h)
        flat = self.heads[module](h)
        d_in, d_out = self.cfg.module_dims[module]
        r = self.cfg.lora_rank
        A = flat[:, : r * d_in].reshape(B, r, d_in)
        B_mat = flat[:, r * d_in :].reshape(B, d_out, r)
        return A, B_mat

    @torch.no_grad()
    def lora_init_calibrate(self, probe_emb: torch.Tensor, verbose: bool = True) -> None:
        """Make the *generated* adapter a no-op at init, like real LoRA.

        Without this the untrained hypernet emits a large delta (scaling * B A)
        and training starts from a damaged base model.

        Two changes, both standard PEFT `init_lora_weights=True` behaviour:
          * the B half of every output head is zeroed  -> delta == 0 at init
            (gradients still flow: dL/dB is proportional to A·x, which is non-zero)
          * the A half is rescaled so generated A entries have std 1/sqrt(d_in),
            matching PEFT's Kaiming-uniform init for lora_A.

        `probe_emb` [N, d_text] should be real text-encoder outputs so the
        measured scale reflects the actual conditioning distribution.
        """
        import math
        r = self.cfg.lora_rank
        if probe_emb.dim() == 1:
            probe_emb = probe_emb.unsqueeze(0)
        probe_emb = probe_emb.to(self.device)
        n = probe_emb.shape[0]
        layer_idx = torch.randint(0, self.cfg.num_layers, (n,), device=self.device)
        for m, (d_in, d_out) in self.cfg.module_dims.items():
            head = self.heads[m]
            head[-1].weight[r * d_in:].zero_()
            head[-1].bias[r * d_in:].zero_()
            A, _ = self.forward(probe_emb, layer_idx, m)
            cur = float(A.float().std())
            # PEFT's lora_A init is kaiming_uniform_(a=sqrt(5)) -> std 1/sqrt(3*fan_in)
            tgt = 1.0 / math.sqrt(3.0 * d_in)
            if cur > 0:
                head[-1].weight[: r * d_in].mul_(tgt / cur)
                head[-1].bias[: r * d_in].mul_(tgt / cur)
            if verbose:
                print(f"   [init] {m}: A std {cur:.4g} -> {tgt:.4g}, B zeroed", flush=True)

    @torch.no_grad()
    def generate_all(self, text_emb: torch.Tensor) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
        """Generate all (layer, module) LoRA blocks for one text embedding.

        text_emb: [d_text]  → returns dict {(l, m): (A[r×d_in], B[d_out×r])}.
        """
        assert text_emb.dim() == 1, "use a single task at a time"
        out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        x = text_emb.unsqueeze(0)
        for l in range(self.cfg.num_layers):
            l_idx = torch.tensor([l], device=text_emb.device)
            for m in self.module_names:
                A, Bm = self.forward(x, l_idx, m)
                out[(l, m)] = (A.squeeze(0), Bm.squeeze(0))
        return out


def build_t2l(
    variant: str,
    *,
    d_text: int,
    num_layers: int,
    module_dims: Dict[str, Tuple[int, int]],
    lora_rank: int = 8,
    dropout: float = 0.0,
) -> T2LHypernet:
    """Construct a canonical S / M / L T2L variant."""
    if variant not in _VARIANTS:
        raise ValueError(f"variant must be one of {list(_VARIANTS)}; got {variant!r}")
    base = _VARIANTS[variant]
    cfg = T2LConfig(
        d_text=d_text,
        num_layers=num_layers,
        module_dims=module_dims,
        lora_rank=lora_rank,
        dropout=dropout,
        **base,
    )
    return T2LHypernet(cfg)
