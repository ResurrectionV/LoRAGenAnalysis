"""DnD-style 2D tokenizer for LoRA adapters.

Each module's lora_A (rank x in_dim) and transposed lora_B (rank x out_dim) are cut along the width into chunks of 256
columns; every chunk is one token of shape (rank, 256). Tokens are ordered by layer, attention modules first, and written
into one (T, H, W) tensor. A and B of every module are z-scored separately, as in the DnD tokenizer; the (mean, std)
pairs are returned so that detokenize() can undo the normalisation.

Qwen3-1.7B-Base, rank 16, seven modules: 28 layers x (56 attention + 96 MLP tokens) = 4,256 tokens."""
from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict

import torch
from torch import Tensor

CHUNK_WIDTH = 256
TOKEN_H = 16               # default LoRA rank
TOKEN_W = CHUNK_WIDTH
_MLP_MODULES = ("gate_proj", "up_proj", "down_proj")


@dataclass
class LoraSpec:
    layer: int
    module: str
    a_shape: tuple     # lora_A: (rank, in_dim)
    b_shape: tuple     # lora_B: (out_dim, rank)
    n_a_chunks: int
    n_b_chunks: int


def _attn_specs(n_layers, hidden, kv, rank, modules=("q_proj", "k_proj", "v_proj", "o_proj")):
    nh, nk = hidden // CHUNK_WIDTH, kv // CHUNK_WIDTH
    out = {"q_proj": (hidden, nh), "k_proj": (kv, nk), "v_proj": (kv, nk), "o_proj": (hidden, nh)}
    return [LoraSpec(L, m, (rank, hidden), (out[m][0], rank), nh, out[m][1]) for L in range(n_layers) for m in modules]


def _mlp_specs(n_layers, hidden, inter, rank):
    nh, ni = hidden // CHUNK_WIDTH, inter // CHUNK_WIDTH
    specs = []
    for L in range(n_layers):
        specs.append(LoraSpec(L, "gate_proj", (rank, hidden), (inter, rank), nh, ni))
        specs.append(LoraSpec(L, "up_proj",   (rank, hidden), (inter, rank), nh, ni))
        specs.append(LoraSpec(L, "down_proj", (rank, inter),  (hidden, rank), ni, nh))
    return specs


class LoraTokenizer2D:
    """state_dict <-> token grid. Padding positions are False in `valid_mask`."""

    def __init__(self, specs, token_h=TOKEN_H):
        self.specs, self.token_h = specs, token_h
        self.offsets, cur = [], 0
        for s in specs:
            self.offsets.append(cur); cur += s.n_a_chunks + s.n_b_chunks
        self.total_tokens = cur
        self.valid_mask = torch.zeros(self.total_tokens, token_h, TOKEN_W, dtype=torch.bool)
        for s, off in zip(specs, self.offsets):
            assert s.a_shape[0] == token_h
            self.valid_mask[off:off + s.n_a_chunks + s.n_b_chunks, :token_h, :CHUNK_WIDTH] = True

    @staticmethod
    def _key(layer, module, ab):
        sub = "mlp" if module in _MLP_MODULES else "self_attn"
        return f"base_model.model.model.layers.{layer}.{sub}.{module}.lora_{ab}.weight"

    def tokenize(self, sd: dict, normalize: bool = True):
        """-> (tokens [T, H, W], scales [n_specs, 4] = A_mean, A_std, B_mean, B_std)"""
        tokens = torch.zeros(self.total_tokens, self.token_h, TOKEN_W, dtype=torch.float32)
        scales = torch.zeros(len(self.specs), 4, dtype=torch.float32)
        for si, (s, off) in enumerate(zip(self.specs, self.offsets)):
            A = sd[self._key(s.layer, s.module, "A")].to(torch.float32)          # (r, in_dim)
            B = sd[self._key(s.layer, s.module, "B")].to(torch.float32).t()      # (r, out_dim)
            am, asd, bm, bsd = A.mean(), A.std(), B.mean(), B.std()
            asd = torch.tensor(1.0) if (torch.isnan(asd) or asd < 1e-12) else asd
            bsd = torch.tensor(1.0) if (torch.isnan(bsd) or bsd < 1e-12) else bsd
            scales[si] = torch.stack([am, asd, bm, bsd])
            if normalize:
                A, B = (A - am) / asd, (B - bm) / bsd
            for i, chunk in enumerate(torch.chunk(A, s.n_a_chunks, dim=1)):
                tokens[off + i, :chunk.size(0), :chunk.size(1)] = chunk
            for i, chunk in enumerate(torch.chunk(B, s.n_b_chunks, dim=1)):
                tokens[off + s.n_a_chunks + i, :chunk.size(0), :chunk.size(1)] = chunk
        return tokens, scales

    def detokenize(self, tokens: Tensor, scales: Tensor | None = None) -> dict:
        sd = OrderedDict()
        for si, (s, off) in enumerate(zip(self.specs, self.offsets)):
            r, in_dim, out_dim = s.a_shape[0], s.a_shape[1], s.b_shape[0]
            A = torch.cat([tokens[off + i, :r, :CHUNK_WIDTH] for i in range(s.n_a_chunks)], dim=1)[:, :in_dim].contiguous()
            B = torch.cat([tokens[off + s.n_a_chunks + i, :r, :CHUNK_WIDTH] for i in range(s.n_b_chunks)], dim=1)[:, :out_dim].t().contiguous()
            if scales is not None:
                am, asd, bm, bsd = scales[si].tolist()
                A, B = A * asd + am, B * bsd + bm
            sd[self._key(s.layer, s.module, "A")] = A
            sd[self._key(s.layer, s.module, "B")] = B
        return sd


def get_tokenizer(base_model: str, variant: str = "") -> LoraTokenizer2D:
    """Qwen3-1.7B: 28 layers, hidden 2048, k/v 1024, MLP 6144.
    variant "" = rank 16 on seven modules; "qwen17b_r<r>" = other ranks; "sni_r8" = rank 8 on q/v (efficiency measurements)."""
    assert "Qwen3-1.7B" in base_model, base_model
    if variant == "sni_r8":
        return LoraTokenizer2D(_attn_specs(28, 2048, 1024, 8, modules=("q_proj", "v_proj")), token_h=8)
    r = int(variant.split("_r")[1]) if variant.startswith("qwen17b_r") else 16
    return LoraTokenizer2D(_attn_specs(28, 2048, 1024, r) + _mlp_specs(28, 2048, 6144, r), token_h=r)
