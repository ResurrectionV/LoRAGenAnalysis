"""Frozen sentence encoder used to embed task descriptions.

Default = `Alibaba-NLP/gte-large-en-v1.5` (1024-d), matching Sakana T2L.
Any sentence-transformers / HF encoder model that produces a pooled vector works.
"""
from __future__ import annotations
from typing import List, Sequence

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class TextEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "Alibaba-NLP/gte-large-en-v1.5",
        max_length: int = 512,
        pooling: str = "mean",                # mean | cls
        trust_remote_code: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.max_length = max_length
        self.pooling = pooling

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

    @property
    def d_text(self) -> int:
        return self.encoder.config.hidden_size

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        """Tokenize + forward + pool. Returns [B, d_text] on the encoder's device."""
        device = next(self.encoder.parameters()).device
        toks = self.tokenizer(
            list(texts), padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        ).to(device)
        # GTE-v1.5 (NewModel via trust_remote_code) ships token_type_embeddings
        # of size 1; some tokenizer / transformers combos emit token_type_ids
        # with values >= 1 -> index OOB. Drop the field; mean-pooling doesn't
        # need it and the model defaults to all-zero type ids when missing.
        toks.pop("token_type_ids", None)
        out = self.encoder(**toks)
        h = out.last_hidden_state                          # [B, T, D]
        mask = toks["attention_mask"].unsqueeze(-1).float()
        if self.pooling == "mean":
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        elif self.pooling == "cls":
            emb = h[:, 0, :]
        else:
            raise ValueError(self.pooling)
        return emb

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        return self.encode(texts)
