"""Datasets for T2L training.

Recon-mode (`TaskLoRADataset`):
    one row per (task, layer, module) → (description, layer_idx, module_name, A, B).
    Trains hypernet to regress to per-task LoRA targets.

SFT-mode (`TaskSFTDataset`):
    one row per (task, example) → (description, input_ids, labels).
    Trains hypernet end-to-end through the frozen base LLM via next-token CE.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset, Sampler


# ---------- recon-mode -------------------------------------------------------------


class TaskLoRADataset(Dataset):
    """Index: list of (task_id, layer, module). __getitem__ returns a dict.

    Construction:
      - `tasks`: list[ {"task_id": str, "description": str, "lora": {(l,m): (A,B)}} ]
        loaded from disk by `extract_loras.py`.
    """
    def __init__(self, tasks: List[dict]):
        self.tasks = tasks
        self.index: List[Tuple[int, int, str]] = []
        for ti, t in enumerate(tasks):
            for (l, m) in t["lora"]:
                self.index.append((ti, l, m))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        ti, l, m = self.index[i]
        t = self.tasks[ti]
        A, B = t["lora"][(l, m)]
        return {
            "task_id": t["task_id"],
            "description": t["description"],
            "layer_idx": l,
            "module": m,
            "A": A.float(),
            "B": B.float(),
        }


def collate_recon(batch: List[dict]) -> dict:
    """Group examples by module before stacking — different modules have
    different (d_in, d_out) so a single torch.stack across the batch fails.

    Returns a dict-of-dicts:
        out["per_module"][m] = {
            "task_id": [...], "description": [...],
            "layer_idx": LongTensor, "A": [B_m, r, d_in], "B": [B_m, d_out, r],
        }
    The train loop iterates per_module and feeds each bucket to T2L.
    """
    per_module: dict[str, dict] = {}
    for b in batch:
        m = b["module"]
        d = per_module.setdefault(m, {"task_id": [], "description": [],
                                       "layer_idx": [], "A": [], "B": []})
        d["task_id"].append(b["task_id"])
        d["description"].append(b["description"])
        d["layer_idx"].append(b["layer_idx"])
        d["A"].append(b["A"])
        d["B"].append(b["B"])
    for m, d in per_module.items():
        d["layer_idx"] = torch.tensor(d["layer_idx"], dtype=torch.long)
        d["A"] = torch.stack(d["A"])
        d["B"] = torch.stack(d["B"])
    return {"per_module": per_module}


def load_task_pack(pack_path: str | Path) -> List[dict]:
    """Load a task pack written by workspace/extract_loras.py.

    File layout on disk:
        pack_path/
          tasks.json            list[{task_id, description, lora_path (relative)}]
          loras/<task_id>.pt    {(layer, module): (A_tensor, B_tensor)} torch.save
    """
    p = Path(pack_path)
    meta = json.loads((p / "tasks.json").read_text())
    out = []
    for t in meta:
        lora_path = p / "loras" / f"{t['task_id']}.pt"
        lora = torch.load(lora_path, map_location="cpu", weights_only=True)
        # back from string keys to tuple keys
        lora = {tuple_from_key(k): v for k, v in lora.items()}
        out.append({
            "task_id": t["task_id"],
            "description": t["description"],
            "lora": lora,
        })
    return out


def tuple_from_key(k: str) -> Tuple[int, str]:
    """Inverse of f"{layer}|{module}"; used to make torch-savable keys."""
    layer, module = k.split("|", 1)
    return (int(layer), module)


def key_from_tuple(t: Tuple[int, str]) -> str:
    return f"{t[0]}|{t[1]}"


# ---------- SFT-mode --------------------------------------------------------------


class TaskSFTDataset(Dataset):
    """One row per (task, example). Loader produces input_ids + labels (label-masked
    on the prompt portion). Used by `workspace/train_sft.py`.

    `examples_jsonl` rows:  {"task_id":..., "description":..., "prompt":..., "completion":...}
    """
    def __init__(self, examples_jsonl: str | Path, tokenizer, max_length: int = 1024):
        self.rows: List[dict] = []
        with open(examples_jsonl) as f:
            for line in f:
                self.rows.append(json.loads(line))
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def task_ids(self) -> List[str]:
        """task_id of every row, in dataset order (used by TaskBatchSampler)."""
        return [r["task_id"] for r in self.rows]

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        # The prompt string is an already rendered chat template.
        prompt_ids = self.tok(r["prompt"], add_special_tokens=True)["input_ids"]
        comp_ids = self.tok(r["completion"], add_special_tokens=False)["input_ids"]
        if self.tok.eos_token_id is not None:
            comp_ids = comp_ids + [self.tok.eos_token_id]
        ids = (prompt_ids + comp_ids)[: self.max_length]
        n_prompt = min(len(prompt_ids), len(ids))
        labels = [-100] * n_prompt + ids[n_prompt:]
        assert len(labels) == len(ids)
        return {
            "task_id": r["task_id"],
            "description": r["description"],
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_sft(batch: List[dict], pad_id: int) -> dict:
    L = max(b["input_ids"].numel() for b in batch)
    ids, labs, attn = [], [], []
    for b in batch:
        n = b["input_ids"].numel()
        pad = L - n
        ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        labs.append(torch.cat([b["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        attn.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
    return {
        "task_id": [b["task_id"] for b in batch],
        "description": [b["description"] for b in batch],
        "input_ids": torch.stack(ids),
        "labels": torch.stack(labs),
        "attention_mask": torch.stack(attn),
    }


class TaskBatchSampler(Sampler):
    """Yield batches whose rows all share one task_id.

    `train_sft.py` needs single-task batches (one LoRA per base-LLM forward).
    Row indices are grouped by task, shuffled inside each task, chopped into
    batches, and the batches are emitted in random order.

    `weighting` controls how many batches each task contributes per epoch:
      "proportional" - every row is used once (batches ∝ dataset size)
      "uniform"      - every task contributes the same number of batches
                       (T2L-native: sample a task, then sample a batch)
      "sqrt"         - batches ∝ sqrt(dataset size); the usual multi-task
                       compromise. Small tasks are up-sampled with replacement
                       across epochs, large tasks are sub-sampled.
    """

    def __init__(self, task_ids: Sequence[str], batch_size: int,
                 weighting: str = "sqrt", seed: int = 0, drop_last: bool = True):
        if weighting not in ("proportional", "uniform", "sqrt"):
            raise ValueError(weighting)
        self.batch_size = int(batch_size)
        self.weighting = weighting
        self.drop_last = drop_last
        self.epoch = 0
        self.seed = seed

        groups: Dict[str, List[int]] = {}
        for i, t in enumerate(task_ids):
            groups.setdefault(t, []).append(i)
        self.task_names = sorted(groups)
        self.groups = [groups[t] for t in self.task_names]

        import math
        n_full = [len(g) // self.batch_size for g in self.groups]
        if weighting == "proportional":
            quota = n_full
        elif weighting == "uniform":
            q = max(n_full)
            quota = [q] * len(self.groups)
        else:  # sqrt
            w = [math.sqrt(len(g)) for g in self.groups]
            scale = max(n_full[i] / w[i] for i in range(len(w)))
            quota = [max(1, int(round(scale * wi))) for wi in w]
        self.quota = quota

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return sum(self.quota)

    def __iter__(self):
        import random
        rng = random.Random(self.seed * 100003 + self.epoch)
        batches: List[List[int]] = []
        for gi, g in enumerate(self.groups):
            need = self.quota[gi] * self.batch_size
            pool: List[int] = []
            while len(pool) < need:
                shuffled = list(g)
                rng.shuffle(shuffled)
                pool.extend(shuffled)
            pool = pool[:need]
            for b in range(self.quota[gi]):
                batches.append(pool[b * self.batch_size:(b + 1) * self.batch_size])
        rng.shuffle(batches)
        return iter(batches)

    def describe(self) -> str:
        return "  ".join(
            f"{n}: rows={len(g)} batches/epoch={q}"
            for n, g, q in zip(self.task_names, self.groups, self.quota)
        )
