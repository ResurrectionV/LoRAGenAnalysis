"""FLAN-T5-large mean-pooled embeddings of the requirements: lg/text_emb.pt {tXXX: {"train": [20, 1024]}}."""

import json, torch
from transformers import T5Tokenizer, T5EncoderModel
from stack import ROOT as R

P = json.load(open(f"{R}/prompts.json"))
tk = T5Tokenizer.from_pretrained("google/flan-t5-large")
enc = T5EncoderModel.from_pretrained("google/flan-t5-large").cuda().eval()


@torch.no_grad()
def emb(tx):
    e = tk(tx, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
    h = enc(**e).last_hidden_state
    m = e.attention_mask.unsqueeze(-1)
    return ((h * m).sum(1) / m.sum(1)).float().cpu()


torch.save(
    {f"t{int(v):03d}": {"train": emb(t["train"])} for v, t in P["tasks"].items()},
    f"{R}/lg/text_emb.pt",
)
print("saved")
