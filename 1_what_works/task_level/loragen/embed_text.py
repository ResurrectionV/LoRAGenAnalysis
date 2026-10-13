"""Task-description embeddings with the release's text encoder: FLAN-T5-large encoder, mean pooling (1024-d).

Usage: embed_text.py OUT.pt
"""

import json, sys, torch
from transformers import T5Tokenizer, T5EncoderModel
import os

P = json.load(open(os.environ.get("PROMPTS_JSON", "../task_descriptions.json")))
out = sys.argv[1]
tok = T5Tokenizer.from_pretrained("google/flan-t5-large")
enc = T5EncoderModel.from_pretrained("google/flan-t5-large").cuda().eval()


def emb(tx):
    v = []
    for t in tx:
        i = tok(t, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        with torch.no_grad():
            h = enc(**i).last_hidden_state
        v.append(
            ((h * i.attention_mask.unsqueeze(-1)).sum(1) / i.attention_mask.sum(1, keepdim=True))
            .squeeze(0)
            .float()
            .cpu()
        )
    return torch.stack(v)


torch.save({t: {"train": emb(d["train"]), "test": emb(d["test"])} for t, d in P.items()}, out)
print("saved", out)
