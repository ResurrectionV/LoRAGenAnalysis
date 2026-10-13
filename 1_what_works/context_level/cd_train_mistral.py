"""Context Distillation for Mistral-7B-Instruct-v0.2. Same procedure as cd_train_qwen.py.

Usage: cd_train_mistral.py --split test --cids FILE --out DIR --lr LR [--D 8 --m 8 --save 10,30,40,50]
"""

import argparse, math, pickle, time
from qa_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--cids", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--teacher", default=None)
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--D", type=int, default=8)
ap.add_argument("--m", type=int, default=8)
ap.add_argument("--save", default="10,30,40,50")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--rank", type=int, default=128)
a = ap.parse_args()
import torch, torch.nn as nn
from safetensors.torch import save_file
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.manual_seed(a.seed)
EVAL_T = EVAL_USER_TEMPLATE
tok = AutoTokenizer.from_pretrained(MISTRAL, use_fast=True)
EOS = tok.eos_token_id
PAD = EOS
model = (
    AutoModelForCausalLM.from_pretrained(MISTRAL, dtype=torch.bfloat16, attn_implementation="sdpa")
    .cuda()
    .eval()
    .requires_grad_(False)
)


class BLoRA(nn.Module):
    """Linear + one LoRA per document: the batch is [D*m, S, in], document-major; A [D, in, r], B [D, r, out]."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = self.B = None

    def forward(self, x):
        y = self.base(x)
        if self.A is None:
            return y
        D = self.A.shape[0]
        h = x.reshape(D, -1, x.shape[-1])
        return y + (torch.bmm(torch.bmm(h, self.A.to(h.dtype)), self.B.to(h.dtype))).reshape(
            *x.shape[:-1], -1
        )


mods = []
for i, layer in enumerate(model.model.layers):
    layer.self_attn.o_proj = BLoRA(layer.self_attn.o_proj)
    mods.append((i, layer.self_attn.o_proj))
T = pickle.load(open(a.teacher or DATA / f"cd_mistral_{a.split}_teacher.pkl", "rb"))
cids = [c for c in json.load(open(a.cids)) if len(T.get(c, [])) > 0]
saves = sorted(int(s) for s in a.save.split(","))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def encode(c):
    ex = []
    for t in T[c]:
        p = tok(
            tok.apply_chat_template(
                [{"role": "user", "content": EVAL_T.format(question=t["question"])}],
                tokenize=False,
                add_generation_prompt=True,
            ),
            add_special_tokens=False,
        )["input_ids"]
        ans = list(t["ans_ids"]) + [EOS]
        n = len(ans)
        ti = torch.zeros(n, 64, dtype=torch.long)
        tp = torch.zeros(n, 64)
        if n > 1:
            ti[: n - 1] = torch.from_numpy(t["top_ids"].astype("int64"))
            tp[: n - 1] = torch.softmax(torch.from_numpy(t["top_lp"].astype("float32")), -1)
        ti[n - 1, 0] = EOS
        tp[n - 1, 0] = 1.0
        ex.append((p, ans, ti, tp))
    return ex


def seq_losses(batch, D, m):
    Lmax = max(len(p) + len(ans) for p, ans, _, _ in batch)
    ids = torch.full((D * m, Lmax), PAD)
    att = torch.zeros(D * m, Lmax, dtype=torch.long)
    rows, cols, TI, TP = [], [], [], []
    for b, (p, ans, ti, tp) in enumerate(batch):
        s = p + ans
        ids[b, : len(s)] = torch.tensor(s)
        att[b, : len(s)] = 1
        rows += [b] * len(ans)
        cols += list(range(len(p) - 1, len(p) - 1 + len(ans)))
        TI.append(ti)
        TP.append(tp)
    TI = torch.cat(TI).cuda()
    TP = torch.cat(TP).cuda()
    rows_t = torch.tensor(rows).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False).logits
    lsm = torch.log_softmax(logits[rows_t, torch.tensor(cols).cuda()].float(), -1)
    tok_loss = -(TP * lsm.gather(1, TI)).sum(-1)
    return torch.zeros(D * m, device="cuda").index_add_(0, rows_t, tok_loss) / torch.bincount(
        rows_t, minlength=D * m
    ).clamp(min=1)


CFG = {
    "base_model_name_or_path": MISTRAL,
    "peft_type": "LORA",
    "task_type": "CAUSAL_LM",
    "r": a.rank,
    "lora_alpha": a.rank,
    "lora_dropout": 0.0,
    "bias": "none",
    "target_modules": ["o_proj"],
    "inference_mode": True,
    "fan_in_fan_out": False,
    "use_rslora": False,
}


def export(i, path, cid):
    if (path / "ready.json").exists():
        return
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=True)
    ten = {}
    for (
        li,
        mod,
    ) in mods:  # dW = A @ B in our orientation (x@A@B) -> PEFT lora_A [r, in], lora_B [out, r]
        ten[f"base_model.model.model.layers.{li}.self_attn.o_proj.lora_A.weight"] = (
            mod.A[i].detach().T.contiguous().to(torch.bfloat16).cpu()
        )
        ten[f"base_model.model.model.layers.{li}.self_attn.o_proj.lora_B.weight"] = (
            mod.B[i].detach().T.contiguous().to(torch.bfloat16).cpu()
        )
    save_file(ten, str(tmp / "adapter_model.safetensors"))
    json.dump(CFG, open(tmp / "adapter_config.json", "w"))
    json.dump({"cid": cid}, open(tmp / "ready.json", "w"))
    if path.exists():
        import shutil

        shutil.rmtree(path)
    tmp.rename(path)


timing = {}
g = torch.Generator().manual_seed(a.seed)
t_all = time.time()
dim = model.config.hidden_size
for gi in range(0, len(cids), a.D):
    grp = cids[gi : gi + a.D]
    if all((out / f"s{s}" / c / "ready.json").exists() for c in grp for s in saves):
        continue
    D = len(grp)
    EX = [encode(c) for c in grp]
    leaves = []
    for _, mod in mods:
        bound = 1 / math.sqrt(dim)  # = kaiming_uniform_(a=sqrt(5)) for fan_in = hidden size
        mod.A = ((torch.rand(D, dim, a.rank, device="cuda") * 2 - 1) * bound).requires_grad_(True)
        mod.B = torch.zeros(D, a.rank, dim, device="cuda", requires_grad=True)
        leaves += [mod.A, mod.B]
    opt = torch.optim.Adam(leaves, lr=a.lr)
    train_s = 0.0
    last = None
    for step in range(1, saves[-1] + 1):
        t0 = time.time()
        batch = [
            EX[d][int(torch.randint(len(EX[d]), (1,), generator=g))]
            for d in range(D)
            for _ in range(a.m)
        ]
        loss = seq_losses(batch, D, a.m).view(D, a.m).mean(1).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        train_s += time.time() - t0
        last = loss.item() / D
        if step in saves:
            for i, c in enumerate(grp):
                export(i, out / f"s{step}" / c, c)
                timing.setdefault(c, {})[step] = train_s / D
    for _, mod in mods:
        mod.A = mod.B = None
    del opt, leaves
    torch.cuda.empty_cache()
    json.dump(timing, open(out / f"timing.{Path(a.cids).stem}.json", "w"))
    group = gi // a.D + 1
    n_groups = math.ceil(len(cids) / a.D)
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    elapsed = time.time() - t_all
    print(
        f"group {group}/{n_groups} docs {D} loss/doc {last:.4f} "
        f"train {train_s:.0f}s ({train_s / D:.1f} s/doc) "
        f"peak {peak_gib:.0f} GiB total {elapsed:.0f}s",
        flush=True,
    )
