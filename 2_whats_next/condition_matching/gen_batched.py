"""Batched adapter generation for the three SNI-trained generators: the generator is loaded once and many conditions go through one forward pass.

Usage: gen_batched.py METHOD JOBS.json [--bs B] [--sets a,b]
"""

import argparse, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
import torch
from safetensors.torch import save_file

TL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../1_what_works/task_level")
sys.path.insert(0, f"{TL}/sni")
from sni_common import SNI_DIR as W, read_list

ap = argparse.ArgumentParser()
ap.add_argument("method")
ap.add_argument("jobs")
ap.add_argument("--bs", type=int, default=0)
ap.add_argument("--sets", default="")
a = ap.parse_args()
dev = "cuda"
jobs = json.load(open(a.jobs))
DIFF = os.environ.get("LORAGEN_DIFF", f"{W}/loragen/diff/diff.pt")
if a.sets:
    jobs = [j for j in jobs if j["set"] in a.sets.split(",")]
jobs = [j for j in jobs if not os.path.isfile(j["out"] + "/adapter_model.safetensors")]
print(f"{a.method}: {len(jobs)} jobs to do", flush=True)
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def key(l, m, ab):
    block = "self_attn" if m in MODS[:4] else "mlp"
    return f"base_model.model.model.layers.{l}.{block}.{m}.lora_{ab}.weight"


if a.method == "t2l":
    sys.path.insert(0, f"{TL}/t2l")
    from t2l import TextEncoder, build_t2l

    ck = torch.load(
        os.environ.get("T2L_CKPT", f"{W}/t2l/ckpt/t2l_step003000.pt"),
        map_location="cpu",
        weights_only=False,
    )
    md = {m: tuple(d) for m, d in ck["module_dims"].items()}
    L, r = ck["num_layers"], ck["lora_rank"]
    te = TextEncoder(ck.get("text_encoder", "Alibaba-NLP/gte-large-en-v1.5")).to(dev)
    hn = build_t2l(
        ck["cfg"]["variant"], d_text=te.d_text, num_layers=L, module_dims=md, lora_rank=r
    ).to(dev)
    hn.load_state_dict(ck["model"])
    hn.eval()
    BS = a.bs or 16
    li = torch.arange(L, device=dev)

    @torch.no_grad()
    def gen(batch):
        n = len(batch)
        e = torch.stack([te.encode([j["text"]])[0] for j in batch]).to(
            dev
        )  # one text per encode call, as the sampler (no padding effects)
        x = e.repeat_interleave(L, 0)
        lix = li.repeat(n)
        out = [dict() for _ in range(n)]
        for m in md:
            A, B = hn(x, lix, m)
            A = A.reshape(n, L, *A.shape[1:]).float().cpu()
            B = B.reshape(n, L, *B.shape[1:]).float().cpu()
            for i in range(n):
                for l in range(L):
                    out[i][key(l, m, "A")] = A[i, l].contiguous()
                    out[i][key(l, m, "B")] = B[i, l].contiguous()
        return out

elif a.method == "loragen":
    sys.path.insert(0, f"{TL}/loragen")
    from model import LoRAVAE
    from denoiser import Denoiser
    from transformers import T5Tokenizer, T5EncoderModel

    R = os.environ.get("LORAGEN_RUN", f"{W}/loragen")
    VCK = os.environ.get("LORAGEN_VAE", f"{R}/vae/vae_best.pt")
    meta = json.load(open(f"{R}/vae/meta.json"))
    net = LoRAVAE(
        {m: tuple(v) for m, v in meta["shapes"].items()},
        meta["rank"],
        meta["layers"],
        **meta.get("vae_kw", {}),
    ).to(dev)
    net.load_state_dict(torch.load(VCK))
    net.eval()
    ck = torch.load(DIFF)
    den = Denoiser(ck["C"], ck["L"], **{k: v for k, v in ck.items() if k in ("d", "N")}).to(dev)
    den.load_state_dict(ck["ema"])
    den.eval()
    T = ck["T"]
    scale = ck["scale"]
    mean = ck["mean"].to(dev)
    betas = torch.linspace(1e-4 * 1000 / T, 0.02 * 1000 / T, T, dtype=torch.float64)
    al = 1 - betas
    ac = torch.cumprod(al, 0)
    acp = torch.cat([torch.ones(1, dtype=torch.float64), ac[:-1]])
    pv = betas * (1 - acp) / (1 - ac)
    c1 = betas * acp.sqrt() / (1 - ac)
    c2 = (1 - acp) * al.sqrt() / (1 - ac)
    tok = T5Tokenizer.from_pretrained("google/flan-t5-large")
    enc = T5EncoderModel.from_pretrained("google/flan-t5-large").to(dev).eval()
    cache = {}

    def emb1(t):
        if t not in cache:
            i = tok(t, return_tensors="pt", truncation=True, max_length=512).to(dev)
            h = enc(**i).last_hidden_state
            cache[t] = (
                (
                    (h * i.attention_mask.unsqueeze(-1)).sum(1)
                    / i.attention_mask.sum(1, keepdim=True)
                )
                .squeeze(0)
                .float()
            )
        return cache[t]

    BS = a.bs or 16

    @torch.no_grad()
    def gen(batch):
        n = len(batch)
        c = torch.stack([torch.stack([emb1(t) for t in j["texts"]]).mean(0) for j in batch])
        NZ = torch.stack(
            [
                torch.randn(
                    T + 1, ck["C"], ck["L"], generator=torch.Generator().manual_seed(j["seed"])
                )
                for j in batch
            ]
        ).to(
            dev
        )  # [n, T+1, C, L]
        x = NZ[:, T]
        for t in reversed(range(T)):
            tt = torch.full((n,), t, device=dev, dtype=torch.long)
            v = den(x, tt, c)
            a_ = ac[t].sqrt().item()
            b_ = (1 - ac[t]).sqrt().item()
            x0 = (a_ * x - b_ * v).clamp(-4.0, 4.0)
            x = c1[t].item() * x0 + c2[t].item() * x
            if t > 0:
                x = x + pv[t].clamp_min(1e-20).sqrt().item() * NZ[:, t]
        z = (x * scale + mean.permute(0, 2, 1)).permute(0, 2, 1)
        w = net.decode(z)
        out = [dict() for _ in range(n)]
        for m in meta["mods"]:
            A, B = w[m][0].float().cpu(), w[m][1].float().cpu()
            for i in range(n):
                for l in range(meta["layers"]):
                    out[i][key(l, m, "A")] = A[i, l].contiguous()
                    out[i][key(l, m, "B")] = B[i, l].contiguous()
        return out

elif a.method == "dnd":
    sys.path.insert(0, f"{TL}/dnd")
    import safetensors.torch as sft
    from transformers import AutoModel, AutoTokenizer
    from dnd_port.lora_tokenizer import get_tokenizer
    from dnd_port.dnd_full import build_features, EXTRACTOR, NUM_TEXTS, MAX_TEXT_LEN, Model

    tk = get_tokenizer("Qwen/Qwen3-1.7B-Base")
    tt = AutoTokenizer.from_pretrained(EXTRACTOR)
    SCF = f"{W}/dnd/scale_train220_step000.pt"
    if not os.path.exists(
        SCF
    ):  # mean per-module scale over the first collection snapshot of each of the 220 training tasks
        sc = None
        tl = read_list("train220")
        for t in tl:
            s = tk.tokenize(
                {
                    k: v
                    for k, v in sft.load_file(
                        f"{W}/bank/collect/{t}/step000/adapter_model.safetensors"
                    ).items()
                    if ".lora_" in k
                }
            )[1]
            sc = s if sc is None else sc + s
        torch.save(sc / len(tl), SCF)
    sc = torch.load(SCF)
    feats = build_features(tk.total_tokens, tk.token_h, 256, MAX_TEXT_LEN)
    model = (
        Model(
            config={"features": feats, "condition_dim": tuple(feats[0]), "kernel_size": 9},
            criterion_weight=torch.ones(1, tk.total_tokens, 1, 1),
            extractor_type="BERT",
            extra_condition_module=AutoModel.from_pretrained(EXTRACTOR),
            freeze_extra_condition=True,
        )
        .to(dev)
        .eval()
    )
    model.load_state_dict(
        torch.load(
            os.environ.get("DND_CKPT", f"{W}/dnd/ckpt/dndfull_step001600.pt"),
            map_location="cpu",
            weights_only=False,
        )["model"],
        strict=False,
    )
    BS = a.bs or 8

    @torch.no_grad()
    def gen(batch):
        ids, am = [], []
        for j in batch:
            assert len(j["prompts"]) == NUM_TEXTS
            e = tt(
                j["prompts"],
                padding="max_length",
                truncation=True,
                max_length=MAX_TEXT_LEN,
                return_tensors="pt",
            )
            ids.append(e["input_ids"])
            am.append(e["attention_mask"])
        cond = {"input_ids": torch.stack(ids).to(dev), "attention_mask": torch.stack(am).to(dev)}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(source=None, mask=None, condition=cond, target=None, generate=True)
        o = o.float().cpu()
        return [
            {k: v.contiguous() for k, v in tk.detokenize(o[i], sc).items()}
            for i in range(len(batch))
        ]


def write(sd, j):
    os.makedirs(j["out"], exist_ok=True)
    assert len(sd) == 392 and all(torch.isfinite(v).all() for v in sd.values()), j["id"]
    save_file(sd, j["out"] + "/adapter_model.safetensors.tmp")
    os.replace(j["out"] + "/adapter_model.safetensors.tmp", j["out"] + "/adapter_model.safetensors")
    shutil.copy(j["cfg"], j["out"] + "/adapter_config.json")


t0 = time.time()
done = 0
with ThreadPoolExecutor(4) as ex:
    for i in range(0, len(jobs), BS):
        b = jobs[i : i + BS]
        sds = gen(b)
        list(ex.map(write, sds, b))
        done += len(b)
        del sds  # written before the next batch is generated (nothing accumulates in RAM)
        print(
            f"  {done}/{len(jobs)}  {done / (time.time() - t0) * 60:.1f} adapters/min", flush=True
        )
print(f"done: {done} adapters in {time.time()-t0:.0f}s", flush=True)
