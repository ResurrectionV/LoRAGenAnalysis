"""Batched evaluation of many adapters with one vLLM engine.

Usage: eval_engine.py JOBS.json OUT [--k 16] [--model M] [--dtype bfloat16]
"""

import argparse, json, os, sys, time
import numpy as np
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from sni_common import test_items, pick_metric, score as sni_score, MODEL
from tasks import load_task

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("out")
ap.add_argument("--k", type=int, default=16)
ap.add_argument("--model", default=MODEL)
ap.add_argument("--gpu-frac", type=float, default=0.95)
ap.add_argument("--dtype", default="bfloat16")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(MODEL)


class Suite:
    pass


SU = {}


def suite(name):
    if name not in SU:
        s = Suite()
        if name.startswith("sni"):
            P, F, R = test_items(tok, name.split(":", 1)[1])
            kind = pick_metric(R)
            s.prompts = F if name.startswith("sni2:") else P
            s.max_tokens, s.limit, s.stop = 512, 1544, ["<|im_end|>", "<|endoftext|>"]
            s.score = lambda texts: sni_score(kind, texts, R)
        else:
            T = load_task(name, tok)
            s.prompts, s.max_tokens, s.limit, s.stop, s.score = (
                T.prompts,
                T.max_tokens,
                T.ctx,
                None,
                T.score,
            )
        s.ptok = [len(tok(p)["input_ids"]) for p in s.prompts]
        SU[name] = s
    return SU[name]


jobs = json.load(open(a.jobs))
os.makedirs(f"{a.out}/text", exist_ok=True)
jobs = sorted(
    jobs, key=lambda j: (j["adapter"] is not None, ",".join(sorted(j["suites"]))[:200], j["name"])
)
base_jobs = [j for j in jobs if j["adapter"] is None]
lj = [j for j in jobs if j["adapter"] is not None]
waves = [[j] for j in base_jobs] + [lj[i : i + a.k] for i in range(0, len(lj), a.k)]

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

kw = (
    dict(enable_lora=True, max_lora_rank=16, max_loras=a.k, max_cpu_loras=max(2 * a.k, 32))
    if lj
    else {}
)
llm = LLM(model=a.model, max_model_len=4096, gpu_memory_utilization=a.gpu_frac, dtype=a.dtype, **kw)
uid = 0
for wi, wave in enumerate(waves):
    wave = [j for j in wave if not os.path.isfile(f"{a.out}/{j['name']}.json")]
    if not wave:
        continue
    t0 = time.time()
    per_job = []
    for j in wave:
        uid += 1
        lr = LoRARequest(f"a{uid}", uid, j["adapter"]) if j["adapter"] else None
        ent = []
        for sn in j["suites"]:
            s = suite(
                sn
            )  # the engine context is 4096; a suite's own context limit is kept by capping max_tokens
            for p, n in zip(s.prompts, s.ptok):
                ent.append(
                    (
                        p,
                        SamplingParams(
                            temperature=0.0,
                            max_tokens=max(1, min(s.max_tokens, s.limit - n)),
                            stop=s.stop,
                        ),
                        lr,
                    )
                )
        per_job.append(ent)
    order = [
        (ji, r)
        for r in range(max(len(e) for e in per_job))
        for ji, e in enumerate(per_job)
        if r < len(e)
    ]  # round-robin over the wave's adapters
    outs = llm.generate(
        [per_job[ji][r][0] for ji, r in order],
        [per_job[ji][r][1] for ji, r in order],
        lora_request=[per_job[ji][r][2] for ji, r in order] if wave[0]["adapter"] else None,
        use_tqdm=False,
    )
    texts = [[None] * len(e) for e in per_job]
    for (ji, r), o in zip(order, outs):
        texts[ji][r] = o.outputs[0].text
    print(
        f"[wave {wi}] {len(wave)} adapters, {len(order)} items, {time.time() - t0:.0f}s", flush=True
    )
    for ji, j in enumerate(wave):
        res = {"adapter": j["adapter"], "model": a.model, "suites": {}}
        k0 = 0
        os.makedirs(f"{a.out}/text/{j['name']}", exist_ok=True)
        for sn in j["suites"]:
            n = len(suite(sn).prompts)
            tx = texts[ji][k0 : k0 + n]
            k0 += n
            r = suite(sn).score(tx)
            r["n"] = n
            res["suites"][sn] = r
            json.dump(
                tx,
                open(f"{a.out}/text/{j['name']}/{sn.replace(':', '__')}.json", "w"),
                ensure_ascii=False,
            )
        os.makedirs(os.path.dirname(f"{a.out}/{j['name']}.json"), exist_ok=True)
        json.dump(res, open(f"{a.out}/{j['name']}.json", "w"))
        print(
            f"   {j['name']:<60} {np.mean([v['main'] for v in res['suites'].values()]):.2f}",
            flush=True,
        )
