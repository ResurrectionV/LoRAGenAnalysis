"""Evaluate context-distillation adapters like the generated adapters: question-only prompt, vLLM multi-LoRA, greedy, 32 new tokens.

Usage: cd_eval.py --adapters DIR/s50 --split test --tag qwen_cd_s50 [--cids FILE] [--model qwen|mistral]
"""

import argparse, time
from qa_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--adapters", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--tag", required=True)
ap.add_argument("--cids", default=None)
ap.add_argument("--outdir", default=str(RESULTS / "parts"))
ap.add_argument("--gpu-frac", type=float, default=0.95)
ap.add_argument("--model", default="qwen", choices=["qwen", "mistral"])
a = ap.parse_args()
import torch
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer

VBASE = (
    SHINE_RUN / "vllm_base" if a.model == "qwen" else MISTRAL
)  # Mistral: plain base model + PEFT-format LoRA (o_proj, rank 128)
tok = AutoTokenizer.from_pretrained(str(VBASE))
T = EVAL_USER_TEMPLATE
f1f, emf = metrics()
keep = set(json.load(open(a.cids))) if a.cids else None
A = Path(a.adapters)
llm = LLM(
    model=str(VBASE),
    tokenizer=str(VBASE),
    dtype="bfloat16",
    enable_lora=True,
    max_lora_rank=8 if a.model == "qwen" else 128,
    max_loras=8,
    max_cpu_loras=32,
    max_model_len=4128,
    max_num_seqs=128,
    gpu_memory_utilization=a.gpu_frac,
    generation_config="vllm",
    seed=42,
    enforce_eager=True,
)
sp = SamplingParams(temperature=0, max_tokens=32, stop_token_ids=[tok.eos_token_id])
Path(a.outdir).mkdir(parents=True, exist_ok=True)
lid = {}
for ds in DATASETS:
    Q = [
        q
        for q in load_questions(ds, a.split)
        if (keep is None or q["cid"] in keep) and (A / q["cid"] / "ready.json").exists()
    ]
    if not Q:
        continue
    Q.sort(key=lambda q: q["cid"])
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": T.format(question=q["question"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q in Q
    ]
    reqs = [
        LoRARequest(q["cid"][:16], lid.setdefault(q["cid"], len(lid) + 1), str(A / q["cid"]))
        for q in Q
    ]
    t0 = time.time()
    outs = llm.generate(prompts, sp, lora_request=reqs, use_tqdm=False)
    rows = []
    for q, o in zip(Q, outs):
        raw = o.outputs[0].text
        pred = extract_answer(raw)
        rows.append(
            {
                **q,
                "raw": raw,
                "pred": pred,
                "f1": f1f(pred, q["golds"]),
                "em": emf(pred, q["golds"]),
            }
        )
    name = f"{a.tag}_{a.split}_{ds}" + (f".{Path(a.cids).stem}" if a.cids else "")
    json.dump(rows, open(Path(a.outdir) / f"{name}.json", "w"))
    print(name, json.dumps(summarize(rows)), f"{time.time() - t0:.0f}s", flush=True)
