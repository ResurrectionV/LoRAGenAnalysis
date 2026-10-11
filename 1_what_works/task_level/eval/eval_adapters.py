"""Evaluate the base model and any number of LoRA adapters on one task (Base, SFT and generated-adapter rows).
One vLLM engine; adapters are switched with LoRARequest. Greedy decoding. Raw outputs are saved with --textdir.
usage: eval_adapters.py TASK OUT.json [ADAPTER_DIR ...] [--tag NAME] [--textdir DIR] [--no-base]
Result keys and text files are named <tag>/<adapter dir name> (default tag: the parent directory), e.g. member/step00201, dnd/g0."""
import argparse, json, os
from transformers import AutoTokenizer
from tasks import load_task, BASE_MODEL
ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("out"); ap.add_argument("adapters", nargs="*")
ap.add_argument("--model", default=BASE_MODEL); ap.add_argument("--tag", default=""); ap.add_argument("--textdir", default=""); ap.add_argument("--no-base", action="store_true")
ap.add_argument("--gpu-frac", type=float, default=0.85); a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model); T = load_task(a.task, tok)
print(f"[{a.task}] {len(T.items)} items", flush=True)

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
llm = LLM(model=a.model, enable_lora=bool(a.adapters), max_lora_rank=32, max_model_len=T.ctx, gpu_memory_utilization=a.gpu_frac, dtype="bfloat16")
sp = SamplingParams(temperature=0.0, max_tokens=T.max_tokens)

name = lambda d: (a.tag or os.path.basename(os.path.dirname(d.rstrip("/")))) + "/" + os.path.basename(d.rstrip("/"))
runs = ([] if a.no_base else [("base", None)]) + [(name(d), d) for d in a.adapters]
res = {}
for i, (nm, path) in enumerate(runs):
    outs = llm.generate(T.prompts, sp, lora_request=LoRARequest(nm, i + 1, path) if path else None, use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    if a.textdir:
        os.makedirs(a.textdir, exist_ok=True)
        with open(os.path.join(a.textdir, nm.replace("/", "__") + ".jsonl"), "w") as f:
            for it, t in zip(T.items, texts): f.write(json.dumps({"gold": it[2], "out": t}, ensure_ascii=False) + "\n")
    res[nm] = T.score(texts)
    res[nm]["truncated_pct"] = 100 * sum(o.outputs[0].finish_reason == "length" for o in outs) / len(outs)
    print(f"  {nm:<40} {res[nm]['main']:6.2f}", flush=True)
    json.dump({"task": a.task, "n": len(T.items), "results": res}, open(a.out, "w"), indent=1)
