"""5-shot in-context learning with the base model (ICL row), plain-text format without chat template:

    <system instruction>\n\n
    Question: <demo prompt>\nAnswer: <demo response>\n\n     (x k)
    Question: <test prompt>\nAnswer:

Generation stops when the model starts the next "Question:". The k demonstrations are drawn from the task's SFT training
rows, one draw per seed; the table reports mean and std over the seeds. Test items, decoding budget and scoring are those
of every other row (tasks.py); KodCode uses the whole test split here.
usage: eval_icl.py TASK OUT.json [--shots 5] [--demo-seeds 0,1,...,9] [--textdir DIR]"""
import argparse, json, os
import numpy as np, pandas as pd
from transformers import AutoTokenizer
from tasks import load_task, BASE_MODEL
ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("out")
ap.add_argument("--shots", type=int, default=5); ap.add_argument("--demo-seeds", default="0,1,2,3,4,5,6,7,8,9")
ap.add_argument("--textdir", default=""); ap.add_argument("--gpu-frac", type=float, default=0.85); a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(BASE_MODEL); T = load_task(a.task, tok, n_code=None)
from vllm import LLM, SamplingParams
llm = LLM(model=BASE_MODEL, max_model_len=16384, gpu_memory_utilization=a.gpu_frac, dtype="bfloat16")
pool = pd.read_parquet(T.train_file); pool = pool[(pool.response.str.len() < 1500) & (pool.prompt.str.len() < 2500)]
per_seed = {}
for seed in [int(x) for x in a.demo_seeds.split(",")]:
    tr = pool.sample(a.shots, random_state=seed)
    demos = "".join(f"Question: {r.prompt}\nAnswer: {r.response}\n\n" for r in tr.itertuples())
    prompts = [f"{s}\n\n{demos}Question: {p}\nAnswer:" for s, p, _, _ in T.items]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=T.max_tokens, stop=["\nQuestion:"]), use_tqdm=False)
    texts = [o.outputs[0].text.strip() for o in outs]
    if a.textdir:
        os.makedirs(a.textdir, exist_ok=True)
        with open(os.path.join(a.textdir, f"{a.task}_seed{seed}.jsonl"), "w") as f:
            for it, x in zip(T.items, texts): f.write(json.dumps({"gold": it[2], "out": x}, ensure_ascii=False) + "\n")
    r = T.score(texts); r.pop("per_item"); per_seed[seed] = r; print(a.task, "seed", seed, r, flush=True)
v = [r["main"] for r in per_seed.values()]
json.dump({"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "per_seed": per_seed, "n": len(T.items), "shots": a.shots},
          open(a.out, "w"), indent=1)
print(a.task, f"{np.mean(v):.2f}")
