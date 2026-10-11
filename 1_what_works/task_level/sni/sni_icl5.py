"""5-shot ICL on SNI with the base model, plain-text format of ../eval/eval_icl.py:

    {task definition}\n\n  Question: {demo input}\nAnswer: {demo output}\n\n (x5)  Question: {test input}\nAnswer:

Same items and scoring as the adapter rows. Demonstrations: the task's train split minus rows whose input also occurs in
the test split, de-duplicated, shuffled once with random.Random(crc32(task)); demonstration set s = rows [5s, 5s + 5),
so the ten sets are disjoint. usage: sni_icl5.py --tasks LIST.txt --out OUT.json [--seeds 0,...,9]"""
import argparse, json, random, zlib
import numpy as np
from transformers import AutoTokenizer
from sni_common import lol_fn, load_split, few_shot, pick_metric, score, MODEL
ap = argparse.ArgumentParser(); ap.add_argument("--tasks", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=100); ap.add_argument("--max-len", type=int, default=1536); ap.add_argument("--max-len-icl", type=int, default=16384)
ap.add_argument("--shots", type=int, default=5); ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9"); ap.add_argument("--gpu-frac", type=float, default=0.95)
a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]
tasks = [l.strip() for l in open(a.tasks) if l.strip()]
tok = AutoTokenizer.from_pretrained(MODEL); ntok = lambda p: len(tok(p, add_special_tokens=False)["input_ids"])
one_msg = lambda m: tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
data = {}
for t in tasks:
    df = load_split(t, "test")
    if df is None or len(df) == 0: continue
    R, PB, TD = [], [], []
    for _, r in df.iloc[:a.n].iterrows():       # item filter of sni_common.test_items
        td, pb, ans = lol_fn(r["input"], list(r["output"]))
        demo = "".join(f"Input: {x}\nOutput: {y}\n\n" for x, y in few_shot(r["input"]))
        if max(ntok(one_msg(f"{td}\n\n{pb}")), ntok(one_msg(f"{td}\n\n{demo}Input: {pb}\nOutput:"))) + 512 > a.max_len: continue
        R.append(ans); PB.append(pb); TD.append(td)
    if len(R) < 20: continue
    test_pb = {lol_fn(x, ["x"])[1] for x in df["input"]}
    pool, seen = [], set()
    for _, r in load_split(t, "train").iterrows():
        _, x, y = lol_fn(r["input"], list(r["output"]))
        if x in test_pb or x in seen: continue
        seen.add(x); pool.append((x, y))
    random.Random(zlib.crc32(t.encode())).shuffle(pool)
    I = {}
    for s in seeds:
        dem = pool[a.shots * s: a.shots * (s + 1)]; ps = []
        for td, pb in zip(TD, PB):
            k = len(dem)
            while True:     # drop trailing demonstrations if the prompt does not fit
                pi = f"{td}\n\n" + "".join(f"Question: {x}\nAnswer: {y}\n\n" for x, y in dem[:k]) + f"Question: {pb}\nAnswer:"
                if k == 0 or ntok(pi) + 512 <= a.max_len_icl: break
                k -= 1
            ps.append(pi)
        I[s] = ps
    data[t] = (R, I)
from vllm import LLM, SamplingParams
llm = LLM(model=MODEL, max_model_len=a.max_len_icl, gpu_memory_utilization=a.gpu_frac, dtype="bfloat16")
sp = SamplingParams(temperature=0, max_tokens=512, stop=["<|im_end|>", "<|endoftext|>", "\nQuestion:", "\n\nQuestion:"])
T = list(data); res = {t: {"n": len(data[t][0])} for t in T}
for s in seeds:
    allp, spans = [], {}
    for t in T: spans[t] = (len(allp), len(allp) + len(data[t][1][s])); allp += data[t][1][s]
    outs = llm.generate(allp, sp, use_tqdm=False)
    for t in T:
        O = [o.outputs[0].text.strip() for o in outs[spans[t][0]:spans[t][1]]]; sc_ = score(pick_metric(data[t][0]), O, data[t][0]); sc_.pop("per_item"); res[t][f"icl{a.shots}_s{s}"] = sc_
    print(f" seed {s}: task average {np.mean([res[t][f'icl{a.shots}_s{s}']['main'] for t in T]):.2f} over {len(T)} tasks", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
