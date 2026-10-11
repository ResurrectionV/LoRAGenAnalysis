"""Context-level efficiency, LLM-side costs, measured on real SQuAD test contexts (first N contexts by id, all their questions; in-context prompt, <=32 new tokens, greedy):
  icl     : every question re-reads the context (prefill context + question, then decode)
  kv      : WRITE = one forward over the context prefix, the key/value cache is kept (storage reported); READ = question suffix + decode on top of the cache
  closed  : question only (no context) = the READ cost of every method that stores the context in an adapter (SHINE, GA, Context Distillation)
Reports mean time per call (wall-clock, GPU synchronised, batch size 1) and FLOPs per call (torch FlopCounterMode, 2 FLOPs per MAC, eager attention).
usage: eff_llm.py --model qwen|mistral [--n 64] [--flops]   -> CTX_DIR/efficiency/llm_<model>[_flops].json"""
import argparse, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../context_level')); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../context_level/shine'))
from qa_common import *
OUT = CTX_DIR / 'efficiency'; OUT.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--n', type=int, default=64); ap.add_argument('--flops', action='store_true'); a = ap.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
path = QWEN if a.model == 'qwen' else MISTRAL; tok = AutoTokenizer.from_pretrained(path); dev = 'cuda'
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, **({'attn_implementation': 'eager'} if a.flops else {})).to(dev).eval()
docs = load_docs('test'); Q = {}
for q in load_questions('squad', 'test'): Q.setdefault(q['cid'], []).append(q['question'])
cids = sorted(Q)[:a.n]; enc = lambda s: tok.encode(s, add_special_tokens=False)
def prompt(c, q): return enc(build_prompt({'context_block': context_block('squad', docs[c]['text']), 'question': q}, tok))
def closed(q): return enc(chat(tok, f'Answer the question with a short phrase.\n\nQuestion: {q}'))
gen_kw = dict(max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
def run(fn):
    """-> (seconds, flops) of one call"""
    if a.flops:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, torch.no_grad(): fn()
        return 0.0, float(fc.get_total_flops())
    torch.cuda.synchronize(); t = time.perf_counter()
    with torch.no_grad(): fn()
    torch.cuda.synchronize(); return time.perf_counter() - t, 0.0
R = {k: [] for k in ('icl', 'kv_write', 'kv_read', 'closed')}; ntok = {'context_prefix': [], 'question_suffix': [], 'closed_prompt': []}; kv_bytes = []; T = lambda ids: torch.tensor([ids], device=dev)
with torch.no_grad(): model.generate(T(prompt(cids[0], Q[cids[0]][0])), **gen_kw)   # warm-up
for c in cids:
    p0 = prompt(c, Q[c][0]); p1 = prompt(c, 'zzz placeholder question?'); k = 0
    while k < min(len(p0), len(p1)) and p0[k] == p1[k]: k += 1          # tokens shared by all questions of this context = the cacheable prefix
    box = {}
    def write(): box['pkv'] = model(input_ids=T(p0[:k]), use_cache=True).past_key_values
    R['kv_write'].append(run(write)); pkv = box['pkv']; ntok['context_prefix'].append(k)
    try: kv_bytes.append(sum(t.numel() * t.element_size() for layer in pkv for t in (layer[0], layer[1])))
    except Exception: kv_bytes.append(sum(t.numel() * t.element_size() for t in list(pkv.key_cache) + list(pkv.value_cache)))
    for q in Q[c]:
        p = prompt(c, q); ntok['question_suffix'].append(len(p) - k); cb = closed(q); ntok['closed_prompt'].append(len(cb))
        R['icl'].append(run(lambda: model.generate(T(p), **gen_kw)))
        def read():
            model.generate(T(p), past_key_values=pkv, **gen_kw); pkv.crop(k)   # reuse the stored cache, then drop the question part again
        R['kv_read'].append(run(read)); R['closed'].append(run(lambda: model.generate(T(cb), **gen_kw)))
i = 1 if a.flops else 0; out = {'model': a.model, 'contexts': len(cids), 'questions': len(R['icl']), 'unit': 'flops' if a.flops else 'seconds',
                                'tokens': {k: float(np.mean(v)) for k, v in ntok.items()}, 'kv_cache_MB_per_context': float(np.mean(kv_bytes)) / 2**20, **{k: float(np.mean([x[i] for x in v])) for k, v in R.items()}}
json.dump(out, open(OUT / f"llm_{a.model}{'_flops' if a.flops else ''}.json", 'w'), indent=1); print(json.dumps(out), flush=True)
