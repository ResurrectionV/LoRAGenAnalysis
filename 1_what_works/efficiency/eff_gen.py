"""Context-level efficiency, WRITE cost of the generators: one adapter per context, batch size 1, on the same first N SQuAD test contexts as eff_llm.py.
 shine : SHINE (Qwen3-8B; context + memory tokens through the meta-model, then the meta-network)
 ga    : Generative Adapter (Mistral-7B-Instruct-v0.2; sequential-long, 1K windows)
Reports seconds per context and (with --flops, eager attention) FLOPs per context, plus the adapter size.   -> CTX_DIR/efficiency/gen_<method>[_flops].json"""
import argparse, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../context_level')); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../context_level/shine'))
from qa_common import *
OUT = CTX_DIR / 'efficiency'; OUT.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument('--method', required=True); ap.add_argument('--n', type=int, default=64); ap.add_argument('--flops', action='store_true'); a = ap.parse_args()
if a.flops: torch.inference_mode = torch.no_grad   # FlopCounterMode is bypassed under inference_mode; no_grad computes the same thing
docs = load_docs('test'); cids = sorted({q['cid'] for q in load_questions('squad', 'test')})[:a.n]; texts = [context_block('squad', docs[c]['text']) for c in cids]
def run(fn):
    if a.flops:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc: fn()
        return 0.0, float(fc.get_total_flops())
    torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); return time.perf_counter() - t, 0.0
nbytes = lambda o: sum(nbytes(v) for v in (o.values() if isinstance(o, dict) else o)) if isinstance(o, (dict, list, tuple)) else (o.numel() * o.element_size() if torch.is_tensor(o) else 0)
R, size, ntok = [], [], []
if a.method == 'shine':
    import generate as S      # context_level/shine/generate.py
    if a.flops:   # FlopCounterMode cannot trace SDPA with grouped-query attention: load the meta-model with eager attention (same math)
        src = Path(S.__file__).read_text().replace('attn_implementation="sdpa"', 'attn_implementation="eager"'); exec(compile(src, S.__file__, 'exec'), S.__dict__)
    net, metalora, tok = S.load_model(torch.bfloat16); box = {}
    for t in [texts[0]] + texts:
        g = [{'input_ids': tok(t, add_special_tokens=False)['input_ids'][:4096]}]
        def fn(): box['l'] = S.make_loras(net, metalora, tok, g)
        R.append(run(fn)); size.append(nbytes(box['l'])); ntok.append(len(g[0]['input_ids']))
else:
    from ga_eval import load_ga
    model, tok, gen = load_ga(attn='eager' if a.flops else 'sdpa'); box = {}
    for t in [texts[0]] + texts:
        def fn():
            with torch.inference_mode(): box['l'] = gen(t)
        R.append(run(fn)); size.append(nbytes(box['l'])); ntok.append(len(tok(t)['input_ids']))
R, size, ntok = R[1:], size[1:], ntok[1:]; i = 1 if a.flops else 0   # first call = warm-up
out = {'method': a.method, 'contexts': len(R), 'unit': 'flops' if a.flops else 'seconds', 'write': float(np.mean([x[i] for x in R])), 'context_tokens': float(np.mean(ntok)), 'adapter_MB': float(np.mean(size)) / 2**20}
json.dump(out, open(OUT / f"gen_{a.method}{'_flops' if a.flops else ''}.json", 'w'), indent=1); print(json.dumps(out), flush=True)
