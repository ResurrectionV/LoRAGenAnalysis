"""Context Distillation data: training questions and teacher targets for every document, with the SAME base model that is later the student.
 stage q : the base model reads each ~150-200-token chunk of the document (the RAG chunks, so every part of the document is covered) and writes
           questions; per document 20 questions if it is a single chunk, otherwise 2 per chunk (1 per chunk if that would exceed 50).
 dedup   : a generated question is dropped if, after normalisation, it equals a TEST question of the same document or has token-F1 >= 0.8 with one;
           duplicates among the generated questions are dropped too. Counts go to data/cd_<model>_<split>_dedup_stats.json.
 stage t : teacher = base model with the whole document in the prompt (the in-context prompt). Greedy answer (<=32 tokens) and, at every answer
           position, the teacher's top-64 token log-probabilities (vLLM logprobs) -> data/cd_<model>_<split>_teacher.pkl
usage: cd_prep.py --model qwen --split test --stage q|t   (dedup runs at the end of stage q)"""
import argparse, math, pickle, string, time
from collections import defaultdict
from qa_common import *
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='qwen'); ap.add_argument('--split', default='test'); ap.add_argument('--stage', required=True, choices=['q', 't'])
ap.add_argument('--cids', default=None, help='optional json list of context ids (validation subset)'); ap.add_argument('--gpu-frac', type=float, default=.95); a = ap.parse_args()
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
path = QWEN if a.model == 'qwen' else MISTRAL; tok = AutoTokenizer.from_pretrained(path); tag = f'cd_{a.model}_{a.split}'
docs = load_docs(a.split); CH = json.load(open(DATA / f'chunks_{a.split}.json'))
if a.cids: keep = set(json.load(open(a.cids))); docs = {c: d for c, d in docs.items() if c in keep}; tag += '_sub'
norm = lambda s: ' '.join(re.sub(r'\b(a|an|the)\b', ' ', ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))).split())
def qf1(x, y):
    x, y = norm(x).split(), norm(y).split(); c = sum(min(x.count(w), y.count(w)) for w in set(x))
    return 0.0 if c == 0 else 2 * c / (len(x) + len(y))
llm = LLM(model=path, dtype='bfloat16', gpu_memory_utilization=a.gpu_frac, max_model_len=8192, max_num_seqs=256, enable_prefix_caching=True, enforce_eager=True, seed=42,
          generation_config='vllm', max_logprobs=64)
stop = [151645, 151643] if a.model == 'qwen' else None
if a.stage == 'q':
    QP = ("Passage:\n{chunk}\n\nWrite {n} different questions about facts stated in this passage. Each question must be answerable with a short span "
          "(a few words) taken from the passage, and must be understandable on its own: name the people, places and things explicitly and never say "
          "\"the passage\" or \"the text\". Output exactly {n} lines, one question per line, with no numbering and no answers.")
    items = []
    for c in docs:
        k = len(CH[c]); per = 20 if k == 1 else (2 if 2 * k <= 50 else 1)
        for i, ch in enumerate(CH[c]): items.append((c, i, per))
    outs = llm.generate([chat(tok, QP.format(chunk=CH[c][i]['text'], n=per)) for c, i, per in items],
                        SamplingParams(temperature=0, max_tokens=48 * 20, seed=42, stop_token_ids=stop), use_tqdm=False)
    raw = defaultdict(list)
    for (c, i, per), o in zip(items, outs):
        for line in o.outputs[0].text.split('\n'):
            line = re.sub(r'^\s*(\d+[.)]|[-*•])\s*', '', line).strip()
            if line.endswith('?') and 4 <= len(line.split()) <= 60: raw[c].append({'chunk': i, 'question': line})
    test_q = defaultdict(list)
    for ds in DATASETS:
        for q in load_questions(ds, a.split): test_q[q['cid']].append(q['question'])
    kept = {}; st = dict(docs=len(docs), generated=0, dropped_vs_test=0, dropped_internal=0, kept=0)
    for c in docs:
        seen, out = set(), []
        for r in raw[c]:
            st['generated'] += 1; n = norm(r['question'])
            if any(norm(t) == n or qf1(t, r['question']) >= 0.8 for t in test_q[c]): st['dropped_vs_test'] += 1; continue
            if n in seen: st['dropped_internal'] += 1; continue
            seen.add(n); out.append(r)
        kept[c] = out[:50]; st['kept'] += len(kept[c])
    nk = sorted(len(v) for v in kept.values()); st.update(min_per_doc=nk[0], median_per_doc=nk[len(nk) // 2], max_per_doc=nk[-1], docs_under_10=sum(x < 10 for x in nk))
    json.dump(kept, open(DATA / f'{tag}_questions.json', 'w')); json.dump(st, open(DATA / f'{tag}_dedup_stats.json', 'w'), indent=1); print(json.dumps(st), flush=True)
else:
    KQ = json.load(open(DATA / f'{tag}_questions.json')); ds_of = {c: (d['datasets'][0] if d['datasets'] else 'squad') for c, d in docs.items()}
    items = [(c, j) for c in docs for j in range(len(KQ[c]))]
    prompts = [{'prompt_token_ids': tok.encode(build_prompt({'context_block': context_block(ds_of[c], docs[c]['text']), 'question': KQ[c][j]['question']}, tok), add_special_tokens=False)} for c, j in items]
    t0 = time.time(); outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=32, seed=42, logprobs=64, stop_token_ids=stop), use_tqdm=False)
    import numpy as np
    T = defaultdict(list); nlen = 0
    for (c, j), o in zip(items, outs):
        g = o.outputs[0]; ids = list(g.token_ids); lps = g.logprobs
        if g.finish_reason == 'length': nlen += 1
        ti = np.zeros((len(ids), 64), dtype=np.int32); tl = np.full((len(ids), 64), -1e4, dtype=np.float32)
        for t, d in enumerate(lps):
            kv = sorted(d.items(), key=lambda kv: -kv[1].logprob)[:64]
            ti[t, :len(kv)] = [k for k, _ in kv]; tl[t, :len(kv)] = [v.logprob for _, v in kv]
        T[c].append({'question': KQ[c][j]['question'], 'answer': g.text, 'ans_ids': ids, 'top_ids': ti, 'top_lp': tl.astype(np.float16), 'finish': g.finish_reason})
    pickle.dump(dict(T), open(DATA / f'{tag}_teacher.pkl', 'wb')); print('teacher targets', len(items), 'length stops', nlen, f'{time.time() - t0:.0f}s', flush=True)
