"""Validation sets used only to choose the RAG top-k and the number of distillation steps: 2,000 questions per dataset from the
TRAIN splits, seed 42. SQuAD: train questions with their paragraph. SQuAD-N: the same questions, distractors from the train
paragraphs, same recipe (2,000 tokens). MuSiQue: answerable train questions, truncated to 4,096 tokens like the test documents."""
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from qa_common import *
import hashlib
dg = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
tok = AutoTokenizer.from_pretrained(str(SHINE_RUN / 'tokenizer'))
df = pd.read_parquet(hf_hub_download('rajpurkar/squad', 'plain_text/train-00000-of-00001.parquet', repo_type='dataset')).reset_index(drop=True)
pool = list(dict.fromkeys(df['context'])); plen = None
sub = df.sample(n=2000, random_state=42).reset_index(drop=True); Q = {ds: [] for ds in DATASETS}; docs = {}
def add(ds, qid, question, golds, text):
    ids = tok(text, truncation=True, max_length=4096)['input_ids']; cid = dg(ids)
    docs.setdefault(cid, {'cid': cid, 'n_tokens': len(ids), 'text': tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False), 'datasets': []})
    if ds not in docs[cid]['datasets']: docs[cid]['datasets'].append(ds)
    Q[ds].append({'id': qid, 'question': question, 'golds': golds, 'cid': cid, 'dataset': ds})
need = set(sub['context']); rng0 = random.Random(42); cand = rng0.sample(pool, 4000); plen = {c: len(tok.encode(c, add_special_tokens=False)) for c in set(cand) | need}
for _, r in sub.iterrows():
    golds = list(r['answers']['text']) or ['']; add('squad', r['id'], r['question'], golds, r['context'])
    rng = random.Random(int(dg(['squad_n_val_v1', 42, r['id']]), 16)); others = [c for c in cand if c != r['context']]; rng.shuffle(others)
    chosen, cur = [], plen[r['context']]
    for c in others:
        if cur + plen[c] > 2000: break
        chosen.append(c); cur += plen[c]
    chosen.insert(rng.randint(0, len(chosen)), r['context'])
    add('squad_n', r['id'], r['question'], golds, '\n\n'.join(f'Passage {i+1}: {c}' for i, c in enumerate(chosen)))
rows = [json.loads(l) for l in open(hf_hub_download('dgslibisey/MuSiQue', 'musique_ans_v1.0_train.jsonl', repo_type='dataset'))]
rows = [r for r in rows if r.get('answerable', True)]; random.Random(42).shuffle(rows)
for r in rows[:2000]:
    add('musique', r['id'], r['question'], [r['answer']] + list(r.get('answer_aliases', []) or []), '\n\n'.join(f"Title: {p['title']}\nText: {p['paragraph_text']}" for p in r['paragraphs']))
with open(DATA / 'docs_val.jsonl', 'w') as f:
    for d in docs.values(): f.write(json.dumps(d, ensure_ascii=False) + '\n')
for ds in DATASETS:
    with open(DATA / f'questions_val_{ds}.jsonl', 'w') as f:
        for q in Q[ds]: f.write(json.dumps(q, ensure_ascii=False) + '\n')
    print('val', ds, len(Q[ds]), 'docs', len({q['cid'] for q in Q[ds]}))
