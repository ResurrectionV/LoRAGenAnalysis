"""Test documents and questions for the prompt-side baselines and context distillation: the frozen SHINE input ids (<= 4,096 tokens)
decoded back to text, so every method sees exactly the same contexts.
SQuAD 10,570 questions / 2,067 contexts; MuSiQue 2,417 / 2,417; SQuAD-N: 2,000 questions drawn with seed 42 (ids saved).
-> data/docs_test.jsonl, data/questions_test_<dataset>.jsonl, data/squad_n_ids.json"""
import glob
from transformers import AutoTokenizer
from qa_common import *
S = SHINE_RUN; DATA.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(str(S / 'tokenizer'))
groups = [g for f in sorted(glob.glob(str(S / 'blocks/0*.json'))) for g in json.load(open(f))['groups']]
allq = {ds: [] for ds in DATASETS}; docs = {}
for g in groups:
    for q in g['questions']:
        if q['dataset'] in allq: allq[q['dataset']].append({'id': q['id'], 'question': q['question'], 'golds': q['gold'], 'cid': g['cid'], 'dataset': q['dataset']})
ids = sorted(q['id'] for q in allq['squad_n']); keep = set(random.Random(42).sample(ids, 2000)); json.dump(sorted(keep), open(DATA / 'squad_n_ids.json', 'w'))
allq['squad_n'] = [q for q in allq['squad_n'] if q['id'] in keep]
need = {q['cid'] for ds in DATASETS for q in allq[ds]}
for g in groups:
    if g['cid'] in need:
        docs[g['cid']] = {'cid': g['cid'], 'n_tokens': len(g['input_ids']), 'text': tok.decode(g['input_ids'], skip_special_tokens=False, clean_up_tokenization_spaces=False),
                          'datasets': sorted({q['dataset'] for q in g['questions'] if q['dataset'] in DATASETS})}
with open(DATA / 'docs_test.jsonl', 'w') as f:
    for d in docs.values(): f.write(json.dumps(d, ensure_ascii=False) + '\n')
for ds in DATASETS:
    allq[ds].sort(key=lambda q: q['id'])
    with open(DATA / f'questions_test_{ds}.jsonl', 'w') as f:
        for q in allq[ds]: f.write(json.dumps(q, ensure_ascii=False) + '\n')
    print(ds, 'questions', len(allq[ds]), 'docs', len({q['cid'] for q in allq[ds]}))
print('docs total', len(docs))
