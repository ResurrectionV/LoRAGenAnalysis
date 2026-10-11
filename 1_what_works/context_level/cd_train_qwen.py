"""Context Distillation, Qwen3-8B: one LoRA per document, trained so that the student (question only, no document) matches the teacher
(same base model, document in the prompt) on the teacher's answer tokens.
 LoRA = SHINE's parameterisation (rank 8 on q,k,v,o,gate,up,down of all 36 layers, dW = A@B, no bias), through SHINE's LoraQwen forward, which takes
 one LoRA per document in the batch -> D documents are trained simultaneously and independently (separate leaf tensors, element-wise Adam).
 Loss per answer position = cross-entropy to the teacher's top-64 distribution (renormalised) = truncated KL(teacher||student); the end-of-turn token is a one-hot target.
 Student prompt = the question-only prompt the adapter is later evaluated with. Constant LR, no warmup, so the adapters saved at
 intermediate steps equal separate shorter runs. Init: A ~ N(0, 0.001) (SHINE's scale), B = 0.
usage: cd_train_qwen.py --split test --cids FILE --out DIR --lr 1e-3 [--D 8 --m 8 --save 10,30,40,50]   -> DIR/s<step>/<cid>/ + DIR/timing.<tag>.json"""
import argparse, math, pickle, time
from qa_common import *
sys.path.insert(0, str(Path(__file__).resolve().parent / "shine"))
ap = argparse.ArgumentParser(); ap.add_argument('--split', default='test'); ap.add_argument('--cids', required=True); ap.add_argument('--out', required=True); ap.add_argument('--teacher', default=None)
ap.add_argument('--lr', type=float, required=True); ap.add_argument('--D', type=int, default=8); ap.add_argument('--m', type=int, default=8); ap.add_argument('--save', default='10,30,40,50'); ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
import torch
torch.manual_seed(a.seed)
from transformers import AutoTokenizer
from shine_common import build_cfg, BASE, QWEN_TEMPLATE        # also puts the SHINE repo on sys.path
from generate import export_lora, map_tensors
from utils.myinit import _import_class
cfg = build_cfg(8, 128); MC, CC = _import_class(cfg.model.metamodel_class_path), _import_class(cfg.model.config_class_path)
config = CC.from_pretrained(str(BASE)); config.num_mem_token = -1
with torch.device('meta'): temp = MC(config)
config.num_mem_token = temp.lora_params_numel(8) // (config.hidden_size * config.num_hidden_layers); del temp
model = MC.from_pretrained(str(BASE), config=config, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
tok = AutoTokenizer.from_pretrained(str(BASE), padding_side='right'); tok.add_tokens(['<RECON>', '<COMP>', '<NOTHING>']); model.resize_token_embeddings(len(tok))
tok.chat_template = QWEN_TEMPLATE; model = model.cuda().eval().requires_grad_(False); SCALE = cfg.metanetwork.transformer_cfg.scale
EOT = tok.convert_tokens_to_ids('<|im_end|>'); PAD = tok.pad_token_id if tok.pad_token_id is not None else EOT
T = pickle.load(open(a.teacher or DATA / f'cd_qwen_{a.split}_teacher.pkl', 'rb'))
cids = [c for c in json.load(open(a.cids)) if len(T.get(c, [])) > 0]; saves = sorted(int(s) for s in a.save.split(',')); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
def encode(c):
    ex = []
    for t in T[c]:
        p = tok(tok.apply_chat_template([{'role': 'user', 'content': EVAL_USER_TEMPLATE.format(question=t['question'])}], tokenize=False, add_generation_prompt=True))['input_ids']
        ans = list(t['ans_ids']) + [EOT]; n = len(ans)
        ti = torch.zeros(n, 64, dtype=torch.long); tp = torch.zeros(n, 64)
        if n > 1: ti[:n - 1] = torch.from_numpy(t['top_ids'].astype('int64')); tp[:n - 1] = torch.softmax(torch.from_numpy(t['top_lp'].astype('float32')), -1)
        ti[n - 1, 0] = EOT; tp[n - 1, 0] = 1.0
        ex.append((p, ans, ti, tp))
    return ex
template = model.init_lora_dict(8, SCALE, 'cuda')
def new_lora(D):
    def mk(node):
        if isinstance(node, dict): return {k: mk(v) for k, v in node.items()}
        return None if node is None else node
    ld = {}
    for layer, parts in template.items():
        ld[layer] = {}
        for fam, mods in parts.items():
            ld[layer][fam] = {}
            for name, item in mods.items():
                A = (torch.randn(D, *item['A'].shape[1:], device='cuda') * math.sqrt(SCALE)).requires_grad_(True)
                B = torch.zeros(D, *item['B'].shape[1:], device='cuda', requires_grad=True)
                ld[layer][fam][name] = {'A': A, 'B': B, 'C': None}
    return ld
leaves = lambda ld: [t for parts in ld.values() for mods in parts.values() for item in mods.values() for t in (item['A'], item['B'])]
def seq_losses(batch, ld, D, m):
    Lmax = max(len(p) + len(ans) for p, ans, _, _ in batch); ids = torch.full((D * m, Lmax), PAD); att = torch.zeros(D * m, Lmax, dtype=torch.long)
    rows, cols, TI, TP = [], [], [], []
    for b, (p, ans, ti, tp) in enumerate(batch):
        s = p + ans; ids[b, :len(s)] = torch.tensor(s); att[b, :len(s)] = 1
        rows += [b] * len(ans); cols += list(range(len(p) - 1, len(p) - 1 + len(ans))); TI.append(ti); TP.append(tp)
    TI = torch.cat(TI).cuda(); TP = torch.cat(TP).cuda(); rows_t = torch.tensor(rows).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(input_ids=ids.cuda(), attention_mask=att.cuda(), loradict=ld, ignore_mem_token=True, use_cache=False).logits
    lsm = torch.log_softmax(logits[rows_t, torch.tensor(cols).cuda()].float(), -1)
    tok_loss = -(TP * lsm.gather(1, TI)).sum(-1)                                   # per answer position: CE to the teacher's top-64
    return torch.zeros(D * m, device='cuda').index_add_(0, rows_t, tok_loss) / torch.bincount(rows_t, minlength=D * m).clamp(min=1)
timing = {}; g = torch.Generator().manual_seed(a.seed); t_all = time.time()
for gi in range(0, len(cids), a.D):
    grp = cids[gi:gi + a.D]
    if all((out / f's{s}' / c / 'ready.json').exists() for c in grp for s in saves): continue
    D = len(grp); EX = [encode(c) for c in grp]
    ld = new_lora(D); opt = torch.optim.Adam(leaves(ld), lr=a.lr); train_s = 0.0; last = None
    for step in range(1, saves[-1] + 1):
        t0 = time.time(); batch = [EX[d][int(torch.randint(len(EX[d]), (1,), generator=g))] for d in range(D) for _ in range(a.m)]
        seq_loss = seq_losses(batch, ld, D, a.m)
        loss = seq_loss.view(D, a.m).mean(1).sum()                                     # documents are independent: sum over documents
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); torch.cuda.synchronize(); train_s += time.time() - t0; last = loss.item() / D
        if step in saves:
            cpu = map_tensors(ld, lambda t: t.detach().to(torch.bfloat16).cpu())
            for i, c in enumerate(grp): export_lora(cpu, i, out / f's{step}' / c, c); timing.setdefault(c, {})[step] = train_s / D
            del cpu
    del ld, opt; torch.cuda.empty_cache()
    json.dump(timing, open(out / f'timing.{Path(a.cids).stem}.json', 'w'))
    print(f'group {gi // a.D + 1}/{math.ceil(len(cids) / a.D)} docs {D} loss/doc {last:.4f} train {train_s:.0f}s ({train_s / D:.1f} s/doc) peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB total {time.time() - t_all:.0f}s', flush=True)
