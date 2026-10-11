"""Flip IoU depends on the reference (base) model, not only on the two adapters.  Same adapter pairs (25 pool members of ART / PIQA / ECQA / e-SNLI, full test
sets, lenient extraction), Flip IoU recomputed against different references: the real zero-shot base, a base that is always wrong (-> IoU of the correct sets),
a base that is always right (-> IoU of the error sets, Zeng et al.), and a few-shot base decode (TEXT_DIR/icl/<task>*.jsonl) if present.
Also the same statistic for T2L-vs-member pairs.  -> out/flip_base_dependence.json"""
import glob
from flip_common import *
out = {}
for ds in ["art", "piqa", "ecqa", "esnli"]:
    def corr(f):
        rows = [json.loads(l) for l in open(f)]; return np.array([(extract_nli_lenient(r["out"]) if ds == "esnli" else extract_mc_lenient(r["out"], 5 if ds == "ecqa" else 2)) == r["gold"] for r in rows])
    C = {os.path.basename(f)[:-6]: corr(f) for f in sorted(glob.glob(TEXT_DIR + f"{ds}/*.jsonl"))}; b = C.pop("base"); mem = [k for k in C if k.startswith("member")]; t2l = [k for k in C if k.startswith("t2l")]
    refs = {"zero-shot base (the usual Flip IoU)": b, "always-wrong reference (IoU of correct sets)": np.zeros_like(b), "always-right reference (IoU of error sets)": np.ones_like(b)}
    icl = sorted(glob.glob(TEXT_DIR + f"icl/{ds}*.jsonl"))
    if icl and len(corr(icl[0])) == len(b): refs["few-shot base"] = corr(icl[0])
    o = {"n_items": int(len(b)), "member_acc": float(100 * np.mean([C[k].mean() for k in mem]))}
    for name, rb in refs.items():
        mm = [iou(C[x] != rb, C[y] != rb) for i, x in enumerate(mem) for y in mem[i + 1:]]; tm = [iou(C[x] != rb, C[y] != rb) for x in t2l for y in mem]
        o[name] = dict(ref_acc=float(100 * rb.mean()), member_member=float(np.mean(mm)), t2l_member=float(np.mean(tm)), flipped_share_member=float(np.mean([(C[k] != rb).mean() for k in mem])))
    o["agreement"] = dict(member_member=float(np.mean([(C[x] == C[y]).mean() for i, x in enumerate(mem) for y in mem[i + 1:]])), t2l_member=float(np.mean([(C[x] == C[y]).mean() for x in t2l for y in mem])))
    out[ds] = o; print(ds, o["member_acc"], {k: (round(v["ref_acc"], 1), round(v["member_member"], 3), round(v["t2l_member"], 3)) for k, v in o.items() if isinstance(v, dict) and "ref_acc" in v}, o["agreement"])
json.dump(out, open(OUT + "flip_base_dependence.json", "w"), indent=1)
