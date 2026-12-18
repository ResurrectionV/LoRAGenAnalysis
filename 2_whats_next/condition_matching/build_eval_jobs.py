"""Evaluation job lists for 1_what_works/task_level/sni/eval_engine.py (written after all adapters exist).

Usage: build_eval_jobs.py [GENERATORS=dnd,t2l,loragen]
"""

import json, os, sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../1_what_works/task_level/sni")
)
from sni_common import SNI_DIR as W, read_list as rd

M = (sys.argv[1] if len(sys.argv) > 1 else "dnd,t2l,loragen").split(",")
U, V, S = rd("unseen36"), rd("val24"), rd("train220")
# 40 training tasks of the seen-task matrix (random.Random(0), stratified over the SNI categories)
S40 = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen40.txt")) if l.strip()]
assert len(S40) == 40 and set(S40) <= set(S)
gp = lambda m, t, i: f"{W}/gen/{m}/{t}/" + (f"sample{i+1}" if m.startswith("t2l") else f"g{i}")
J = []


def add(name, adapter, suites):
    if adapter is not None:
        assert os.path.isfile(adapter + "/adapter_model.safetensors"), adapter
    J.append({"name": name, "adapter": adapter, "suites": suites})


add("base", None, [f"sni:{t}" for t in U + V + S] + [f"sni2:{t}" for t in U + V + S])
for t in U + V + S:
    add(f"sni_sft/{t}", f"{W}/bank/lora/{t}", [f"sni:{t}"])
for m in M:
    for i in range(10):
        for t in U:
            add(f"sni_unseen/{m}/c{i}/{t}", gp(m, t, i), [f"sni:{t}"])
        add(f"sni_uninf/{m}/u{i}", f"{W}/gen/{m}/_uninf_sni/u{i}", [f"sni:{x}" for x in U])
    for i in range(3):
        for t in S:
            add(f"sni_seen/{m}/c{i}/{t}", gp(m, t, i), [f"sni:{t}"])
        for t in U:
            add(f"sni_cross/{m}/c{i}/{t}", gp(m, t, i), [f"sni:{x}" for x in U])
for t in U:
    add(f"sni_cross/sft/c0/{t}", f"{W}/bank/lora/{t}", [f"sni:{x}" for x in U])
# 40 x 40 matrix on seen tasks: the adapter of training task s (SFT: its own LoRA; generators: first
# condition) evaluated on all 40 tasks
for s in S40:
    add(f"sni_cross_seen/sft/{s}", f"{W}/bank/lora/{s}", [f"sni:{x}" for x in S40])
    for m in M:
        add(f"sni_cross_seen/{m}/{s}", gp(m, s, 0), [f"sni:{x}" for x in S40])
json.dump(J, open(f"{W}/prep/evaljobs_main.json", "w"))
print(len(J), "jobs")
json.dump(
    [{"name": "mean_adapter", "adapter": None, "suites": [f"sni:{t}" for t in U + V + S]}],
    open(f"{W}/prep/evaljobs_mean.json", "w"),
)
