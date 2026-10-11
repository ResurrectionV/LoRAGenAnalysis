"""Evaluation job lists for 1_what_works/task_level/sni/eval_engine.py (written after all adapters exist).
  base, SFT adapters                         -> SNI seen / unseen reference rows
  sni_unseen/<gen>/c<i>/<task>   i < 10      matched condition, 36 unseen tasks
  sni_seen/<gen>/c<i>/<task>     i < 3       220 training tasks
  sni_cross/<gen>/c<i>/<task>    i < 3       the adapter generated for <task>, evaluated on ALL 36 unseen tasks (36 x 36 matrix;
                                             its diagonal is the matched condition, off-diagonal cells are mismatched conditions)
  sni_cross/sft/c0/<task>                    the same matrix for the 36 SFT adapters
  sni_uninf/<gen>/u<i>           i < 10      adapters generated from uninformative text, on all 36 unseen tasks
  mean_adapter                               mean of the 220 SFT adapters (merged model, separate job file)
usage: build_eval_jobs.py [GENERATORS=dnd,t2l,loragen]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../1_what_works/task_level/sni"))
from sni_common import SNI_DIR as W, read_list as rd
M = (sys.argv[1] if len(sys.argv) > 1 else "dnd,t2l,loragen").split(",")
U, V, S = rd("unseen36"), rd("val24"), rd("train220")
gp = lambda m, t, i: f"{W}/gen/{m}/{t}/" + (f"sample{i+1}" if m.startswith("t2l") else f"g{i}")
J = []
def add(name, adapter, suites):
    if adapter is not None: assert os.path.isfile(adapter + "/adapter_model.safetensors"), adapter
    J.append({"name": name, "adapter": adapter, "suites": suites})
add("base", None, [f"sni:{t}" for t in U + V + S] + [f"sni2:{t}" for t in U + V + S])
for t in U + V + S: add(f"sni_sft/{t}", f"{W}/bank/lora/{t}", [f"sni:{t}"])
for m in M:
    for i in range(10):
        for t in U: add(f"sni_unseen/{m}/c{i}/{t}", gp(m, t, i), [f"sni:{t}"])
        add(f"sni_uninf/{m}/u{i}", f"{W}/gen/{m}/_uninf_sni/u{i}", [f"sni:{x}" for x in U])
    for i in range(3):
        for t in S: add(f"sni_seen/{m}/c{i}/{t}", gp(m, t, i), [f"sni:{t}"])
        for t in U: add(f"sni_cross/{m}/c{i}/{t}", gp(m, t, i), [f"sni:{x}" for x in U])
for t in U: add(f"sni_cross/sft/c0/{t}", f"{W}/bank/lora/{t}", [f"sni:{x}" for x in U])
json.dump(J, open(f"{W}/prep/evaljobs_main.json", "w")); print(len(J), "jobs")
json.dump([{"name": "mean_adapter", "adapter": None, "suites": [f"sni:{t}" for t in U + V + S]}], open(f"{W}/prep/evaljobs_mean.json", "w"))
