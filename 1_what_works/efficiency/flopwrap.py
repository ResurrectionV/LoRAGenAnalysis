"""Count FLOPs of an unmodified script with torch.utils.flop_counter.FlopCounterMode (forward and backward ops both pass through it).
usage: flopwrap.py steps K OUT [-m] TARGET args...   cumulative FLOPs at every optimizer.step(); after K steps write per-step deltas and exit
       flopwrap.py total 0 OUT [-m] TARGET args...   run to completion, write the total"""
import json, os, runpy, sys, torch
from torch.utils.flop_counter import FlopCounterMode
from torch.optim.optimizer import register_optimizer_step_post_hook
mode, K, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; rest = sys.argv[4:]
fc = FlopCounterMode(display=False); fc.__enter__(); marks = []
def dump(extra=None):
    d = [b - a for a, b in zip(marks[:-1], marks[1:])]
    json.dump({"mode": mode, "cumulative_at_step": marks, "per_step": d, "mean_per_step": sum(d) / len(d) if d else None,
               "total": fc.get_total_flops(), **(extra or {})}, open(out, "w"), indent=1)
def hook(opt, args, kwargs):
    marks.append(fc.get_total_flops())
    if mode == "steps" and len(marks) == K + 1: dump(); print("FLOPWRAP steps done", flush=True); os._exit(0)
register_optimizer_step_post_hook(hook)
import atexit; atexit.register(lambda: mode == "total" and dump())
if rest[0] == "-m": sys.path.insert(0, os.getcwd()); sys.argv = rest[1:]; runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
else: sys.argv = rest; sys.path.insert(0, os.path.dirname(os.path.abspath(rest[0]))); runpy.run_path(rest[0], run_name="__main__")
