"""The ten T2L benchmarks with the protocol of the T2L evaluation harness (https://github.com/SakanaAI/text-to-lora), one vLLM engine, many adapters per call."""

import argparse, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.environ.get("T2L_REPO", "text-to-lora"))  # the harness uses repo-relative paths
import vllm
from vllm.lora.request import LoRARequest
import hyper_llm_modulator.vllm_eval as VE
from hyper_llm_modulator.utils import get_tokenizer
from fishfarm.models.vllm_model import VLLMModel
import re

_TURN_TAGS = ("<start_of_turn>", "<end_of_turn>", "<|im_start|>", "<|im_end|>", "<|eot_id|>")
_TURN_LINE_RE = re.compile(r"(?m)^[ \t]*(model|user)[ \t]*$")


def _strip_chat_artifacts(text):
    """cut echoed turn headers / turn tags from an output before it is scored"""
    while True:
        stripped = text.lstrip("\n")
        if stripped.startswith("model\n") or stripped.startswith("user\n"):
            text = stripped.split("\n", 1)[1]
            continue
        break
    for tag in _TURN_TAGS:
        idx = text.find(tag)
        if idx != -1:
            text = text[:idx]
    m = _TURN_LINE_RE.search(text)
    return text[: m.start()].rstrip("\n") if m else text


from fishfarm.models.base import GenerationResult
import bench_icl5 as ICL

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("out")
ap.add_argument("--model", required=True)
ap.add_argument("--k", type=int, default=16)
ap.add_argument("--gpu-frac", type=float, default=0.95)
ap.add_argument("--dtype", default="auto")
ap.add_argument("--tokenizer-from", default="")
a = ap.parse_args()
VE.eval_model = lambda model_dir, lora_dirs, chat_template, gpu, evaluator, prefill_text="", per_sample_lora=False: (
    evaluator,
    prefill_text,
)
tok = get_tokenizer(a.tokenizer_from or a.model)
TPL = tok.chat_template


class Captured(Exception):
    pass


class Cap(VLLMModel):
    def __init__(s, prefill, outputs=None):
        s.chat_template = TPL
        s.prefill = prefill
        s.outputs = outputs
        s.prompts = None

    def get_tokenizer(s):
        return tok

    def _into_prompt(s, messages):
        return VLLMModel._into_prompt(s, messages) + (s.prefill if s.prefill is not None else "")

    def generate(s, requests):
        if s.outputs is None:
            s.prompts = [s._into_prompt(r.messages) for r in requests]
            raise Captured()
        assert len(requests) == len(s.outputs)
        return [
            GenerationResult(request=r, generation=_strip_chat_artifacts(t))
            for r, t in zip(requests, s.outputs)
        ]


SU = {}


def suite(name):
    if name not in SU:
        if name.startswith("icl"):
            seed, task = name[3:].split(":")
            P = ICL.pool(task)
            ex = random.Random(int(seed)).sample(P, 5)
            VE.IN_CONTEXT_EXAMPLES[task] = ICL.HEADER + "".join(
                f"## Example {i + 1}\n{e}\n\n" for i, e in enumerate(ex)
            )
            ev, pre = VE.eval(a.model, None, task=task, chat_template=TPL, use_icl=True)
        else:
            ev, pre = VE.eval(a.model, None, task=name, chat_template=TPL)
        c = Cap(pre)
        try:
            ev.evaluate(c)
        except Captured:
            pass
        SU[name] = (ev, pre, c.prompts)
        print(f"suite {name}: {len(c.prompts)} items, prefill {pre!r}", flush=True)
    return SU[name]


def main():
    global SU
    jobs = json.load(open(a.jobs))
    os.makedirs(a.out, exist_ok=True)
    jobs = sorted(
        jobs, key=lambda j: (j["adapter"] is not None, ",".join(j["suites"])[:80], j["name"])
    )
    base = [j for j in jobs if j["adapter"] is None]
    lj = [j for j in jobs if j["adapter"] is not None]
    waves = [[j] for j in base] + [lj[i : i + a.k] for i in range(0, len(lj), a.k)]
    kw = (
        dict(enable_lora=True, max_lora_rank=16, max_loras=a.k, max_cpu_loras=max(2 * a.k, 32))
        if lj
        else {}
    )
    if a.dtype != "auto":
        kw["dtype"] = a.dtype
    llm = vllm.LLM(a.model, seed=42, max_model_len=2**12, gpu_memory_utilization=a.gpu_frac, **kw)
    sp = vllm.SamplingParams(
        temperature=0,
        top_p=1,
        max_tokens=2**9,
        repetition_penalty=1.0,
        stop=["<end_of_turn>", "<|im_end|>", "<|eot_id|>"],
    )
    uid = (os.getpid() % 1000) * 1000
    T0 = time.time()
    tot = 0
    for wi, wave in enumerate(waves):
        wave = [j for j in wave if not os.path.isfile(f"{a.out}/{j['name']}.json")]
        if not wave:
            continue
        t0 = time.time()
        per = []
        for j in wave:
            uid += 1
            lr = LoRARequest(f"a{uid}", uid, j["adapter"]) if j["adapter"] else None
            e = []
            for s in j["suites"]:
                e += [(p, lr) for p in suite(s)[2]]
            per.append(e)
        order = [
            (ji, r)
            for r in range(max(len(e) for e in per))
            for ji, e in enumerate(per)
            if r < len(e)
        ]
        P = [per[ji][r][0] for ji, r in order]
        LR = [per[ji][r][1] for ji, r in order]
        outs = llm.generate(P, sp, lora_request=LR if wave[0]["adapter"] else None, use_tqdm=False)
        texts = [[None] * len(e) for e in per]
        ntk = 0
        for (ji, r), o in zip(order, outs):
            texts[ji][r] = o.outputs[0].text
            ntk += len(o.outputs[0].token_ids)
        dt = time.time() - t0
        tot += len(P)
        print(
            f"[wave {wi}] {len(wave)} adapters, {len(P)} items, {ntk} tokens in {dt:.0f}s -> "
            f"{len(P)/dt:.1f} items/s, {ntk/dt:.0f} tok/s | first {wave[0]['name']}",
            flush=True,
        )
        for ji, j in enumerate(wave):
            res = {"adapter": j["adapter"], "model": a.model, "suites": {}}
            k0 = 0
            for s in j["suites"]:
                ev, pre, pr = suite(s)
                tx = texts[ji][k0 : k0 + len(pr)]
                k0 += len(pr)
                r = ev.evaluate(Cap(pre, tx))
                det = [
                    {
                        k: v
                        for k, v in d.items()
                        if k
                        in (
                            "is_correct",
                            "correct",
                            "base_status",
                            "plus_status",
                            "output",
                            "prediction",
                            "answer",
                        )
                    }
                    for d in r.sample_details
                ]
                res["suites"][s] = {"metrics": r.aggregate_metrics, "n": len(pr), "details": det}
            os.makedirs(os.path.dirname(f"{a.out}/{j['name']}.json"), exist_ok=True)
            json.dump(res, open(f"{a.out}/{j['name']}.json.tmp", "w"), default=str)
            os.replace(f"{a.out}/{j['name']}.json.tmp", f"{a.out}/{j['name']}.json")
            print(
                f"   {j['name']:<50} "
                + "  ".join(
                    f"{s}: {list(v['metrics'].items())[:2]}" for s, v in res["suites"].items()
                )[:300],
                flush=True,
            )
    print(f"== ENGINE DONE {tot} items, {time.time()-T0:.0f}s ==", flush=True)


if __name__ == "__main__":
    main()
