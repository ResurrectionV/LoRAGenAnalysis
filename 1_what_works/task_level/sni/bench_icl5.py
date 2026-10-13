"""5-shot ICL for the 10 T2L benchmarks, replacing T2L's hand-written 3-shot examples (utils/eval_prompts.py)."""

import argparse, json, os, random
from datasets import load_dataset
import hyper_llm_modulator.vllm_eval as VE
from hyper_llm_modulator.utils import get_tokenizer


def _eval_gsm8k_icl(
    model_dir,
    lora_dirs=None,
    chat_template=None,
    in_context_message="",
    gpu_memory_utilization=0.7,
    per_sample_lora=False,
):
    """T2L's eval_gsm8k builds `problem` with the ICL examples but then passes template.format(**sample) (without them) to
    MathSample, so ICL never reaches the model. Identical to the original except that `problem` is what gets evaluated.
    """
    template = "Please answer the following question: {question}\n\n"
    samples = []
    for sample in VE.datasets.load_dataset("gsm8k", "main", split="test"):
        problem = template.format(**sample)
        if in_context_message:
            problem = in_context_message + "\n\n" + problem
        ans = VE.extract_answer_number(sample["answer"])
        ans = int(ans) if ans is not None else None
        samples.append(VE.MathSample(problem=problem, answer=ans))
    evaluator = VE.LanguageRestrictedMathTask(
        samples=samples, context_messages=[VE.fishfarm.Message("system", "")], languages=[]
    )
    return VE.eval_model(
        model_dir,
        lora_dirs,
        chat_template,
        gpu_memory_utilization,
        evaluator,
        prefill_text="Let's think step by step.",
        per_sample_lora=per_sample_lora,
    )


VE.EVAL_FNS["gsm8k"] = _eval_gsm8k_icl

HEADER = "\nHere are some examples of the tasks you will be asked to solve.\n\n"


def fmt_mc(q, labels, texts, ans, sep="\n"):
    return (
        f"Question: {q}\n"
        + sep.join(f"{l}: {t}" for l, t in zip(labels, texts))
        + f"\n\nAnswer: {ans}"
    )


def mbpp_ex(r):
    tests = "\n".join(r["test_list"])
    return (
        f"Instruction: {r['text']} Your code should statisfy the following assertions:\n"
        f"```python\n{tests}\n```\n\n```python\n{r['code']}\n```"
    )


def pool(task):
    """list of formatted training examples (only well-formed ones)"""
    if task == "gsm8k":
        return [
            f"Question: {r['question']}\n\nAnswer: {r['answer']}"
            for r in load_dataset("openai/gsm8k", "main", split="train")
        ]
    if task == "boolq":
        return [
            f"Passage: {r['passage']}\n\nQuestion: {r['question']}\n\nAnswer: {r['answer']}"
            for r in load_dataset("google/boolq", split="train")
        ]
    if task == "winogrande":
        return [
            f"Sentence: {r['sentence']}\n\nOption 1: {r['option1']}\n\nOption 2: "
            f"{r['option2']}\n\nAnswer: {r['answer']}"
            for r in load_dataset("allenai/winogrande", "winogrande_debiased", split="train")
        ]
    if task == "piqa":
        return [
            f"Question: {r['goal']}\n\n0: {r['sol1']}\n\n1: {r['sol2']}\n\nAnswer: {r['label']}"
            for r in load_dataset("ybisk/piqa", split="train")
        ]
    if task == "hellaswag":
        return [
            f"Passage: {r['ctx']}\n\n"
            + "\n\n".join(f"{i}: {e}" for i, e in enumerate(r["endings"]))
            + f"\n\nAnswer: {r['label']}"
            for r in load_dataset("Rowan/hellaswag", split="train")
        ]
    if task in ("arc_easy", "arc_challenge"):
        ds = load_dataset(
            "allenai/ai2_arc", "ARC-Easy" if task == "arc_easy" else "ARC-Challenge", split="train"
        )
        return [
            fmt_mc(r["question"], r["choices"]["label"], r["choices"]["text"], r["answerKey"])
            for r in ds
            if r["choices"]["label"] == ["A", "B", "C", "D"]
        ]
    if task == "openbookqa":
        ds = load_dataset("allenai/openbookqa", split="train")
        return [
            fmt_mc(r["question_stem"], r["choices"]["label"], r["choices"]["text"], r["answerKey"])
            for r in ds
        ]
    if task in ("mbpp", "humaneval"):
        return [
            mbpp_ex(r) for r in load_dataset("google-research-datasets/mbpp", "full", split="train")
        ]
    raise ValueError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--shots", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    tok = get_tokenizer(a.model_dir)
    for task in a.tasks:
        P = pool(task)
        out_f = f"{a.outdir}/{task}.json"
        R = (
            json.load(open(out_f))
            if os.path.exists(out_f)
            else {"task": task, "shots": a.shots, "per_seed": {}}
        )
        for seed in [int(s) for s in a.seeds.split(",")]:
            if str(seed) in R["per_seed"]:
                continue
            ex = random.Random(seed).sample(P, a.shots)
            VE.IN_CONTEXT_EXAMPLES[task] = HEADER + "".join(
                f"## Example {i + 1}\n{e}\n\n" for i, e in enumerate(ex)
            )
            res = VE.eval(
                a.model_dir,
                None,
                task=task,
                chat_template=tok.chat_template,
                use_icl=True,
                use_task_desc=False,
            )
            m = next(iter(res.values())).aggregate_metrics
            R["per_seed"][str(seed)] = m
            json.dump(R, open(out_f, "w"), indent=1)
            print(f"{task} seed {seed}: {m}", flush=True)
    print("== done ==", flush=True)


if __name__ == "__main__":  # vLLM uses spawn: the entry point must be guarded
    main()
