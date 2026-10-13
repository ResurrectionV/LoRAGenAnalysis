"""Answer the questions with the generated adapters."""

import argparse
from shine_common import *
from qa_common import extract_answer, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--block", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    a = p.parse_args()
    groups = block_groups(a.block, a.shard, a.nshard)
    out = RUN / "results" / f"{a.block}.{a.shard}.json"
    rows = read(out) if out.exists() else []
    done = {result_key(r) for r in rows}
    pending = [g for g in groups if not all(result_key(q) in done for q in g["questions"])]
    base = RUN / "vllm_base"
    f1f, emf = metrics()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(base))
    llm = LLM(
        model=str(base),
        tokenizer=str(base),
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=8,
        max_loras=8,
        max_cpu_loras=16,
        max_model_len=4128,
        max_num_seqs=128,
        gpu_memory_utilization=0.85,
        generation_config="vllm",
        seed=42,
        enforce_eager=True,
    )
    sampling = SamplingParams(temperature=0, max_tokens=32, stop_token_ids=[tok.eos_token_id])
    for offset in range(0, len(pending), 8):  # at most 8 adapters per submitted window
        requests, questions, prompts = [], [], []
        for i, g in enumerate(pending[offset : offset + 8]):
            req = LoRARequest(g["cid"], offset + i + 1, str(RUN / "adapters" / a.block / g["cid"]))
            for q in g["questions"]:
                if result_key(q) in done:
                    continue
                questions.append(q)
                requests.append(req)
                prompts.append({"prompt_token_ids": q["prompt_ids"]})
        for start in range(0, len(questions), 128):
            outputs = llm.generate(
                prompts[start : start + 128],
                sampling,
                lora_request=requests[start : start + 128],
                use_tqdm=False,
            )
            for q, output in zip(questions[start : start + 128], outputs):
                raw = tok.decode(output.outputs[0].token_ids, skip_special_tokens=True)
                pred = extract_answer(raw)
                rows.append(
                    {k: v for k, v in q.items() if k != "prompt_ids"}
                    | {
                        "raw": raw,
                        "pred": pred,
                        "f1": f1f(pred, q["gold"]),
                        "em": emf(pred, q["gold"]),
                    }
                )
                done.add(result_key(q))
            write(out, rows)


if __name__ == "__main__":
    main()
