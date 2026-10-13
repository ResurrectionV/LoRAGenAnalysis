"""Generative Adapter (released Mistral-7B-Instruct-v0.2 checkpoint, https://github.com/chentong0/generative-adapter) on the frozen sets."""

import argparse, time
from collections import defaultdict
from qa_common import *


def load_ga(attn="sdpa"):
    """-> (model, tokenizer, generate_adaptor); includes the small patches needed to run the release with current peft / transformers."""
    import torch

    sys.path.insert(0, GA_REPO)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from safetensors.torch import load_file
    from fastlora.eval_utils import fastlora_generate_adaptor
    from fastlora.config import FastLoraConfig
    from fastlora.model import (
        FastLoraModelForCausalLM,
        FastLoraModel,
        FastLoraLinear,
        FastLoraDecoderLayer,
    )
    import peft.peft_model as peft_model, peft.mapping as peft_mapping

    mapping = getattr(peft_model, "PEFT_TYPE_TO_MODEL_MAPPING", None) or getattr(
        peft_model, "PEFT_TYPE_TO_TUNER_MAPPING", None
    )
    mapping.update({"FASTLORA": FastLoraModel})
    peft_mapping.PEFT_TYPE_TO_CONFIG_MAPPING.update({"FASTLORA": FastLoraConfig})
    orig_set = FastLoraLinear.set_adapter  # newer peft passes inference_mode
    FastLoraLinear.set_adapter = lambda self, adapter_names, inference_mode=False, **kw: orig_set(
        self, adapter_names, **kw
    )
    orig_init = (
        FastLoraDecoderLayer.__init__
    )  # newer transformers read attention_type / layer_idx from the decoder layer

    def patched_init(self, layer, target_modules=None):
        orig_init(self, layer, target_modules)
        for k in ("attention_type", "layer_idx"):
            if hasattr(layer, k):
                object.__setattr__(self, k, getattr(layer, k))

    FastLoraDecoderLayer.__init__ = patched_init
    ck = os.environ.get("GA_CKPT")
    if not ck:
        from huggingface_hub import snapshot_download

        ck = snapshot_download("generative-adaptor/Generative-Adapter-Mistral-7B-Instruct-v0.2")
    ck = Path(ck)
    tok = AutoTokenizer.from_pretrained(MISTRAL, use_fast=True)
    tok.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(
        MISTRAL, dtype=torch.bfloat16, attn_implementation=attn
    ).to("cuda")
    cfg = json.load(open(ck / "adapter_config.json"))
    if cfg.get("task_type", "").startswith("FAST_LORA"):
        cfg["task_type"] = "CAUSAL_LM"
    fl = FastLoraConfig(
        **{k: v for k, v in cfg.items() if k in FastLoraConfig.__dataclass_fields__}
    )
    assert fl.fastlora_merge == "pre-norm-sum"
    model = FastLoraModelForCausalLM(base, fl).to("cuda").eval()
    model.load_state_dict(load_file(ck / "adapter_model.safetensors"), strict=False)
    gen = lambda text: fastlora_generate_adaptor(
        model, tok, text, merge_strategy="sequential-long", max_window_size=1024
    )
    return model, tok, gen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    a = ap.parse_args()
    import torch

    model, tok, gen = load_ga()
    f1f, emf = metrics()
    docs = load_docs()
    (RESULTS / "parts").mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        out = RESULTS / "parts" / f"mistral_ga_test_{ds}.{a.shard}of{a.nshard}.json"
        rows = json.load(open(out)) if out.exists() else []
        done = {r["cid"] for r in rows}
        by = defaultdict(list)
        for q in load_questions(ds):
            by[q["cid"]].append(q)
        cids = [c for i, c in enumerate(sorted(by)) if i % a.nshard == a.shard and c not in done]
        for n, c in enumerate(cids):
            t1 = time.time()
            with torch.inference_mode():
                lw = gen(context_block(ds, docs[c]["text"]))
            tg = time.time() - t1
            for q in by[c]:
                prompt = tok.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": EVAL_USER_TEMPLATE.format(question=q["question"]),
                        }
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ii = tok(prompt, return_tensors="pt").input_ids.to("cuda")
                with torch.inference_mode():
                    g = model.generate(
                        inputs=ii,
                        fastlora_weights=lw,
                        max_new_tokens=32,
                        pad_token_id=tok.eos_token_id,
                        return_dict_in_generate=True,
                        do_sample=False,
                    )
                raw = tok.decode(g.sequences[0][ii.shape[-1] :], skip_special_tokens=True)
                pred = extract_answer(raw)
                rows.append(
                    {
                        **q,
                        "raw": raw,
                        "pred": pred,
                        "prompt_tokens": int(ii.shape[-1]),
                        "adapter_gen_s": tg,
                        "f1": f1f(pred, q["golds"]),
                        "em": emf(pred, q["golds"]),
                    }
                )
            if n % 50 == 49 or n == len(cids) - 1:
                json.dump(rows, open(out, "w"))
                print(ds, f"{n + 1}/{len(cids)} docs", json.dumps(summarize(rows)), flush=True)
        json.dump(rows, open(out, "w"))
