"""SHINE: one generated LoRA per context, exported as a PEFT adapter for vLLM.

Usage: generate.py --block 00000 [--shard i --nshard n]
"""

import argparse, gc, shutil, time
from shine_common import *


def map_tensors(node, fn):
    if isinstance(node, dict):
        return {k: map_tensors(v, fn) for k, v in node.items()}
    return fn(node) if hasattr(node, "shape") else node


def load_model(dtype):
    import torch
    from metanetwork_family import Metanetwork  # SHINE repo
    from utils.myinit import _import_class
    from transformers import AutoTokenizer

    torch.manual_seed(42)
    cfg = build_cfg(8, 128)
    MC, CC = _import_class(cfg.model.metamodel_class_path), _import_class(
        cfg.model.config_class_path
    )
    config = CC.from_pretrained(str(BASE))
    config.num_mem_token = -1
    cfg.hidden_size, cfg.num_layers = config.hidden_size, config.num_hidden_layers
    with torch.device("meta"):
        temp = MC(config)
    config.num_mem_token = temp.lora_params_numel(8) // (cfg.hidden_size * cfg.num_layers)
    cfg.num_mem_token = config.num_mem_token
    del temp
    model = MC.from_pretrained(
        str(BASE), config=config, torch_dtype=dtype, attn_implementation="sdpa"
    )
    model.reset_mem_tokens()
    tok = AutoTokenizer.from_pretrained(str(BASE), padding_side="left")
    tok.add_tokens(["<RECON>", "<COMP>", "<NOTHING>"])
    model.resize_token_embeddings(len(tok))
    net = Metanetwork(model, cfg, model.lora_params_numel(8)).to(dtype=dtype)
    net.metanetwork.load_state_dict(
        torch.load(CKPT / "metanetwork.pth", map_location="cpu", weights_only=False)
    )
    with torch.no_grad():
        model.model.mem_tokens.copy_(
            torch.load(CKPT / "mem_tokens.pt", map_location="cpu", weights_only=False).to(dtype)
        )
    net = net.cuda().eval().requires_grad_(False)
    metalora = map_tensors(
        torch.load(CKPT / "metalora.pth", map_location="cpu", weights_only=False),
        lambda t: t.detach().to(device="cuda", dtype=dtype),
    )
    return net, metalora, tok


def make_loras(net, metalora, tok, groups):
    import torch

    padded = tok.pad(
        {"input_ids": [g["input_ids"] for g in groups]}, padding=True, return_tensors="pt"
    ).to("cuda")
    # Memory tokens are appended after padding; explicit positions give context and memory tokens the positions of unpadded inference.
    nmem = net.metamodel.config.num_mem_token
    extended_mask = torch.cat(
        [padded.attention_mask, torch.ones((len(groups), nmem), device="cuda", dtype=torch.long)],
        dim=1,
    )
    positions = extended_mask.cumsum(-1) - 1
    positions.masked_fill_(extended_mask == 0, 0)
    with torch.inference_mode():
        out = net.metamodel.model(
            input_ids=padded.input_ids,
            attention_mask=padded.attention_mask,
            position_ids=positions,
            loradict=metalora,
            use_cache=False,
        )
        states = out.memory_states.to(next(net.metanetwork.parameters()).dtype)
        del out
        return net.metamodel.generate_lora_dict(8, net.scale, net.metanetwork(states))


def export_base(net, tok):
    """Base model with SHINE's resized vocabulary, for vLLM."""
    path = RUN / "vllm_base"
    if (path / "ready.json").exists():
        return
    path.mkdir(parents=True, exist_ok=True)
    state = {
        k: v.detach().cpu()
        for k, v in net.metamodel.state_dict().items()
        if k != "model.mem_tokens"
    }
    net.metamodel.save_pretrained(
        path, state_dict=state, safe_serialization=True, max_shard_size="4GB"
    )
    cfg = read(path / "config.json")
    cfg["architectures"] = ["Qwen3ForCausalLM"]
    write(path / "config.json", cfg)
    tok.chat_template = QWEN_TEMPLATE
    tok.save_pretrained(path)
    write(path / "ready.json", {})


def export_lora(lora, index, path, cid):
    import torch
    from safetensors.torch import save_file

    if (path / "ready.json").exists():
        return
    tensors = {}
    modules = {
        "attention": {
            "q": "self_attn.q_proj",
            "k": "self_attn.k_proj",
            "v": "self_attn.v_proj",
            "o": "self_attn.o_proj",
        },
        "mlp": {"gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"},
    }
    for layer, parts in lora.items():
        for family, names in modules.items():
            for short, target in names.items():
                item = parts[family][short]
                assert item.get("C") is None
                for side in ["A", "B"]:
                    # SHINE computes x @ A @ B; PEFT stores A = [rank, in], B = [out, rank].
                    value = item[side][index].T.contiguous()
                    assert torch.isfinite(value).all()
                    tensors[
                        f"base_model.model.model.layers.{layer}.{target}.lora_{side}.weight"
                    ] = value
    temp = path.with_name(path.name + ".tmp")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    save_file(tensors, str(temp / "adapter_model.safetensors"))
    # the scale is already inside SHINE's A / B, so alpha / r must be 1
    write(
        temp / "adapter_config.json",
        {
            "base_model_name_or_path": str(RUN / "vllm_base"),
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": 8,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "bias": "none",
            "inference_mode": True,
            "fan_in_fan_out": False,
            "use_rslora": False,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
    )
    write(temp / "ready.json", {"cid": cid})
    temp.rename(path)


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--block", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    a = p.parse_args()
    cache = RUN / "adapters" / a.block
    groups = [
        g
        for g in block_groups(a.block, a.shard, a.nshard)
        if not (cache / g["cid"] / "ready.json").exists()
    ]
    net, metalora, tok = load_model(torch.bfloat16)
    export_base(net, tok)
    groups.sort(key=lambda g: (len(g["input_ids"]), g["cid"]))

    def process(batch):
        start = time.perf_counter()
        oom = False
        try:
            loras = make_loras(net, metalora, tok, batch)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            oom = True
        if oom:  # halve the batch
            gc.collect()
            torch.cuda.empty_cache()
            mid = len(batch) // 2
            process(batch[:mid])
            process(batch[mid:])
            return
        cpu = map_tensors(loras, lambda t: t.detach().cpu())
        del loras
        for i, g in enumerate(batch):
            export_lora(cpu, i, cache / g["cid"], g["cid"])
        print("exported", len(batch), "seconds", round(time.perf_counter() - start, 2), flush=True)

    for offset in range(0, len(groups), a.batch_size):
        process(groups[offset : offset + a.batch_size])


if __name__ == "__main__":
    main()
