"""Generate n LoRA adapters per task from a trained T2L checkpoint, one per held-out task description, and export
them as PEFT directories (adapter_config.json + adapter_model.safetensors).

usage: sample_adapters.py --ckpt CKPT/t2l_final.pt --out GEN_DIR --n 5 --pools_json ../pools.json
           --prompts_json ../task_descriptions.json --tasks gsm8k_rft math_rft ..."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t2l import TextEncoder, build_t2l
from t2l.lora_target import peft_key_prefix


def export_peft(generated, out_dir: Path, ref_cfg: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {}
    for (layer, module), (A, B) in generated.items():
        prefix = peft_key_prefix(layer, module)
        sd[f"{prefix}.lora_A.weight"] = A.detach().cpu().to(torch.float32).contiguous()
        sd[f"{prefix}.lora_B.weight"] = B.detach().cpu().to(torch.float32).contiguous()
    save_file(sd, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(ref_cfg, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--pools_json", required=True, help="pool list; adapter_config.json is copied from a pool member")
    ap.add_argument("--prompts_json", required=True, help="{task: {'train': [...], 'test': [...]}} descriptions")
    args = ap.parse_args()

    PJ = json.load(open(args.prompts_json))
    pools = {p["dataset"]: Path(p["path"]) for p in json.load(open(args.pools_json))}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    module_dims = {m: tuple(d) for m, d in ck["module_dims"].items()}
    num_layers, lora_rank = ck["num_layers"], ck["lora_rank"]
    text_enc = TextEncoder(ck.get("text_encoder", "Alibaba-NLP/gte-large-en-v1.5")).to(device)
    hypernet = build_t2l(ck["cfg"]["variant"], d_text=text_enc.d_text, num_layers=num_layers,
                         module_dims=module_dims, lora_rank=lora_rank).to(device)
    hypernet.load_state_dict(ck["model"])
    hypernet.eval()

    for task in args.tasks:
        held = PJ[task]["test"]                     # descriptions never used in training
        assert len(held) >= args.n
        # evenly spaced over the held-out block
        picks = [held[round(i * (len(held) - 1) / max(args.n - 1, 1))] for i in range(args.n)]
        ref_dir = sorted(d for d in pools[task].iterdir() if d.is_dir())[0]
        ref_cfg = json.loads((ref_dir / "adapter_config.json").read_text())
        assert ref_cfg["r"] == lora_rank and sorted(ref_cfg["target_modules"]) == sorted(module_dims)
        for i, d in enumerate(picks, 1):
            t_emb = text_enc.encode([d])[0].to(device)
            export_peft(hypernet.generate_all(t_emb), args.out / task / f"sample{i}", ref_cfg)
        print(f"  {task}: {args.n} adapters", flush=True)


if __name__ == "__main__":
    main()
