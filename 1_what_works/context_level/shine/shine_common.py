"""Configuration and small helpers for the SHINE runs."""

import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SHINE = Path(os.environ.get("SHINE_REPO", "SHINE"))
sys.path.insert(0, str(SHINE))
BASE = SHINE / "models/Qwen3-8B"
CKPT = Path(
    os.environ.get(
        "SHINE_CKPT",
        str(
            SHINE
            / "checkpoints/8gpu_8lora_128metalora_lr5e-5_grouppretrain_1150/train/checkpoint-epoch-1"
        ),
    )
)
RUN = Path(os.environ.get("SHINE_RUN", "runs/shine"))
QWEN_TEMPLATE = (
    HERE / "qwen_chat_template.jinja"
).read_text()  # Qwen3 chat template without the thinking block
DATASETS = ["squad", "squad_n", "musique"]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def result_key(row):
    return row["dataset"] + ":" + str(row["id"])


def block_groups(block, shard=0, nshard=1):
    return read(RUN / "blocks" / f"{block}.json")["groups"][shard::nshard]


def build_cfg(lora_r, metalora_r):
    """Inference configuration of the released checkpoint (rank-8 generated LoRA, rank-128 meta-LoRA, 4-layer transformer meta-network)."""
    from omegaconf import OmegaConf

    enc = {
        "d_model": 4096,
        "nhead": 32,
        "dim_feedforward": 8192,
        "dropout": 0,
        "activation": "gelu",
        "layer_norm_eps": 1e-5,
        "batch_first": True,
        "norm_first": False,
        "bias": True,
    }
    return OmegaConf.create(
        {
            "name": "eval",
            "mode": "infer",
            "run": {"seed": 42, "device": "cuda"},
            "paths": {"model_path": str(BASE)},
            "model": {
                "lora_r": lora_r,
                "metalora_r": metalora_r,
                "ift_additional_metalora_r": -1,
                "num_mem_token": 4,
                "metamodel_class_path": "LoraQwen.LoraQwen3ForCausalLM",
                "config_class_path": "LoraQwen.Qwen3Config",
                "tokenizer_from": str(BASE),
                "model_from": str(BASE),
            },
            "metanetwork": {
                "type": "transformer",
                "method": "rl",
                "transformer_cfg": {
                    "encoder_cfg": dict(enc),
                    "couple_encoder_cfg": dict(enc),
                    "layer_transformer_first": True,
                    "mean_pool_size": 1,
                    "num_layers": 4,
                    "couple_num_layers": 0,
                    "scale": 0.001,
                },
                "linear_cfg": {
                    "num_layers": 4,
                    "linear_hidden_dim": 8192,
                    "scale": 0.001,
                    "bias": False,
                },
                "linear_gate_cfg": {
                    "num_layers": 4,
                    "linear_hidden_dim": 8192,
                    "scale": 0.001,
                    "bias": False,
                },
            },
            "test": {"context_max_length": 1141},
            "hidden_size": -1,
            "num_layers": -1,
            "num_mem_token": 4,
        }
    )
