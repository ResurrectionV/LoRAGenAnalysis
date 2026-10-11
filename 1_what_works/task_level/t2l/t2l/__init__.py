"""T2L (Text-to-LoRA): hypernetwork that maps a task description to LoRA adapters
for a frozen base LLM. Re-implementation of Charakorn et al., 2025.

Public API:
    from t2l import T2LHypernet, TextEncoder, build_t2l, attach_generated_lora
"""
from .hypernet import T2LHypernet, build_t2l
from .text_encoder import TextEncoder
from .lora_target import attach_generated_lora, collect_lora_state_dict, lora_target_dims

__all__ = [
    "T2LHypernet",
    "build_t2l",
    "TextEncoder",
    "attach_generated_lora",
    "collect_lora_state_dict",
    "lora_target_dims",
]
