"""vLLM plugin for SdLIP models (SdLIPQwen3 arch, composer tokens).

Usage:
    import sdlip_vllm
    sdlip_vllm.register()
    from vllm import LLM
    llm = LLM(model=<checkpoint>, ...)
"""

_registered = False


def register():
    global _registered
    if _registered:
        return
    from transformers import AutoConfig
    from .config import SdLIPQwen3Config

    AutoConfig.register("sdlip_qwen3", SdLIPQwen3Config, exist_ok=True)

    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "SdLIPQwen3ForCausalLM", "sdlip_vllm.model:SdLIPQwen3ForCausalLM"
    )
    _registered = True
