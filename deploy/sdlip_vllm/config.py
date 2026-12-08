"""Lightweight SdLIPQwen3 config for vLLM (mirrors sdlip's sdlip_qwen3.py).

Only carries what the vLLM engine needs: the special token ids, mrope
normalization (vLLM's `uses_mrope` reads `rope_parameters`, while the saved
checkpoint stores `mrope_section` under `rope_scaling`) and a minimal
`vision_config` namespace (`spatial_merge_size = 1`) used by the inherited
Qwen3VL mrope position logic.
"""

from transformers import PretrainedConfig, Qwen3Config


class SdLIPQwen3Config(Qwen3Config):
    model_type = "sdlip_qwen3"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.image_token_id = 151655
        self.video_token_id = 151656
        self.composer_token_id = 151648  # <|box_start|>
        self.vision_start_token_id = 151652
        self.vision_end_token_id = 151653

        # The HF model's `get_rope_index` detects images by looking for
        # `<|image_pad|>` right after `<|vision_start|>`. Our prompts put the
        # composer `<|box_start|>` tokens there instead, so image detection
        # silently fails and HF falls back to plain 1D arange positions for
        # the whole sequence (mrope delta = 0), both in training and in eval.
        # To reproduce that behavior, strip the mrope keys so vLLM also uses
        # standard 1D RoPE positions instead of grid mrope positions.
        rope_params = getattr(self, "rope_parameters", None) or getattr(
            self, "rope_scaling", None
        )
        if rope_params:
            cleaned = {
                k: v
                for k, v in rope_params.items()
                if k not in ("mrope_section", "mrope_interleaved")
            }
            self.rope_parameters = cleaned
            self.rope_scaling = cleaned

        if not hasattr(self, "vision_config") or self.vision_config is None:
            # must stay JSON-serializable (vLLM dumps the hf config)
            self.vision_config = PretrainedConfig(spatial_merge_size=1)
