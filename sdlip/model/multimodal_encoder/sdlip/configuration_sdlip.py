from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig


class SdLIPConfig(DINOv3ViTConfig):
    """DINOv3 ViT config + learnable composer tokens (sdlip).
    """

    model_type = "sdlip"

    def __init__(self, num_composer_tokens: int = 32, **kwargs):
        super().__init__(**kwargs)
        self.num_composer_tokens = num_composer_tokens


__all__ = ["SdLIPConfig"]
