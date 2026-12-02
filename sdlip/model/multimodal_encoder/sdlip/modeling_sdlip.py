from typing import Optional

import torch
from torch import nn

from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.dinov3_vit.modeling_dinov3_vit import (
    DINOv3ViTEmbeddings,
    DINOv3ViTLayer,
    DINOv3ViTModel,
    DINOv3ViTPreTrainedModel,
    DINOv3ViTRopePositionEmbedding,
)
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring
from transformers.utils.generic import check_model_inputs

from .configuration_sdlip import SdLIPConfig


class SdLIPEmbeddings(DINOv3ViTEmbeddings):
    """Stock DINOv3 embeddings with `num_composer_tokens` learnable tokens
    prepended to the sequence ([composer, cls, register, patches]).

    The composer tokens live in the prefix region, so the RoPE application
    (which only rotates the trailing patch tokens) leaves them untouched,
    and full bidirectional attention lets them read the whole image through
    the shared backbone weights.
    """

    def __init__(self, config: SdLIPConfig):
        super().__init__(config)
        self.composer_tokens = nn.Parameter(
            torch.empty(1, config.num_composer_tokens, config.hidden_size)
        )

    def forward(self, pixel_values: torch.Tensor, bool_masked_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        embeddings = super().forward(pixel_values, bool_masked_pos)
        composer_tokens = self.composer_tokens.expand(embeddings.shape[0], -1, -1)
        return torch.cat([composer_tokens, embeddings], dim=1)


@auto_docstring
class SdLIPModel(DINOv3ViTModel):
    config: SdLIPConfig

    def __init__(self, config: SdLIPConfig):
        DINOv3ViTPreTrainedModel.__init__(self, config)
        self.config = config
        self.num_composer_tokens = config.num_composer_tokens
        self.num_patches = (config.image_size // config.patch_size) ** 2

        self.embeddings = SdLIPEmbeddings(config)
        self.rope_embeddings = DINOv3ViTRopePositionEmbedding(config)
        self.layer = nn.ModuleList([DINOv3ViTLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def _init_weights(self, module) -> None:
        super()._init_weights(module)
        if isinstance(module, SdLIPEmbeddings) and module.config.num_composer_tokens > 0:
            module.composer_tokens.data = nn.init.trunc_normal_(
                module.composer_tokens.data.to(torch.float32),
                mean=0.0,
                std=self.config.initializer_range,
            ).to(module.composer_tokens.dtype)

    def init_composer_tokens_from_cls(self):
        print('Init composer tokens from cls token.')
        cls_token = self.embeddings.cls_token
        self.embeddings.composer_tokens.data = cls_token.repeat(
            1, self.num_composer_tokens, 1).to(self.embeddings.composer_tokens.dtype)

    def freeze(self):
        for name, param in self.named_parameters():
            if 'composer_tokens' not in name:
                param.requires_grad = False

    @check_model_inputs(tie_last_hidden_states=False)
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.Tensor,
        bool_masked_pos: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        pixel_values = pixel_values.to(self.embeddings.patch_embeddings.weight.dtype)
        hidden_states = self.embeddings(pixel_values, bool_masked_pos=bool_masked_pos)
        position_embeddings = self.rope_embeddings(pixel_values)

        for layer_module in self.layer:
            hidden_states = layer_module(
                hidden_states,
                attention_mask=None,
                position_embeddings=position_embeddings,
            )

        normed_output = self.norm(hidden_states)

        # Derive the patch count from the actual input size, not the config:
        # with dynamic resolution the grid is not necessarily
        # (image_size // patch_size) ** 2.
        num_patches = (pixel_values.shape[2] // self.config.patch_size) * \
            (pixel_values.shape[3] // self.config.patch_size)
        sequence_output_composer = normed_output[:, :self.num_composer_tokens]
        sequence_output_spa = normed_output[:, -num_patches:]
        sequence_output = torch.cat([sequence_output_composer, sequence_output_spa], dim=1)

        # The cls token sits right after the composer tokens in the full sequence
        pooled_output = normed_output[:, self.num_composer_tokens, :]

        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
        )


__all__ = ["SdLIPModel"]
