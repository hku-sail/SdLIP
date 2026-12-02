from functools import partial
from typing import List, Optional

import torch
from torch import nn

from flash_attn import flash_attn_varlen_func
from transformers.models.dinov3_vit.modeling_dinov3_vit import rotate_half

from ..sdlip.configuration_sdlip import SdLIPConfig
from ..sdlip.modeling_sdlip import SdLIPModel


class SdLIPPackedModel(SdLIPModel):
    """SdLIP with a packed multi-image forward.

    `SdLIPModel.forward` takes a single `[B, 3, H, W]` tensor, so dynamic
    resolution (per-image sizes) forced the vision tower to loop over images,
    calling the backbone N times per step. Under ZeRO-2 + reentrant gradient
    checkpointing that makes each backbone parameter's gradient reduce hook
    fire once per image and DeepSpeed aborts with "The parameter N has
    already been reduced".

    `forward_packed` instead encodes a whole list of variable-size images in
    ONE backbone pass: patch embeddings are computed per image (cheap conv),
    the token sequences are concatenated into one packed sequence, RoPE is
    applied per image patch grid (identity rotation on cls / register /
    composer tokens, exactly like the stock `apply_rotary_pos_emb` which
    only rotates the trailing patch tokens), and attention runs with
    `flash_attn_varlen_func` so images never attend across segment
    boundaries. Every backbone parameter is therefore used exactly once per
    step, and the output is numerically identical to looping the stock
    forward per image.
    """

    config: SdLIPConfig

    def _embed_and_rope(self, image: torch.Tensor):
        """Per-image embeddings and patch RoPE for one [3, H, W] image."""
        pixel_values = image.unsqueeze(0)
        embeddings = self.embeddings(pixel_values)  # [1, T_i, D]
        cos, sin = self.rope_embeddings(pixel_values)  # [P_i, head_dim] each
        return embeddings, cos, sin

    def _packed_attention(self, attention, hidden_states, cos, sin,
                          cu_seqlens, max_seqlen):
        """Varlen self-attention over the packed [1, total_tokens, D]
        sequence, reusing the stock DINOv3ViTAttention projections."""
        batch_size, total_tokens, _ = hidden_states.size()
        query_states = attention.q_proj(hidden_states)
        key_states = attention.k_proj(hidden_states)
        value_states = attention.v_proj(hidden_states)

        query_states = query_states.view(batch_size, total_tokens, attention.num_heads, attention.head_dim)
        key_states = key_states.view(batch_size, total_tokens, attention.num_heads, attention.head_dim)
        value_states = value_states.view(batch_size, total_tokens, attention.num_heads, attention.head_dim)

        # Packed RoPE: cos/sin cover the full packed sequence; prefix tokens
        # (composer / cls / register) carry an identity rotation.
        query_states = (query_states * cos) + (rotate_half(query_states) * sin)
        key_states = (key_states * cos) + (rotate_half(key_states) * sin)

        if hidden_states.dtype in (torch.float16, torch.bfloat16):
            attn_output = flash_attn_varlen_func(
                query_states.squeeze(0),
                key_states.squeeze(0),
                value_states.squeeze(0),
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                dropout_p=0.0 if not self.training else attention.dropout,
                softmax_scale=attention.scaling,
                causal=False,
            )
        else:
            # fp32 fallback (numerical verification, CPU): block-diagonal
            # mask restricting attention to each image segment.
            boundaries = cu_seqlens.tolist()
            attn_mask = torch.zeros(total_tokens, total_tokens, dtype=torch.bool,
                                    device=hidden_states.device)
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                attn_mask[start:end, start:end] = True
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                query_states.transpose(1, 2), key_states.transpose(1, 2),
                value_states.transpose(1, 2),
                attn_mask=attn_mask,
                dropout_p=0.0 if not self.training else attention.dropout,
                scale=attention.scaling,
            ).transpose(1, 2)

        attn_output = attn_output.reshape(batch_size, total_tokens, -1).contiguous()
        return attention.o_proj(attn_output)

    def _packed_layer_forward(self, layer_module, hidden_states, cos, sin,
                              cu_seqlens, max_seqlen):
        """Mirror of DINOv3ViTLayer.forward on packed sequences."""
        residual = hidden_states
        hidden_states = layer_module.norm1(hidden_states)
        hidden_states = self._packed_attention(
            layer_module.attention, hidden_states, cos, sin, cu_seqlens, max_seqlen)
        hidden_states = layer_module.layer_scale1(hidden_states)
        hidden_states = layer_module.drop_path(hidden_states) + residual

        residual = hidden_states
        hidden_states = layer_module.norm2(hidden_states)
        hidden_states = layer_module.mlp(hidden_states)
        hidden_states = layer_module.layer_scale2(hidden_states)
        hidden_states = layer_module.drop_path(hidden_states) + residual

        return hidden_states

    def forward_packed(self, pixel_values: List[torch.Tensor]) -> List[torch.Tensor]:
        """Encode a list of [3, H_i, W_i] images in one backbone pass.

        Returns a list of per-image feature tensors of shape
        `[num_composer_tokens + num_patches_i, hidden_size]` (cls and
        register tokens dropped), matching the per-image slices of the stock
        `SdLIPModel.forward` output.
        """
        num_composer = self.num_composer_tokens
        num_prefix = num_composer + 1 + self.config.num_register_tokens

        embeddings_list, cos_list, sin_list = [], [], []
        segment_lengths, patch_counts = [], []
        for image in pixel_values:
            embeddings, cos, sin = self._embed_and_rope(image)
            num_patches = cos.shape[0]
            embeddings_list.append(embeddings)
            cos_list.append(cos)
            sin_list.append(sin)
            segment_lengths.append(embeddings.shape[1])
            patch_counts.append(num_patches)

        hidden_states = torch.cat(embeddings_list, dim=1)
        total_tokens = hidden_states.shape[1]

        # Identity rotation (cos=1, sin=0) on prefix tokens; per-image RoPE on
        # the trailing patch tokens of each segment.
        cos_full = torch.ones(total_tokens, cos_list[0].shape[1],
                              dtype=cos_list[0].dtype, device=hidden_states.device)
        sin_full = torch.zeros_like(cos_full)
        offset = 0
        for cos, sin, seg_len, num_patches in zip(cos_list, sin_list, segment_lengths, patch_counts):
            patch_start = offset + seg_len - num_patches
            cos_full[patch_start:offset + seg_len] = cos
            sin_full[patch_start:offset + seg_len] = sin
            offset += seg_len
        # [1, total_tokens, 1, head_dim] to broadcast over batch and heads.
        cos_full = cos_full.unsqueeze(0).unsqueeze(2)
        sin_full = sin_full.unsqueeze(0).unsqueeze(2)

        cu_seqlens = torch.tensor([0] + list(torch.tensor(segment_lengths).cumsum(0).tolist()),
                                  dtype=torch.int32, device=hidden_states.device)
        max_seqlen = max(segment_lengths)

        gradient_checkpointing = getattr(self, 'gradient_checkpointing', False) and self.training
        checkpoint_func = getattr(self, '_gradient_checkpointing_func', None)
        if checkpoint_func is None:
            checkpoint_func = partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)

        for layer_module in self.layer:
            if gradient_checkpointing:
                hidden_states = checkpoint_func(
                    self._packed_layer_forward, layer_module, hidden_states,
                    cos_full, sin_full, cu_seqlens, max_seqlen)
            else:
                hidden_states = self._packed_layer_forward(
                    layer_module, hidden_states, cos_full, sin_full, cu_seqlens, max_seqlen)

        normed_output = self.norm(hidden_states)

        features = []
        offset = 0
        for seg_len, num_patches in zip(segment_lengths, patch_counts):
            segment = normed_output[0, offset:offset + seg_len]
            # [num_composer_tokens, D] + [num_patches_i, D]
            features.append(torch.cat([segment[:num_composer], segment[-num_patches:]], dim=0))
            offset += seg_len
        return features


__all__ = ["SdLIPPackedModel"]
