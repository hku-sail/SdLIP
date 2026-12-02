#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import random
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_mm_projector

from sdlip.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, \
    DEFAULT_IM_END_TOKEN

from sdlip.mm_utils import get_anyres_image_grid_shape

from sdlip.model.utils import load_state_dict_maybe_zero_3
from sdlip.utils import rank0_print, local_rank

from ..utils import get_state_maybe_zero_3, dicts_equal


class SdLIPMetaModel:
    def __init__(self, config):
        super(SdLIPMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config.mm_vision_tower, delay_load=True)
            self.mm_projector = build_mm_projector(config.mm_projector,
                                                   mm_hidden_size=self.config.mm_hidden_size,
                                                   hidden_size=self.config.hidden_size)

            if 'unpad' in getattr(config, 'mm_patch_merge_type', ''):
                self.image_newline = nn.Parameter(
                    torch.empty(config.hidden_size, dtype=self.dtype)
                )

    def get_vision_tower(self):
        vision_tower = getattr(self, 'vision_tower', None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        mm_patch_merge_type = model_args.mm_patch_merge_type
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter

        # All trainables states in pretrain stage.
        pretrain_trainables = model_args.get('pretrain_trainables', None)

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args.mm_vision_tower)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
            else:
                self.vision_tower = vision_tower
        elif hasattr(self.config, 'mm_vision_tower') and \
                not dicts_equal(dict(self.config.mm_vision_tower), dict(model_args.mm_vision_tower),
                                ignore_keys=['delay_load', 'trainable']):
            if dicts_equal(dict(self.config.mm_vision_tower), dict(model_args.mm_vision_tower),
                           ignore_keys=['delay_load', 'trainable', 'tune_vit_from_layer', 'max_pixels', 'min_pixels']):
                rank0_print('Warning: Only tune_vit_from_layer is differnt. It won\'t re-init your vit!!!!!!!!!!!!!!!!')

                self.vision_tower.hparam['tune_vit_from_layer'] = model_args.mm_vision_tower['tune_vit_from_layer'] \
                    if 'tune_vit_from_layer' in model_args.mm_vision_tower else None
                if model_args.mm_vision_tower['trainable']:
                    self.vision_tower.tune()
                else:
                    self.vision_tower.freeze()
                vision_tower = self.vision_tower
            else:
                rank0_print(
                    'Warning: vit config doesn\'t match the pretrained config. Initializing again your vit!!!!!!!!!!!!!!!!')

                # model is not the same.
                if self.config.mm_vision_tower['pretrained_model_name_or_path'] == model_args.mm_vision_tower[
                    'pretrained_model_name_or_path']:
                    state_dict = get_state_maybe_zero_3(self.get_vision_tower().named_parameters())
                    del self.vision_tower
                    vision_tower = build_vision_tower(model_args.mm_vision_tower)
                    msg = load_state_dict_maybe_zero_3(vision_tower,
                                                       state_dict,
                                                       strict=False)
                    rank0_print('[Info] Messege of reloading vit\'s state dict:', msg)
                else:
                    vision_tower = build_vision_tower(model_args.mm_vision_tower)

                if fsdp is not None and len(fsdp) > 0:
                    self.vision_tower = [vision_tower]
                else:
                    self.vision_tower = vision_tower
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_tower = self.vision_tower[0]
            else:
                vision_tower = self.vision_tower
            vision_tower.load_model()

        self.config.use_mm_proj = True
        self.config.mm_vision_tower = model_args.mm_vision_tower
        self.config.mm_projector = model_args.mm_projector
        self.config.mm_patch_merge_type = mm_patch_merge_type
        self.config.mm_hidden_size = vision_tower.hidden_size

        if getattr(self, 'mm_projector', None) is None:
            self.mm_projector = build_mm_projector(model_args.mm_projector,
                                                   mm_hidden_size=self.config.mm_hidden_size,
                                                   hidden_size=self.config.hidden_size)

            if 'unpad' in mm_patch_merge_type:
                embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=torch.float32))
                self.image_newline = nn.Parameter(
                    torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std
                )
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')

            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            mm_projector_state = get_w(mm_projector_weights, 'mm_projector')
            msg = self.mm_projector.load_state_dict(mm_projector_state)
            msg_path = os.path.abspath('sdlip_load_mm_projector_state_msg.log')
            rank0_print(f'The message info of loading mm projector weights saves in {msg_path}')
            print(msg, file=open(msg_path, 'w'))
            print(f"State keys: {mm_projector_state.keys()}", file=open(msg_path, 'a'))

        if pretrain_trainables is not None:
            pretrain_trainable_weights = torch.load(pretrain_trainables, map_location='cpu')

            def get_w2(weights, keyword):
                return {k.split(keyword + '.')[1] if k.startswith(keyword) else k: v
                        for k, v in weights.items()}

            msg = load_state_dict_maybe_zero_3(self,
                                               get_w2(get_w2(pretrain_trainable_weights, 'base_model.model.model'),
                                                      'model'),
                                               strict=False)
            if msg is not None:
                assert len(msg.unexpected_keys) == 0, msg
            msg_path = os.path.abspath('sdlip_load_pretrain_trainable_state_msg.log')
            rank0_print(f'The message info of loading pretrain trainables state in {msg_path}')
            rank0_print(msg, file=open(msg_path, 'w'))
            rank0_print(f"State keys: {pretrain_trainable_weights.keys()}", file=open(msg_path, 'a'))

        self.num_composer_tokens = getattr(self.get_vision_tower(), "num_composer_tokens", 0)
        self.has_composer_tokens = self.num_composer_tokens > 0
        # When True, composer token embeddings are zeroed after the projector
        # (see `get_image_features`). Saved into config.json so eval inherits it.
        self.config.zero_composer_tokens = model_args.get('zero_composer_tokens', False)
        rank0_print(f"zero_composer_tokens: {self.config.zero_composer_tokens}")

def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of PIL image (width, height).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding:current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding:current_width - padding]

    return unpadded_tensor


class SdLIPMetaForCausalLM(ABC):
    _skip_names = ['mm_projector', 'vision_tower', 'image_newline']
    mask_hires_vision_tokens_p = 0.

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def get_mm_projector(self):
        return self.get_model().mm_projector

    def tune(self):
        for n, p in self.named_parameters():
            if not any(skip_name in n
                       for skip_name in self._skip_names):
                p.requires_grad_(True)

    def freeze(self):
        for n, p in self.named_parameters():
            if not any(skip_name in n
                       for skip_name in self._skip_names):
                p.requires_grad_(False)