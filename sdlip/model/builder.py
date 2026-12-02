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
import json
import warnings
import shutil

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig, AutoProcessor
from transformers.utils import is_torch_npu_available
import torch
from sdlip.model import *
from sdlip.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from sdlip.utils import smart_tokenizer_and_embedding_resize
from sdlip.model.language_model.builder import build_language_model


def load_vision_tower_weights_from_checkpoint(model_path, vision_tower, prefix="model.vision_tower."):
    """Load vision tower weights stored in a full-model checkpoint.

    The vision tower is delay-loaded, so `from_pretrained` skips its weights
    (they show up as "not used"). Load them explicitly from the checkpoint
    shards so fine-tuned towers are actually used at eval time.
    """
    from safetensors import safe_open

    index_file = os.path.join(model_path, "model.safetensors.index.json")
    single_file = os.path.join(model_path, "model.safetensors")
    if os.path.exists(index_file):
        with open(index_file) as f:
            weight_map = json.load(f)["weight_map"]
        shard_files = sorted({weight_map[k] for k in weight_map if k.startswith(prefix)})
    elif os.path.exists(single_file):
        shard_files = ["model.safetensors"]
    else:
        return

    vt_weights = {}
    for shard_file in shard_files:
        with safe_open(os.path.join(model_path, shard_file), framework="pt") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    vt_weights[k[len(prefix):]] = f.get_tensor(k)

    if not vt_weights:
        return

    msg = vision_tower.load_state_dict(vt_weights, strict=False)
    print(f"Loaded {len(vt_weights)} vision tower weights from {model_path}.")
    if msg.missing_keys:
        print(f"Missing keys when loading vision tower: {msg.missing_keys}")
    if msg.unexpected_keys:
        print(f"Unexpected keys when loading vision tower: {msg.unexpected_keys}")


def load_pretrained_model(
        model_path, model_base, model_name,
        load_8bit=False, load_4bit=False, device_map="auto",
        device="cuda", use_flash_attn=False, config=None,
        torch_dtype=torch.bfloat16,
        **kwargs):
    assert config is not None

    model_args = config.model_args

    kwargs = {"device_map": device_map, **kwargs}

    if isinstance(device, str) and device != "cuda":
        kwargs['device_map'] = {"": device}

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch_dtype

    if use_flash_attn:
        kwargs['attn_implementation'] = 'flash_attention_2' if not is_torch_npu_available() else 'sdpa'

    if 'slip' in model_name.lower():
        if model_base is not None:
            # this may be mm projector only
            print('Loading SdLIP from base model...')
            if 'mpt' in model_name.lower():
                if not os.path.isfile(os.path.join(model_path, 'configuration_mpt.py')):
                    shutil.copyfile(os.path.join(model_base, 'configuration_mpt.py'),
                                    os.path.join(model_path, 'configuration_mpt.py'))
                tokenizer_args = dict(use_fast=True)
                config_args = dict(trust_remote_code=True)
            else:
                tokenizer_args = dict(use_fast=False)
                config_args = dict(model_path)

            tokenizer = AutoTokenizer.from_pretrained(model_base, **tokenizer_args)
            cfg_pretrained = AutoConfig.from_pretrained(model_path, **config_args)
            kwargs = dict(low_cpu_mem_usage=True, config=cfg_pretrained, )
            model_args.language_model.update(pretrained_model_name_or_path=model_base,
                                             from_pretrained=True,
                                             from_scratch=False)
            model = build_language_model(model_args.language_model, **kwargs)

            mm_projector_weights = torch.load(os.path.join(model_path, 'mm_projector.bin'), map_location='cpu')
            mm_projector_weights = {k: v.to() for k, v in mm_projector_weights.items()}
            model.load_state_dict(mm_projector_weights, strict=False)

            if os.path.exists(os.path.join(model_path, 'trainables.bin')):
                trainables_weights = torch.load(os.path.join(model_path, 'trainables.bin'), map_location='cpu')
                trainables_weights = {k: v.to(torch_dtype) for k, v in trainables_weights.items()}
                msg = model.load_state_dict(trainables_weights, strict=False)
                print(msg)
        else:
            if 'mpt' in model_name.lower():
                tokenizer_args = dict(use_fast=False)
            elif 'mistral' in model_name.lower():
                tokenizer_args = dict()
            elif 'qwen2' in model_name.lower() or 'qwen-2' in model_name.lower():
                tokenizer_args = dict(padding_side="right",
                                      use_fast=True,)
            else:
                tokenizer_args = dict(use_fast=False)

            tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_args)
            cfg_pretrained = AutoConfig.from_pretrained(model_path)

            model_args.language_model.update(pretrained_model_name_or_path=model_path,
                                             from_pretrained=True,
                                             from_scratch=False)

            model = build_language_model(model_args.language_model,
                                         low_cpu_mem_usage=True,
                                         config=cfg_pretrained,
                                         **kwargs)
    else:
        # Load language model
        if model_base is not None:
            # PEFT model
            from peft import PeftModel
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, **kwargs)
            print(f"Loading LoRA weights from {model_path}")
            model = PeftModel.from_pretrained(model, model_path)
            print(f"Merging weights")
            model = model.merge_and_unload()
            print('Convert to FP16...')
            model.to(torch_dtype)
        else:
            tokenizer_args = dict(use_fast=False)
            model_from_pretrained_args = kwargs
            model_from_pretrained_args.update(low_cpu_mem_usage=True)

            if 'mpt' in model_name.lower():
                tokenizer_args.update(use_fast=True)
                model_from_pretrained_args.update(trust_remote_code=True)
            elif 'mistral' in model_name.lower():
                tokenizer_args = dict()
            elif 'qwen2' in model_name.lower() or 'qwen-2' in model_name.lower():
                tokenizer_args = dict(padding_side="right",
                                      use_fast=True, )
            else:
                tokenizer_args = dict(use_fast=False)

            tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_args)
            model = AutoModelForCausalLM.from_pretrained(model_path, **model_from_pretrained_args)

    image_processor = None

    if model.get_vision_tower() is not None:
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        if not vision_tower.is_loaded:
            # Load without device_map so sub-towers are not scattered across
            # GPUs; they are moved next to the language model below.
            vision_tower.load_model()
            load_vision_tower_weights_from_checkpoint(model_path, vision_tower)
        if device_map != 'auto':
            vision_tower.to(device=device_map, dtype=torch_dtype)
        else:
            vision_tower.to(device=model.device, dtype=torch_dtype)
        image_processor = vision_tower.image_processor

    if image_processor is None:
        image_processor = AutoProcessor.from_pretrained(model_args.language_model.pretrained_model_name_or_path).image_processor

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    elif hasattr(model.config, "tokenizer_model_max_length"):
        context_len = model.config.tokenizer_model_max_length
    else:
        print("'max_sequence_length' is not set. Default using 2048.")
        context_len = 2048

    return tokenizer, model, image_processor, context_len

