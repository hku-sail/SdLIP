"""vLLM implementation of SdLIPQwen3ForCausalLM (SdLIP family).

The mm contract matches the HF model in sdlip/model/language_model/sdlip_qwen3.py:

- each image is encoded independently (fixed 256px DINOv3 preprocessing);
- per image the tower returns [composer_tokens, patch_tokens], the projector
  maps them to the LLM hidden size;
- in the prompt, an image block is
  `<|vision_start|>` + `<|box_start|>`*num_composer + `<|image_pad|>`*num_patches
  + `<|vision_end|>`, and the projected embeddings are scattered onto the
  placeholder positions in order (composer first, then spatial) — identical
  to the HF masked_scatter path;
- mrope positions treat the composer + vision_start/end tokens as text and
  only the `<|image_pad|>` region gets 2D grid positions, same as the HF
  `get_rope_index`.
"""

import importlib
import json
import os
import sys
import types
from collections.abc import Mapping
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn

from transformers import BatchFeature
from transformers.image_utils import ImageInput  # noqa: F401  (typing only)

from vllm.model_executor.models.qwen3_vl import (
    Qwen3LLMForCausalLM,
    Qwen3VLForConditionalGeneration,
)
from vllm.config.multimodal import BaseDummyOptions
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalDataDict, MultiModalFieldConfig
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import (
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
)
from vllm.multimodal.profiling import BaseDummyInputsBuilder


# ---------------------------------------------------------------------------
# Vision tower loading (the SdLIP modules live in the opensource `sdlip`
# package; load the two files directly without executing the package
# __init__ chain, which pulls training deps).
# ---------------------------------------------------------------------------

def _sdlip_tower_pkg_dir() -> str:
    import sdlip  # opensource package on PYTHONPATH (or pip-installed)
    return os.path.join(
        os.path.dirname(sdlip.__file__), "model", "multimodal_encoder", "sdlip"
    )


def _import_sdlip_tower():
    pkg_dir = _sdlip_tower_pkg_dir()
    pkg_name = "sdlip_vllm._sdlip_src"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [pkg_dir]
        sys.modules[pkg_name] = pkg
    cfg_mod = importlib.import_module(f"{pkg_name}.configuration_sdlip")
    model_mod = importlib.import_module(f"{pkg_name}.modeling_sdlip")
    return cfg_mod.SdLIPConfig, model_mod.SdLIPModel


def _tower_path(hf_config) -> str:
    """Resolve the vision tower location from the checkpoint config.

    Accepts an absolute path, a path relative to SDLIP_ROOT (legacy
    checkpoints) or to the cwd, and an HF hub repo id (e.g.
    `almoonysl/SdLIP-300M-256px-pretrain`).
    """
    mm_tower = hf_config.mm_vision_tower
    path = (
        mm_tower.get("pretrained_model_name_or_path")
        if isinstance(mm_tower, dict)
        else mm_tower.pretrained_model_name_or_path
    )
    if os.path.isabs(path):
        return path
    sdlip_root = os.environ.get("SDLIP_ROOT")
    if sdlip_root:
        cand = os.path.join(sdlip_root, path)
        if os.path.isdir(cand):
            return cand
    return path  # relative to cwd or an HF hub repo id


def _tower_config_dict(hf_config) -> dict:
    path = _tower_path(hf_config)
    if os.path.isdir(path):
        with open(os.path.join(path, "config.json")) as f:
            return json.load(f)
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(path, "config.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Multimodal processing
# ---------------------------------------------------------------------------

class SdLIPQwen3ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config()

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        return {"image": self.get_num_composer_tokens() + self.get_num_patches()}

    # -- sdlip-specific helpers ----------------------------------------------

    def get_tower_config(self) -> dict:
        if not hasattr(self, "_tower_cfg"):
            self._tower_cfg = _tower_config_dict(self.get_hf_config())
        return self._tower_cfg

    def get_num_composer_tokens(self) -> int:
        return int(self.get_tower_config().get("num_composer_tokens", 0))

    def get_num_patches(self) -> int:
        cfg = self.get_tower_config()
        return (cfg["image_size"] // cfg["patch_size"]) ** 2

    def get_patch_size(self) -> int:
        return int(self.get_tower_config()["patch_size"])

    def get_image_size(self) -> int:
        return int(self.get_tower_config()["image_size"])

    def get_image_processor(self):
        if not hasattr(self, "_image_processor"):
            from transformers import DINOv3ViTImageProcessorFast

            self._image_processor = DINOv3ViTImageProcessorFast.from_pretrained(
                _tower_path(self.get_hf_config())
            )
        return self._image_processor


class SdLIPQwen3DummyInputsBuilder(BaseDummyInputsBuilder[SdLIPQwen3ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        return "<|vision_start|><|image_pad|><|vision_end|>" * num_images

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        num_images = mm_counts.get("image", 0)
        image_overrides = mm_options.get("image") if mm_options else None
        size = self.info.get_image_size()
        return {
            "image": self._get_dummy_images(
                width=size,
                height=size,
                num_images=num_images,
                overrides=image_overrides,
            )
        }


class SdLIPQwen3MultiModalProcessor(BaseMultiModalProcessor[SdLIPQwen3ProcessingInfo]):
    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        tokenizer = self.info.get_tokenizer()
        text_out = tokenizer(prompt, return_tensors="pt", **tok_kwargs)

        images = mm_data.get("images", [])
        if images:
            image_processor = self.info.get_image_processor()
            pixel_values = image_processor(
                images=list(images), return_tensors="pt"
            )["pixel_values"]
            n, _, h, w = pixel_values.shape
            patch = self.info.get_patch_size()
            grid = torch.tensor([[1, h // patch, w // patch]] * n, dtype=torch.long)
        else:
            pixel_values = None
            grid = None

        out = dict(input_ids=text_out["input_ids"])
        if pixel_values is not None:
            out["pixel_values"] = pixel_values
            out["image_grid_thw"] = grid
        return BatchFeature(out)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(
            pixel_values=MultiModalFieldConfig.batched("image"),
            image_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs,
    ) -> Sequence[PromptReplacement]:
        hf_config = self.info.get_hf_config()
        num_composer = self.info.get_num_composer_tokens()

        def get_image_replacement(item_idx: int):
            out_item = out_mm_kwargs["image"][item_idx]
            grid_thw = out_item["image_grid_thw"].data
            num_patches = int(grid_thw.prod())
            # composer tokens come first, exactly like the HF prompt.
            return [hf_config.composer_token_id] * num_composer + [
                hf_config.image_token_id
            ] * num_patches

        return [
            PromptReplacement(
                modality="image",
                target="<|image_pad|>",
                replacement=get_image_replacement,
            )
        ]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@MULTIMODAL_REGISTRY.register_processor(
    SdLIPQwen3MultiModalProcessor,
    info=SdLIPQwen3ProcessingInfo,
    dummy_inputs=SdLIPQwen3DummyInputsBuilder,
)
class SdLIPQwen3ForCausalLM(Qwen3VLForConditionalGeneration):
    # no deepstack / EVS / video-pruning on this architecture
    supports_encoder_tp_data = True

    def __init__(self, *, vllm_config, prefix: str = "model"):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        # vLLM's Qwen3LLM* classes expect a composite Qwen3VL config with a
        # `text_config` section; ours is a flat Qwen3 config. Hand them a
        # (deep) copy of itself — no circular reference, stays serializable.
        if not hasattr(config, "text_config"):
            import copy

            config.text_config = copy.deepcopy(config)
        self.config = config
        self.multimodal_config = vllm_config.model_config.multimodal_config
        self.use_data_parallel = (
            self.multimodal_config.mm_encoder_tp_mode == "data"
        )
        self.video_pruning_rate = None
        self.is_multimodal_pruning_enabled = False
        self.use_deepstack = False
        self.deepstack_input_embeds = None
        self.deepstack_num_level = 0

        self.language_model = Qwen3LLMForCausalLM(
            vllm_config=vllm_config, prefix=f"{prefix}.language_model"
        )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

        # SdLIP vision tower + MLP projector.
        SdLIPConfig, SdLIPModel = _import_sdlip_tower()
        self.vision_tower = SdLIPModel(
            SdLIPConfig.from_pretrained(_tower_path(config))
        )
        self.num_composer_tokens = self.vision_tower.config.num_composer_tokens
        if os.environ.get("SDLIP_COMPILE_TOWER") == "1":
            # Fixed 256px inputs -> static shapes, compilable for a real
            # speedup of the HF tower (which vLLM does not compile itself).
            self.vision_tower = torch.compile(self.vision_tower, dynamic=False)
        self.mm_projector = nn.Sequential(
            nn.Linear(config.mm_hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        self.zero_composer_tokens = getattr(config, "zero_composer_tokens", False)

    # -- weights --------------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        tower_sd, projector_sd = {}, {}
        text_weights = []
        for name, w in weights:
            if name.startswith("model.vision_tower.vision_tower."):
                tower_sd[name[len("model.vision_tower.vision_tower."):]] = w
            elif name.startswith("model.mm_projector."):
                projector_sd[name[len("model.mm_projector."):]] = w
            elif name.startswith("model.rotary_emb."):
                continue  # non-persistent rope buffers
            elif name.startswith("model."):
                text_weights.append(("language_model.model." + name[6:], w))
            elif name.startswith("lm_head."):
                text_weights.append(("language_model." + name, w))
            # anything else (e.g. image_newline) is not used here

        missing, unexpected = self.vision_tower.load_state_dict(
            tower_sd, strict=False
        )
        unexpected = [k for k in unexpected if "inv_freq" not in k]
        assert not unexpected, f"unexpected tower keys: {unexpected[:5]}"
        missing = [k for k in missing if "inv_freq" not in k]
        assert not missing, f"missing tower keys: {missing[:5]}"
        self.mm_projector.load_state_dict(projector_sd, strict=True)

        from vllm.model_executor.models.utils import AutoWeightsLoader

        loader = AutoWeightsLoader(self)
        loaded = set(loader.load_weights(text_weights))
        # The default loader cross-checks every named parameter against the
        # returned set; register the manually loaded tower/projector params.
        loaded.update(
            "vision_tower." + n for n, _ in self.vision_tower.named_parameters()
        )
        loaded.update(
            "mm_projector." + n for n, _ in self.mm_projector.named_parameters()
        )
        return loaded

    # -- multimodal encoding ---------------------------------------------------

    def embed_multimodal(self, **kwargs):
        pixel_values = kwargs.get("pixel_values", None)
        if pixel_values is None:
            return None
        pixel_values = pixel_values.to(
            device=self.vision_tower.device, dtype=self.vision_tower.dtype
        )
        if self.use_data_parallel:
            # mm_encoder_tp_mode="data": shard the images across TP ranks
            # (e.g. 32 frames -> 4 per rank at TP=8) and all-gather the
            # per-image embeddings back, instead of every rank encoding all
            # images redundantly.
            embeds = self._encode_dp_sharded(pixel_values)
        else:
            embeds = self._encode(pixel_values)
        # one tensor per image; vLLM scatters them onto the placeholder
        # positions in order (composer + spatial), matching the HF model.
        return list(embeds)

    def _encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        import os
        import time

        prof = os.environ.get("SDLIP_PROFILE") == "1"
        t0 = time.time()
        feats = self.vision_tower(pixel_values)
        if prof:
            torch.cuda.synchronize()
            print(f"[profile] tower fwd: {time.time() - t0:.3f}s n={pixel_values.shape[0]}", flush=True)
        embeds = feats.last_hidden_state  # [N, num_composer + num_patches, mm_hidden]
        proj_dtype = self.mm_projector[0].weight.dtype
        embeds = self.mm_projector(embeds.to(proj_dtype))
        if self.zero_composer_tokens:
            embeds = embeds.clone()
            embeds[:, : self.num_composer_tokens] = 0
        return embeds

    def _encode_dp_sharded(self, pixel_values: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from vllm.distributed.communication_op import (
            tensor_model_parallel_all_gather,
        )

        rank = get_tensor_model_parallel_rank()
        world = get_tensor_model_parallel_world_size()
        n = pixel_values.shape[0]
        counts = [len(range(r, n, world)) for r in range(world)]

        local = pixel_values[rank::world]
        if local.shape[0] > 0:
            local_embeds = self._encode(local)
        else:
            local_embeds = pixel_values.new_zeros(
                (0, self.num_composer_tokens + self.vision_tower.num_patches,
                 self.config.hidden_size)
            )
        # NCCL all_gather requires identical shapes on every rank. Pad each
        # rank to the max per-rank image count (handles N % world != 0 and
        # ranks with zero images, e.g. a single-image request at TP=8).
        max_count = max(counts)
        if local_embeds.shape[0] < max_count:
            pad = local_embeds.new_zeros(
                (max_count - local_embeds.shape[0], *local_embeds.shape[1:])
            )
            local_embeds = torch.cat([local_embeds, pad], dim=0)
        gathered = tensor_model_parallel_all_gather(local_embeds, dim=0)
        # gathered is rank-major ([rank0 imgs, rank1 imgs, ...]); drop the
        # padding and restore the original interleaved image order.
        out = gathered.new_empty((n, *gathered.shape[1:]))
        for r, part in enumerate(gathered.split(max_count, dim=0)):
            out[r::world] = part[: counts[r]]
        return out

    def get_num_mm_encoder_tokens(self, num_image_tokens: int) -> int:
        return num_image_tokens  # spatial_merge_size = 1

    def get_num_mm_connector_tokens(self, num_vision_tokens: int) -> int:
        return num_vision_tokens

    def get_mm_mapping(self):
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["mm_projector"],
            tower_model="vision_tower.",
        )
