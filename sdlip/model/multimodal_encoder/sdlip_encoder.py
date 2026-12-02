import torch
import torch.nn.functional as F

from transformers import DINOv3ViTImageProcessorFast

from sdlip.model.multimodal_encoder.builder import VISION_TOWER, BaseModalityEncoder
from sdlip.model.multimodal_encoder.dino_encoder import DINOisionTower
from sdlip.model.multimodal_encoder.sdlip.modeling_sdlip import SdLIPModel
from sdlip.model.multimodal_encoder.sdlip.configuration_sdlip import SdLIPConfig
from sdlip.model.multimodal_projector.builder import MLPProjector


@VISION_TOWER.register_module()
class SdLIPVisionTower(BaseModalityEncoder):
    """Vision tower for SdLIP (DINOv3 backbone + prepended composer tokens,
    no MoT weights).

    The inner model returns `[composer_tokens, patch_tokens]`. `bi_attn` is
    accepted for config compatibility but is a no-op: the backbone always
    runs full bidirectional attention through the shared encoder.
    """

    IMAGEPROCSSOR_OBJ_CLS = DINOv3ViTImageProcessorFast
    VISION_MODEL_OBJ_CLS = SdLIPModel
    VISION_MODEL_CONFIG_OBJ_CLS = SdLIPConfig

    def __init__(self,
                 pretrained_model_name_or_path,
                 mm_vision_select_layer=-1,
                 mm_vision_select_feature='patch',
                 delay_load=False,
                 unfreeze_mm_vision_tower=True,
                 mask_image=False,
                 bi_attn=False,
                 **kwargs, ):
        super().__init__()
        self.is_loaded = False

        self.delay_load = delay_load
        self.mask_image = mask_image
        self.bi_attn = bi_attn

        self.model_name_or_path = pretrained_model_name_or_path
        self.select_layer = mm_vision_select_layer
        self.select_feature = mm_vision_select_feature
        self.unfreeze_mm_vision_tower = unfreeze_mm_vision_tower
        self.hparam = kwargs

        if not delay_load:
            self.load_model()
        if unfreeze_mm_vision_tower:
            self.load_model()
            # self.enable_gradient_checkpointing()
        else:
            self.cfg_only = self.VISION_MODEL_CONFIG_OBJ_CLS.from_pretrained(self.model_name_or_path)

    def enable_gradient_checkpointing(self):
        self.vision_tower.vision_model.encoder.gradient_checkpointing = True

    def tune(self):
        if self.hparam.get('tune_vit_from_layer', None):
            print(f"Tuning vit from layer {self.hparam.get('tune_vit_from_layer')}")
            for n, p in self.vision_tower.named_parameters():
                if 'vision_model.encoder.layers.' in n:
                    layer_id = int(
                        n.split('vision_model.encoder.layers.')[-1].split('.')[0])
                    if layer_id >= self.hparam.get('tune_vit_from_layer'):
                        p.requires_grad = True
                    else:
                        p.requires_grad = False
                else:
                    p.requires_grad = False
        else:
            super(SdLIPVisionTower, self).tune()

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.model_name_or_path))
            return

        self.image_processor = self.IMAGEPROCSSOR_OBJ_CLS.from_pretrained(self.model_name_or_path)
        self.vision_tower, loading_info = self.VISION_MODEL_OBJ_CLS.from_pretrained(
            self.model_name_or_path, device_map=device_map, output_loading_info=True)
        if any('composer_tokens' in k for k in loading_info['missing_keys']):
            # A raw DINOv3 checkpoint has no composer tokens yet; start them
            # from the cls token. A saved SdLIP checkpoint carries trained
            # tokens and skips this.
            self.vision_tower.init_composer_tokens_from_cls()

        self.is_loaded = True

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.last_hidden_state
        if self.mask_image:
            image_features[:, -1 * self.num_patches:] *= 0
        return image_features

    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0),
                                                      output_hidden_states=True)
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)
        else:
            image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype),
                                                   output_hidden_states=True)
            image_features = self.feature_select(image_forward_outs).to(images.dtype)

        return image_features

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def num_composer_tokens(self):
        return self.vision_tower.config.num_composer_tokens

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches_per_side(self):
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2


@VISION_TOWER.register_module()
class SdLIPDistillVisionTower(SdLIPVisionTower):
    """SdLIP vision tower with DINOv3 feature distillation (pretrain recipe).

    - the whole shared encoder is trained except `cls_token` /
      `register_tokens` / `mask_token`, which stay frozen (`mask_token` is
      unused since `bool_masked_pos` is never set);
    - with `composer_only=True` the LLM only receives the composer tokens
      (caption loss), while the spatial patch tokens feed a dedicated
      `distill_projector` (2-layer MLP, hidden -> teacher hidden) and are
      distilled towards a frozen DINOv3 teacher with an L1 loss;
    - the loss is exposed as `last_distill_loss` and added to the LM loss
      in `SdLIPQwen3ForCausalLM.forward`.

    Note that in the `spatial_branch_lr` parameter grouping only
    `embeddings.composer_tokens` matches the "composer" name filter, so the
    shared backbone gets `spatial_branch_lr` while the composer tokens and
    both projectors keep the base lr.
    """

    # Embedding parameters that never receive a useful training signal in
    # this recipe and therefore stay frozen.
    FROZEN_EMBED_PARAMS = ('embeddings.cls_token',
                           'embeddings.register_tokens',
                           'embeddings.mask_token')

    def __init__(self, *args,
                 distill_teacher_name_or_path=None,
                 distill_weight=1.0,
                 composer_only=False,
                 **kwargs):
        self.distill_teacher_name_or_path = distill_teacher_name_or_path
        self.distill_weight = distill_weight
        # When True, the LLM only receives the composer tokens (the spatial
        # tokens are still used for the DINOv3 distillation, just not sent to
        # the LLM); the data pipeline keys off this to emit zero
        # `<|image_pad|>` placeholders per image.
        self.composer_only = composer_only
        self.last_distill_loss = None
        super().__init__(*args, **kwargs)

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.model_name_or_path))
            return
        super().load_model(device_map=device_map)

        assert self.distill_teacher_name_or_path is not None, \
            'SdLIPDistillVisionTower requires `distill_teacher_name_or_path`'
        self.teacher = DINOisionTower(
            self.distill_teacher_name_or_path,
            delay_load=False,
            unfreeze_mm_vision_tower=False,
        )
        self.teacher.freeze()
        self.teacher.vision_tower.eval()

        self.distill_projector = MLPProjector(mm_hidden_size=self.hidden_size,
                                              hidden_size=self.teacher.hidden_size,
                                              mlp_depth=2)

    def tune(self):
        if not self.is_loaded:
            self.load_model()
        for n, p in self.vision_tower.named_parameters():
            p.requires_grad = n not in self.FROZEN_EMBED_PARAMS
   
        self.teacher.freeze()
        for p in self.distill_projector.parameters():
            p.requires_grad = True

    def forward(self, images):
        self.last_distill_loss = None
        if type(images) is list:
            image_features = super().forward(images)
            if self.composer_only:
                image_features = [f[:, :self.num_composer_tokens] for f in image_features]
            return image_features

        images = images.to(device=self.device, dtype=self.dtype)
        image_forward_outs = self.vision_tower(images, output_hidden_states=True)
        # [B, num_composer_tokens + num_patches, D], unmasked
        hidden_states = image_forward_outs.last_hidden_state
        composer_tokens = hidden_states[:, :self.num_composer_tokens]
        spa_tokens = hidden_states[:, self.num_composer_tokens:]

        if torch.is_grad_enabled():
            with torch.no_grad():
                teacher_outs = self.teacher.vision_tower(
                    images.to(device=self.teacher.device, dtype=self.teacher.dtype),
                    output_hidden_states=True)
                # Post-final-LN patch features as the distillation target.
                teacher_hidden = teacher_outs.last_hidden_state
            # Slice exactly the trailing patch tokens matching the student's
            # count. The teacher tower's `feature_select` slices by its config
            # num_patches, which wrongly keeps cls/register tokens when the
            # actual patch count differs (e.g. a 224px preprocessor).
            teacher_features = teacher_hidden[:, -spa_tokens.shape[1]:]
            proj_dtype = next(self.distill_projector.parameters()).dtype
            student_features = self.distill_projector(spa_tokens.to(proj_dtype))
            self.last_distill_loss = F.l1_loss(
                student_features.float(), teacher_features.float()) * self.distill_weight

        if self.composer_only:
            # The LLM only receives the composer tokens; the spatial tokens
            # are consumed exclusively by the distillation branch above.
            return composer_tokens.to(images.dtype)

        if self.mask_image:
            # Not in-place: spa_tokens feeds the distillation graph.
            spa_tokens = spa_tokens * 0
        return torch.cat([composer_tokens, spa_tokens], dim=1).to(images.dtype)
