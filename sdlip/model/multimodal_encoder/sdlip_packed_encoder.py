import torch

from sdlip.model.multimodal_encoder.builder import VISION_TOWER
from sdlip.model.multimodal_encoder.sdlip.configuration_sdlip import SdLIPConfig
from sdlip.model.multimodal_encoder.sdlip_encoder import SdLIPVisionTower

from .sdlip_packed.modeling_sdlip_packed import SdLIPPackedModel


@VISION_TOWER.register_module()
class SdLIPPackedVisionTower(SdLIPVisionTower):
    """SdLIP vision tower with packed multi-image encoding.

    Identical weights and config to `SdLIPVisionTower`; the only
    difference is that a list of variable-size images is encoded in ONE
    backbone pass (`SdLIPPackedModel.forward_packed`) instead of a per-image
    loop. Besides being faster, this avoids the ZeRO-2 "parameter already
    been reduced" failure caused by reusing backbone weights across images
    in a single training step.
    """

    VISION_MODEL_OBJ_CLS = SdLIPPackedModel
    VISION_MODEL_CONFIG_OBJ_CLS = SdLIPConfig

    def forward(self, images):
        if type(images) is list:
            pixel_list = [img.to(device=self.device, dtype=self.dtype) for img in images]
            # Per-image [num_composer_tokens + num_patches_i, D] features.
            features = self.vision_tower.forward_packed(pixel_list)
            num_composer = self.vision_tower.num_composer_tokens
            image_features = []
            for feature, image in zip(features, images):
                feature = feature.unsqueeze(0)
                if self.mask_image:
                    # Not in-place: `feature` slices the packed output.
                    feature = torch.cat([feature[:, :num_composer], feature[:, num_composer:] * 0], dim=1)
                image_features.append(feature.to(image.dtype))
            return image_features
        return super().forward(images)
