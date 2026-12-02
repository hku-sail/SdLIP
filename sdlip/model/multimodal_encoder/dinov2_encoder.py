from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model

from sdlip.model.multimodal_encoder.builder import VISION_TOWER
from sdlip.model.multimodal_encoder.dino_encoder import DINOisionTower


@VISION_TOWER.register_module()
class DINOv2VisionTower(DINOisionTower):
    """DINOv2-architecture vision towers (e.g. Meta WebSSL
    ``webssl-dino300m-full2b-224``, ViT-L/14 224px).

    Same contract as ``DINOisionTower`` (returns the last ``num_patches``
    feature rows), but built on ``Dinov2Model`` and the processor declared by
    the checkpoint (BitImageProcessor).  The tower is patch-14, so it exposes
    ``patch_size`` on the image processor for the data pipeline's grid
    computation.
    """

    IMAGEPROCSSOR_OBJ_CLS = AutoImageProcessor
    VISION_MODEL_OBJ_CLS = Dinov2Model
    VISION_MODEL_CONFIG_OBJ_CLS = Dinov2Config

    def load_model(self, device_map=None):
        super().load_model(device_map=device_map)
        self.image_processor.patch_size = self.vision_tower.config.patch_size

    def enable_gradient_checkpointing(self):
        self.vision_tower.encoder.gradient_checkpointing = True
