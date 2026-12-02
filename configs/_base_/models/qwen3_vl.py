model_args = dict(
    version="qwen3vl",  # Note that, in pretrain stage, version='plain'.
    freeze_backbone=False,

    pretrain_mm_mlp_adapter=None,
    mm_use_im_start_end=False,
    mm_use_im_patch_token=False,

    mm_patch_merge_type='flat',

    language_model=dict(
        type='SdLIPQwen3ForCausalLM',
        pretrained_model_name_or_path='Qwen/Qwen3-VL-2B-Instruct',
        from_pretrained=True,
    )
)
