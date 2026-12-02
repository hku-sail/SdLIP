_base_ = [
    '../../_base_/models/qwen3_vl.py',
    '../../_base_/training/default.py'
]

model_args = dict(
    version="qwen2",
    language_model=dict(
        type='SdLIPQwen3ForCausalLM',
        pretrained_model_name_or_path='work_dirs/sdlip_8b_composer_256px_sft',
        attn_implementation="flash_attention_2",
        torch_dtype='bfloat16',
        from_pretrained=True,
        trainable=True,
    ),
    mm_vision_tower=dict(
        type='SdLIPVisionTower',
        pretrained_model_name_or_path="ckpts/sdlip_256px_pretrain",
        trainable=False,
    ),
    mm_projector=dict(
        type='MLPProjector',
        mlp_depth=2,
    ),
    mm_use_im_start_end=True
)


data_args = dict(
    data_path=[
        dict(
            path=f'./datasets/SenseNova-SI-8M/SenseNova-SI-8M.jsonl',
            image_folder='./datasets/SenseNova-SI-8M',
            repeat=1,
        ),
    ],
    image_folder='',
    lazy_preprocess=True,
    is_multimodal=True,
    image_aspect_ratio='square',
)

training_args = dict(
    output_dir="./work_dirs/sdlip_8b_composer_256px_si",
    deepspeed="./scripts/zero2.json",
    bf16=True,
    fp16=False,
    tf32=True,
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    dataloader_num_workers=4,
    gradient_accumulation_steps=2,
    evaluation_strategy="no",
    save_strategy="steps",
    save_steps=2000,
    save_total_limit=1,
    save_on_each_node=True,
    learning_rate=2e-5,
    weight_decay=0.0,
    warmup_ratio=0.01,
    lr_scheduler_type="cosine",
    logging_steps=1,
    model_max_length=16384,
    gradient_checkpointing=True,
    group_by_modality_length=True,
    report_to="wandb"
)
