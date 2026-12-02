import json
import os
import glob
import random
import copy
from itertools import chain
from dataclasses import dataclass
import numpy as np
import transformers
import torch
import itertools
from PIL import Image
from torch.utils.data import Dataset
from datasets import load_dataset
from datasets import Features, Value

from sdlip.utils import rank0_print

from .preprocess import *
from ..constants import IGNORE_INDEX
from ..mm_utils import expand2square, process_anyres_image

from .rope2d import get_rope_index_25, get_rope_index_2, get_rope_index_3


def read_data_file(file):
    if isinstance(file, dict):
        if file["name"] == "datacomp":
            features = Features({
                "url": Value("string"),
                "re_caption": Value("string"),
                "org_caption": Value("string"),
                "sha256": Value("string"),
                "key": Value("string"),
                "re_clip_score": Value("float64"),
                "org_clip_score": Value("float64"),
                "re_length": Value("int64"),
                "org_length": Value("int64"),
                "re_gpt4v_score": Value("int64"),
                "org_gpt4v_score": Value("int64"),
                "re_caption_condition_diverse_topk": Value("string"),
                "re_condition_length": Value("int64"),
            })
            list_data_dict = load_dataset(file["path"], split=file["split"], features=features, verification_mode="no_checks")
            size = file['size']
        elif file["name"] == "blip3o_long":
            data_path = file["path"]
            data_files = glob.glob(f"{data_path}/*.tar")
            cache_dir = os.environ.get("HF_DATASETS_CACHE")
            cache_dir = os.path.join(cache_dir, file["name"])

            list_data_dict = load_dataset("webdataset", data_files=data_files, split=file["split"], cache_dir=cache_dir, streaming=True)
            list_data_dict = list_data_dict.shuffle(buffer_size=10_000)
            size = file['size']
    elif isinstance(file, str):
        if file.endswith('.json'):
            list_data_dict = json.load(open(file, "r"))
        elif file.endswith('.jsonl'):
            list_data_dict = [json.loads(line) for line in open(file, 'r', encoding='utf-8')]
    else:
        raise RuntimeError(f"Unrecoginized file: {file}")
    return list_data_dict, size


class PretrainDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str,
                 tokenizer: transformers.PreTrainedTokenizer,
                 data_args):
        super(PretrainDataset, self).__init__()

        self.image_token_id = 151655
        self.video_token_id = 151656
        self.vision_start_token_id = 151652
        self.vision_end_token_id = 151653

        self.num_composer_tokens = getattr(data_args, "num_composer_tokens", 0)
        self.image_seq_factor = getattr(data_args, "image_seq_factor", 1)
        self.composer_only = getattr(data_args, "composer_only", False)
        self.size = 0

        if isinstance(data_path, list):
            rank0_print("Load annotations from list. {}".format(data_path))
            list_data_dict = None
            for sub_data_path in data_path:
                if list_data_dict is None:
                    list_data_dict, size = read_data_file(sub_data_path)
                    self.size += size
                else:
                    sub_data_dict, size = read_data_file(sub_data_path)
                    list_data_dict = chain(list_data_dict, sub_data_dict)
                    self.size += size
        else:
            list_data_dict, size = read_data_file(data_path)
            self.size += size
        list_data_dict = iter(list_data_dict)
        # rank0_print(f"Dataset length: {len(list_data_dict)}.")
        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.data_args = data_args

        if hasattr(self.data_args.processor, "image_processor"):
            self.image_processor = self.data_args.processor.image_processor
        else:
            self.image_processor = self.data_args.processor
        if hasattr(self.data_args.processor, "video_processor"):
            self.video_processor = self.data_args.processor.video_processor
        else:
            self.video_processor = self.data_args.processor

        self.merge_size = getattr(self.image_processor, "merge_size", 1)
        self.get_rope_index = get_rope_index_3

    def __len__(self):
        return self.size

    @property
    def lengths(self):
        length_list = []
        length_list = [128] * self.size
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        length_list = [128] * self.size
        return length_list

    def smart_resize(self, height: int, width: int, factor: int = 28):
        h_bar = round(height / factor) * factor
        w_bar = round(width / factor) * factor
        return h_bar, w_bar

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3
        num_final_retries = 30

        # try the current sample first
        for attempt_idx in range(num_base_retries):
            try:
                sources = next(self.list_data_dict)
                if isinstance(sources, dict):
                    sources = [sources]
                sample = self.item_fn(sources)
                return sample
            except StopIteration:
                self.list_data_dict = iter(self.list_data_dict)
            except Exception as e:
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)

        # try other samples, in case it is file corruption issue
        for attempt_idx in range(num_base_retries):
            try:
                next_index = min(i + 1, len(self.list_data_dict) - 1)
                sources = self.list_data_dict[next_index]
                if isinstance(sources, dict):
                    sources = [sources]

                sample = self.item_fn(sources)
                return sample
            except Exception as e:
                # no need to sleep
                print(
                    f"[Try other #{attempt_idx}] Failed to fetch sample {next_index}. Exception:",
                    e,
                )
                pass

        try:
            sources = self.list_data_dict[i]
            if isinstance(sources, dict):
                sources = [sources]
            sample = self.item_fn(sources)
            return sample
        except Exception as e:
            raise e

    def _get_item(self, sources) -> Dict[str, torch.Tensor]:
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME

        image_folder = self.data_args.image_folder
        processor = self.image_processor
        video_processor = self.video_processor

        data_item = copy.deepcopy(sources[0])
       
        if 'K' in data_item:
            intrinsics = data_item['K']
            scale_factor = 1000 / intrinsics[0][0]
        else:
            scale_factor = 1
            
        pooling_size = 1
        merge_size = 1

        image_grid_thw = None
        video_grid_thw = None
       
        data_item['image'] = data_item['jpg']
        data_item['image'] = data_item['image'].convert("RGB")
        has_image = 'image' in data_item
        has_video = 'video' in data_item
        
        conversations = [
          {
            "from": "human",
            "value": "<image>\nPlease Describe this image."
          },
          {
            "from": "gpt",
            "value": data_item['txt']
          }
        ]
        
        data_item['conversations'] = conversations
        sources[0]['conversations'] = conversations
        sources[0]['image'] = data_item['image']

        if not has_image:
            return self.__getitem__(random.randint(0, len(self) - 1))

        if has_image:
            image_file = data_item['image']

            if not isinstance(image_file, str):
                image = data_item['image']

                new_width = int(image.width * scale_factor)
                new_height = int(image.height * scale_factor)
                new_height, new_width = self.smart_resize(new_height, new_width, 16 * pooling_size ** 2)
                image = image.resize((new_width, new_height))
                image = [image]

            if self.data_args.image_aspect_ratio == "native_anyres":
                inputs = processor(images=image, return_tensors="pt")
                image = inputs['pixel_values']  # [ grid_H * grid_W, channel(1176) ]
                image_grid_thw = inputs['image_grid_thw']  # [ 1, grid_H, grid_W ]
                merge_size = 2
            elif self.data_args.image_aspect_ratio == "square":
               inputs = processor(images=image, return_tensors="pt")
               image = inputs['pixel_values']
               if self.composer_only:
                   # The LLM only receives composer tokens -> no `<|image_pad|>`
                   # placeholders, only `num_composer_tokens` composer tokens.
                   image_grid_thw = torch.tensor([[1, 0, 0] for _ in range(len(image))], dtype=torch.int32)
               else:
                   image_grid_thw = torch.tensor([[1, image.shape[2] // getattr(processor, 'patch_size', 16) * self.image_seq_factor, image.shape[2] // getattr(processor, 'patch_size', 16)] for _ in range(len(image))], dtype=torch.int32)
               merge_size = 1
            else:
                image_grid_thw = image.size
                processed = processor.preprocess(image, return_tensors='pt')
                image = processed['pixel_values']
                image_grid_thw = processed['image_grid_thw']
        
        if has_video:
            video_file = data_item['video']
            video = list()
            try:
                for v in video_file:
                    frame = Image.open(os.path.join(image_folder, v)).convert('RGB')
                    new_width = int(frame.width * scale_factor)
                    new_height = int(frame.height * scale_factor)
                    new_height, new_width = self.smart_resize(new_height, new_width, 16 * pooling_size ** 2)
                    frame = frame.resize((new_width, new_height))
                    video.append(frame)
            except Exception as e:
                print(e, data_item)

            if self.data_args.image_aspect_ratio == "native_anyres":
                video_inputs = video_processor(videos=video, return_tensors="pt", do_sample_frames=False)
                video = video_inputs['pixel_values_videos']
                video_grid_thw = video_inputs["video_grid_thw"]
                # video_grid_thw[0][0] *= len(video_grid_thw) // video_processor.temporal_patch_size
                # video_grid_thw = video_grid_thw[0:1]
        
        sources = preprocess_multimodal(
            copy.deepcopy([e["conversations"] for e in sources]),
            self.data_args)

        data_dict = preprocess(
            sources,
            self.tokenizer,
            num_composer_tokens=self.num_composer_tokens,
            has_image=has_image,
            has_video=has_video,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            merge_size=merge_size,
            pooling_size=pooling_size)

        data_dict["weights"] = [torch.ones_like(data_dict["labels"][0], dtype=torch.float32)]

        if "labels" in data_item:
            input_ids = data_item["input_ids"]
            labels = data_item["labels"]

            input_ids = torch.tensor(input_ids, dtype=torch.long)
            labels = torch.tensor(labels, dtype=torch.long)

            answer_ids = input_ids[labels != -100]
            question_ids = data_dict["input_ids"][0][data_dict["labels"][0] == -100]

            input_ids = torch.cat([question_ids, answer_ids], dim=0)
            labels = torch.cat([data_dict["labels"][0][0:len(question_ids)], answer_ids], dim=0)

            weights = torch.ones_like(labels, dtype=torch.float32)
            # weights[labels < 151936] = 1
            # weights[labels >= 151936] = 1 + dist
            # weights[:] = 1
        
            data_dict["input_ids"] = [input_ids]
            data_dict["labels"] = [labels]
            data_dict["weights"] = [weights]

        data_dict = dict(input_ids=data_dict["input_ids"][0].unsqueeze(0),
                            labels=data_dict["labels"][0].unsqueeze(0),
                            weights=data_dict["weights"][0],)

        # image exist in the data
        if has_image:
            data_dict['pixel_values'] = image
            data_dict['image_grid_thw'] = image_grid_thw

        if has_video:
            data_dict['pixel_values_videos'] = video
            data_dict['video_grid_thw'] = video_grid_thw

        if "image_grid_thw" in data_dict:
            grid_thw = data_dict.get("image_grid_thw")
            # if not isinstance(grid_thw, Sequence):
            #     grid_thw = [grid_thw]
            low_res_grid_thw = [[thw[0], thw[1] // pooling_size, thw[2] // pooling_size] for thw in grid_thw]
            low_res_grid_thw = torch.tensor(low_res_grid_thw).to(grid_thw)
            if not isinstance(grid_thw, Sequence):
                low_res_grid_thw = [low_res_grid_thw]
        else:
            grid_thw = None
            low_res_grid_thw = None

        if "video_grid_thw" in data_dict:
            video_grid_thw = data_dict.get("video_grid_thw")
            if not isinstance(video_grid_thw, Sequence):
                video_grid_thw = [video_grid_thw]
            second_per_grid_ts = [
                self.video_processor.temporal_patch_size
                / 2
            ] * len(video_grid_thw)
        else:
            video_grid_thw = None
            second_per_grid_ts = None

        position_ids, _ = self.get_rope_index(
            merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.cat(low_res_grid_thw, dim=0) if low_res_grid_thw else None,
            video_grid_thw=(
                torch.cat(video_grid_thw, dim=0) if video_grid_thw else None
            ),
            second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
        )

        question = sources[0][0]['value'].replace('<image>\n', '')
        question_ids = self.tokenizer.encode(question)

        seq_len = data_dict["input_ids"][0].size(0)

        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [seq_len]
        data_dict["question_ids"] = torch.tensor(question_ids).to(data_dict["input_ids"]).unsqueeze(0)

        return data_dict


    def item_fn(self, sources) -> Dict[str, torch.Tensor]:

        if isinstance(sources, dict):
            if isinstance(source, dict):
                sources = [sources]
            assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME
            return self._get_item(sources)

        if isinstance(sources, list):
            data_list = []
            new_data_dict = {}
            for source in sources:
                if isinstance(source, dict):
                    source = [source]
                assert (
                    len(source) == 1
                ), f"Don't know why it is wrapped to a list.\n {source}"  # FIXME
                data_list.append(self._get_item(source))

            input_ids = torch.cat([d["input_ids"] for d in data_list], dim=1)
            labels = torch.cat([d["labels"] for d in data_list], dim=1)
           
            question_ids = torch.cat([d["question_ids"] for d in data_list], dim=1)
            position_ids = torch.cat([d["position_ids"] for d in data_list], dim=2)
            attention_mask = [
                d["attention_mask"][0] for d in data_list if "attention_mask" in d
            ]
            new_data_dict = {
                "input_ids": input_ids,
                "question_ids": question_ids,
                "labels": labels,
                "position_ids": position_ids,
                "attention_mask": attention_mask if attention_mask else None,
            }

            if any("pixel_values" in d for d in data_list):
                new_data_dict.update(
                    {
                        "pixel_values": torch.cat(
                            [
                                d["pixel_values"]
                                for d in data_list
                                if "pixel_values" in d
                            ],
                            dim=0,
                        ),
                        "image_grid_thw": torch.cat(
                            [
                                d["image_grid_thw"]
                                for d in data_list
                                if "image_grid_thw" in d
                            ],
                            dim=0,
                        ),
                    }
                )

            if any("pixel_values_videos" in d for d in data_list):
                new_data_dict.update(
                    {
                        "pixel_values_videos": torch.cat(
                            [
                                d["pixel_values_videos"]
                                for d in data_list
                                if "pixel_values_videos" in d
                            ],
                            dim=0,
                        ),
                        "video_grid_thw": torch.cat(
                            [
                                d["video_grid_thw"]
                                for d in data_list
                                if "video_grid_thw" in d
                            ],
                            dim=0,
                        ),
                    }
                )
            return new_data_dict


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer
    image_aspect_ratio: str

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids, attention_mask, question_ids = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids", "attention_mask", "question_ids")
        )
        attention_mask = list(
            itertools.chain(
                *(
                    instance["attention_mask"]
                    for instance in instances
                    if "attention_mask" in instance
                )
            )
        )
        seq_lens = torch.tensor([0] + attention_mask, dtype=torch.int32)
        cumsum_seq_lens = torch.cumsum(seq_lens, dim=0, dtype=torch.int32)
        input_ids = torch.cat(input_ids, dim=1)
        labels = torch.cat(labels, dim=1)
        position_ids = torch.cat(position_ids, dim=2)

        cumsum_question_lens = torch.tensor([0] + [question.shape[1] for question in question_ids], dtype=torch.int32)
        cumsum_question_lens = torch.cumsum(cumsum_question_lens, dim=0, dtype=torch.int32)
        question_ids = torch.cat(question_ids, dim=1)

        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=cumsum_seq_lens,
            position_ids=position_ids,
        )
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw
        batch["question_ids"] = question_ids
        batch["cumsum_question_lens"] = cumsum_question_lens
        return batch


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer,
                                data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = PretrainDataset(tokenizer=tokenizer,
                                          data_path=data_args.data_path,
                                          data_args=data_args)

    SMOKE_TEST = bool(os.environ.get("SMOKE_TEST", 0))
    if SMOKE_TEST:
        dataset_len = 64
        train_dataset.list_data_dict = train_dataset.list_data_dict[:dataset_len]

    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer,
                                                     image_aspect_ratio=data_args.image_aspect_ratio)
    return dict(train_dataset=train_dataset,
                eval_dataset=None,
                data_collator=data_collator)
