import json
import math
import os
import glob
import random
import copy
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
        elif file["name"] == "blip3o_long":
            data_path = file["path"]
            data_files = glob.glob(f"{data_path}/*.tar")
            cache_dir = os.environ.get("HF_DATASETS_CACHE")
            cache_dir = os.path.join(cache_dir, file["name"])

            list_data_dict = load_dataset("webdataset", data_files=data_files, split=file["split"], cache_dir=cache_dir, streaming=False)
    elif isinstance(file, str):
        if file.endswith('.json'):
            list_data_dict = json.load(open(file, "r"))
        elif file.endswith('.jsonl'):
            list_data_dict = [json.loads(line) for line in open(file, 'r', encoding='utf-8')]
    else:
        raise RuntimeError(f"Unrecoginized file: {file}")
    return list_data_dict


def read_data_file_sampled(file, max_samples=None, seed=42):
    """Read a json/jsonl annotation file, optionally keeping only `max_samples`
    randomly sampled entries.

    For jsonl files the sampling is done in two passes (count lines first, then
    parse only the sampled lines) so that huge annotation files do not require
    parsing every single line.
    """
    if file.endswith('.json'):
        list_data_dict = json.load(open(file, "r"))
        if max_samples is not None and len(list_data_dict) > max_samples:
            list_data_dict = random.Random(seed).sample(list_data_dict, max_samples)
        return list_data_dict
    elif file.endswith('.jsonl'):
        if max_samples is None:
            return [json.loads(line) for line in open(file, 'r', encoding='utf-8')]
        num_lines = 0
        with open(file, 'rb') as f:
            for _ in f:
                num_lines += 1
        if num_lines <= max_samples:
            return [json.loads(line) for line in open(file, 'r', encoding='utf-8')]
        sampled_ids = set(random.Random(seed).sample(range(num_lines), max_samples))
        return [json.loads(line) for i, line in enumerate(open(file, 'r', encoding='utf-8'))
                if i in sampled_ids]
    else:
        raise RuntimeError(f"Unrecoginized file: {file}")


def read_data_source(spec):
    """Load one data source from a spec dict with keys:
        path (required): json/jsonl annotation file, or a directory of them
        image_folder:    root dir of the images of this dataset
        repeat:          duplicate the samples this many times (mixing ratio)
        max_samples:     randomly subsample this many samples (optional)
        seed:            sampling seed (default 42)

    Every sample is tagged with `_image_folder` so that samples coming from
    different datasets (with different image roots) can be mixed in one run.
    """
    path = spec["path"]
    image_folder = spec.get("image_folder", "")
    repeat = spec.get("repeat", 1)
    max_samples = spec.get("max_samples", None)
    seed = spec.get("seed", 42)

    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in sorted(os.listdir(path))]
    else:
        files = [path]

    list_data_dict = []
    for file in files:
        list_data_dict += read_data_file_sampled(file, max_samples=max_samples, seed=seed)

    for sample in list_data_dict:
        sample["_image_folder"] = image_folder

    list_data_dict = list_data_dict * repeat
    rank0_print(f"Loaded {len(list_data_dict)} samples from {path} "
                f"(image_folder={image_folder}, repeat={repeat}, max_samples={max_samples})")
    return list_data_dict


class SdLIPDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str,
                 tokenizer: transformers.PreTrainedTokenizer,
                 data_args):
        super(SdLIPDataset, self).__init__()

        self.image_token_id = 151655
        self.video_token_id = 151656
        self.vision_start_token_id = 151652
        self.vision_end_token_id = 151653

        self.num_composer_tokens = getattr(data_args, "num_composer_tokens", 0)
        self.image_seq_factor = getattr(data_args, "image_seq_factor", 1)

        if isinstance(data_path, list):
            rank0_print("Load annotations from list. {}".format(data_path))
            list_data_dict = []
            for sub_data_path in data_path:
                if isinstance(sub_data_path, dict) and "path" in sub_data_path:
                    list_data_dict += read_data_source(sub_data_path)
                elif isinstance(sub_data_path, str) and os.path.isdir(sub_data_path):
                    for file in os.listdir(sub_data_path):
                        list_data_dict += read_data_file(os.path.join(sub_data_path, file))
                else:
                    list_data_dict += read_data_file(sub_data_path)
        else:
            list_data_dict = read_data_file(data_path)

        rank0_print(f"Dataset length: {len(list_data_dict)}.")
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
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            # img_tokens = 128 if 'image' in sample else 0
            if 'image' in sample:
                if "K" in sample:
                    img_tokens = sample["K"][0][0]
                else:
                    img_tokens = 128
            else:
                img_tokens = 0
            length_list.append(sum(len(conv['value'].split()) for conv in sample['conversations']) + img_tokens)
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv['value'].split()) for conv in sample['conversations'])
            cur_len = cur_len if 'image' in sample else -cur_len
            length_list.append(cur_len)
        return length_list

    def smart_resize(self, height: int, width: int, factor: int = 28,
                     min_pixels: int = None, max_pixels: int = None):
        """Qwen-VL style smart resize: snap to multiples of `factor` while
        preserving aspect ratio, optionally clamping the total pixel budget
        to [min_pixels, max_pixels]. With both budgets None this reduces to
        the legacy round-to-factor behavior."""
        h_bar = max(factor, round(height / factor) * factor)
        w_bar = max(factor, round(width / factor) * factor)
        if max_pixels is not None and h_bar * w_bar > max_pixels:
            beta = math.sqrt((height * width) / max_pixels)
            h_bar = max(factor, math.floor(height / beta / factor) * factor)
            w_bar = max(factor, math.floor(width / beta / factor) * factor)
        elif min_pixels is not None and h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / (height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3
        num_final_retries = 30

        # try the current sample first
        for attempt_idx in range(num_base_retries):
            try:
                sources = self.list_data_dict[i]
                if isinstance(sources, dict):
                    sources = [sources]
                sample = self.item_fn(sources)
                return sample
            except Exception as e:
                # sleep 1s in case it is a cloud disk issue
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

        # per-sample image root, set when the sample was loaded from a
        # dict-style data source (see read_data_source); allows mixing
        # datasets with different image folders in one run
        image_folder = data_item.pop("_image_folder", None) or image_folder

        if 'K' in data_item:
            intrinsics = data_item['K']
            scale_factor = 1000 / intrinsics[0][0]
        else:
            scale_factor = 1
            
        pooling_size = 1
        merge_size = 1

        image_grid_thw = None
        video_grid_thw = None

        has_image = 'image' in data_item
        has_video = 'video' in data_item

        if not has_image:
            return self.__getitem__(random.randint(0, len(self) - 1))

        # Pixel budget for dynamic resolution; None keeps the legacy
        # round-to-factor behavior for the other aspect modes.
        if self.data_args.image_aspect_ratio == "dynres":
            resize_min_pixels = getattr(self.data_args, 'image_min_pixels', 128 * 128)
            resize_max_pixels = getattr(self.data_args, 'image_max_pixels', 512 * 512)
        else:
            resize_min_pixels = resize_max_pixels = None

        if has_image:
            image_file = data_item['image']

            if isinstance(image_file, str):
                try:
                    image = Image.open(os.path.join(image_folder, image_file)).convert('RGB')
                except Exception as e:
                    print(e, data_item)
                    return self.__getitem__(random.randint(0, len(self) - 1))

                new_width = int(image.width * scale_factor)
                new_height = int(image.height * scale_factor)
                new_height, new_width = self.smart_resize(
                    new_height, new_width, 16 * pooling_size ** 2,
                    resize_min_pixels, resize_max_pixels)
                image = image.resize((new_width, new_height))
                image = [image]
            elif isinstance(image_file, list):
                image_list = list()
                for f in image_file:
                    try:
                        image = Image.open(os.path.join(image_folder, f)).convert('RGB')
                    except Exception as e:
                        print(e, data_item)
                        return self.__getitem__(random.randint(0, len(self) - 1))

                    new_width = int(image.width * scale_factor)
                    new_height = int(image.height * scale_factor)
                    new_height, new_width = self.smart_resize(
                        new_height, new_width, 16 * pooling_size ** 2,
                        resize_min_pixels, resize_max_pixels)
                    image = image.resize((new_width, new_height))
                    image_list.append(image)
                image = image_list

            if self.data_args.image_aspect_ratio == "native_anyres":
                inputs = processor(images=image, return_tensors="pt")
                image = inputs['pixel_values']  # [ grid_H * grid_W, channel(1176) ]
                image_grid_thw = inputs['image_grid_thw']  # [ 1, grid_H, grid_W ]
                merge_size = 2
            elif self.data_args.image_aspect_ratio == "square":
                inputs = processor(images=image, return_tensors="pt")
                image = inputs['pixel_values']
                image_grid_thw = torch.tensor([[1, image.shape[2] // getattr(processor, 'patch_size', 16) * self.image_seq_factor, image.shape[2] // getattr(processor, 'patch_size', 16)] for _ in range(len(image))], dtype=torch.int32)
                merge_size = 1
            elif self.data_args.image_aspect_ratio == "dynres":
                # Dynamic resolution: images arrive already smart_resize'd;
                # normalize without the processor's forced square resize/crop
                # and keep one [3, h, w] tensor per image.
                patch_size = getattr(processor, 'patch_size', 16)
                pixel_list, grids = [], []
                for img in image:
                    inputs = processor(images=[img], return_tensors="pt",
                                       do_resize=False, do_center_crop=False)
                    pixel_list.append(inputs['pixel_values'][0])
                    grids.append([1, img.height // patch_size * self.image_seq_factor,
                                  img.width // patch_size])
                image = pixel_list
                image_grid_thw = torch.tensor(grids, dtype=torch.int32)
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

        if data_dict["input_ids"].shape[-1] >= self.tokenizer.model_max_length:
            # preprocess_qwen2 re-tokenizes with truncation=True at
            # tokenizer.model_max_length, so an oversized row ends exactly at
            # this length with trailing image_pad tokens cut off, while all
            # its images are still encoded -> placeholder/feature mismatch.
            # Drop the row instead of training on a broken sequence.
            print(f"Dropping oversized sample (len={data_dict['input_ids'].shape[-1]} "
                  f">= {self.tokenizer.model_max_length}), id={data_item.get('id')}")
            return self.__getitem__(random.randint(0, len(self) - 1))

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
                pvs = [d["pixel_values"] for d in data_list if "pixel_values" in d]
                if any(isinstance(pv, list) for pv in pvs):
                    # Dynamic resolution: per-image tensors may differ in
                    # size; flatten into one list in sequence order.
                    flat_pvs = []
                    for pv in pvs:
                        flat_pvs.extend(pv if isinstance(pv, list) else list(pv))
                    pixel_values_out = flat_pvs
                else:
                    pixel_values_out = torch.cat(pvs, dim=0)
                new_data_dict.update(
                    {
                        "pixel_values": pixel_values_out,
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
            # Flatten to per-image tensors in sequence order; stack into a
            # batch only when every image has the same size (legacy square
            # mode), otherwise keep the list for dynamic resolution.
            flat_images = []
            for image in images:
                if isinstance(image, list):
                    flat_images.extend(image)
                else:
                    flat_images.extend(image.unbind(0))
            if len({tuple(t.shape) for t in flat_images}) == 1:
                concat_images = torch.stack(flat_images)
            else:
                concat_images = flat_images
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
    train_dataset = SdLIPDataset(tokenizer=tokenizer,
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
