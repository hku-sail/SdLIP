## Deploy with vllm

Environment: vllm 0.14.0, torch 2.9.1+cu128, transformers 4.57.3, python 3.10.

## Install

```bash
pip install -e <sdlip_repo> 
```

## Offline engine

```python
import sdlip_vllm
sdlip_vllm.register()
from vllm import LLM, SamplingParams
from PIL import Image

img = Image.open("frame.jpg").convert("RGB")

llm = LLM(model="<ckpt>")
out = llm.generate([{"prompt": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                               "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>How many tables?<|im_end|>\n"
                               "<|im_start|>assistant\n",
                     "multi_modal_data": {"image": [img]}}],
                   SamplingParams(max_tokens=256, temperature=0.0))
print(out[0].outputs[0].text)
```
