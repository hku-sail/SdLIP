<div align="center">

<h1><img src="./assets/sdlip-logo.svg" alt="SdLIP logo" width="40" align="absmiddle"> S♪LIP</h1>

# What and Where: Side-Decoupled Language-Image Pre-Training

<p>
  <strong><a href="https://almoonysl.github.io">Jinghua Hou</a><sup>1</sup></strong>
  &nbsp;&nbsp;
  <strong><a href="https://happinesslz.github.io/">Zhe Liu</a><sup>1†</sup></strong>
  &nbsp;&nbsp;
  <strong><a href="https://innovator-zero.github.io/">Yuxiang Lu</a><sup>1</sup></strong>
  &nbsp;&nbsp;
  <strong><a href="https://huster-yzy.github.io/">Zhenya Yang</a><sup>1</sup></strong>
  &nbsp;&nbsp;
  <strong><a href="https://i.cs.hku.hk/~hszhao/">Hengshuang Zhao</a><sup>1✉</sup></strong>
</p>

<p>
  <sup>1</sup> The University of Hong Kong
  <br>
  <sup>†</sup> Project lead
  <sup>✉</sup> Corresponding author
</p>

<p>
  <a href="https://arxiv.org/abs/2612.02243"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg"></a>
  <a href="https://almoonysl.github.io/projects/sdlip"><img alt="Project Page" src="https://img.shields.io/badge/Project_Page-SdLIP-82B366.svg"></a>
  <a href="https://huggingface.co/almoonysl/collections" target="_blank">
        <img alt="SdLIP" src="https://img.shields.io/badge/%F0%9F%A4%97%20_SdLIP-Models-ffc107?color=ffc107&logoColor=white" height="20" />
  </a>
</p>

Official implementation of **SdLIP**, a vision encoder that decouples visual
representation into **composer tokens** for semantic inforamtion ("what")
and **patch tokens** for spatial inforamtion ("where") — two token pathways,
one visual representation.

</div>

## TL;DR

MLLMs predominantly rely on CLIP-style vision encoders, but physical intelligence also demands strong spatial representations. **SdLIP** decouples these capabilities into two interacting token sets within a single encoder: a full set of patch tokens and a small set of learnable composer tokens. Composer tokens are aligned to language through captioning supervision, while patch tokens are preserved through spatial alignment with a pre-trained SSL backbone (DINOv3). The two token sets keep exchanging information through shared self-attention, so semantics and spatial structure reinforce each other instead of trading off. The result is a **frozen** vision encoder that transfers across dense prediction, multimodal understanding, spatial intelligence, and robotic manipulation.

<p align="center">
  <img width="100%" alt="Overview of SdLIP" src="./assets/intro.png">
</p>

## 📰 News

- **December 2, 2026:** The smaller version [SdLIP-Qwen3-2B-SI](https://huggingface.co/almoonysl/SdLIP-256px-Qwen3-2B-SI) is open-sourced. 67.4 on the VSI-Bench and inference speed of 3 FPS.
- **December 2, 2026:** Paper and weights are released.

## 🔥 Highlights

- **Decoupled "what" and "where" in one encoder:** class-initialized composer tokens are concatenated with the full patch sequence; shared self-attention preserves bidirectional exchange while each token set receives its own supervision.
- **No semantic–spatial trade-off:** with the same controlled recipe, SdLIP matches SigLIP2 on multimodal understanding (59.0 vs. 59.3 average) while clearly surpassing SigLIP2, DINOv3, and WebSSL on the spatial (53.6 average) and robotic (85.3 average) axes, and retaining DINOv3-level dense prediction.
- **Strong spatial intelligence:** SdLIP-8B reaches **71.4** on VSI-Bench, **92.9** on MindCube, and **59.6** on ViewSpatialBench, outperforming SenseNova-SI-Qwen3-VL-8B and Cambrian-S-7B.
- **One frozen encoder, broad transfer:** controlled comparisons on **32 benchmarks** covering multimodal understanding, spatial intelligence, robotic manipulation, depth estimation, and semantic segmentation.

## ✨ Abstract

Multimodal large language models predominantly rely on CLIP-style vision encoders, while physical intelligence also demands strong spatial representations. SdLIP decouples these capabilities into two interacting token sets within a single encoder: a full set of patch tokens and a small set of learnable composer tokens. Composer tokens are aligned to language through captioning supervision, while patch tokens are preserved through spatial alignment with a pre-trained SSL backbone. The result is a frozen vision encoder that transfers across dense prediction, multimodal understanding, spatial intelligence, and robotic manipulation.

### Method

Inspired by the ventral "what" and dorsal "where" pathways in the brain, SdLIP assigns the two token sets decoupled objectives while keeping shared attention:

1. **Decoupled visual tokens.** A small set of class-initialized composer tokens is concatenated with the full patch sequence. Shared self-attention preserves bidirectional exchange while giving each token set a distinct role.
2. **Semantic alignment.** Only composer tokens are projected into a frozen caption head. Generative captioning supplies dense, compositional language supervision without directly pulling patch tokens toward global semantics.
3. **Spatial alignment.** A shallow projector anchors patch features to a frozen SSL teacher. This lightweight constraint preserves spatial structure while allowing shared attention to improve beyond the teacher.

## 📊 Experiments

### Spatial Intelligence (after spatial SFT)

SdLIP-256px-Qwen3-8B-SI trained on the SenseNova-SI-8M dataset, compared with SenseNova-SI-Qwen3-VL-8B and Cambrian-S-7B.

| Benchmark | SdLIP-8B | SenseNova-SI-Qwen3-VL-8B | Cambrian-S-7B |
| --- | ---: | ---: | ---: |
| VSI-Bench | **71.4** | 64.8 | 62.9 |
| 3DSRBench | **54.9** | 53.2 | 45.0 |
| EmbSpatial | 71.6 | 72.5 | **72.8** |
| MMSI | **38.2** | 38.1 | 27.1 |
| MindCube | **92.9** | 73.8 | 37.9 |
| ViewSpatial | **59.6** | 51.2 | 41.3 |
| BLINK | 54.1 | **61.9** | 37.9 |
| SITE | 33.0 | **49.6** | 36.1 |

### Controlled Comparison of Frozen Vision Encoders on 32 benchmarks

All four encoders are frozen and evaluated under the same recipe. Higher is better except AbsRel (↓).

**Spatial intelligence (8 Spatial benchmarks)**

| Benchmark | SigLIP2 | DINOv3 | WebSSL | SdLIP |
| --- | ---: | ---: | ---: | ---: |
| VSI-Bench | 51.2 | 54.9 | 53.7 | **61.1** |
| 3DSRBench | 47.0 | 49.0 | 48.4 | **52.4** |
| EmbSpatial | 67.2 | 65.9 | 67.4 | **73.6** |
| MMSI | 35.0 | 34.8 | 35.7 | **38.6** |
| MindCube | 52.0 | 65.4 | 52.4 | **67.3** |
| ViewSpatial | 46.6 | 52.5 | 48.1 | **54.0** |
| BLINK | 43.5 | 44.2 | 43.7 | **53.0** |
| SITE | 23.0 | 22.2 | 24.7 | **28.9** |

**Multimodal understanding (18 VQA benchmarks)**

| Benchmark | SigLIP2 | DINOv3 | WebSSL | SdLIP |
| --- | ---: | ---: | ---: | ---: |
| MME-P | 1519.3 | **1550.5** | 1445.8 | 1540.8 |
| SEED | 72.3 | 72.5 | 69.6 | **73.5** |
| MMB-EN | **81.6** | 73.2 | 73.2 | 78.6 |
| GQA | 63.5 | 64.2 | 61.4 | **64.6** |
| POPE | 85.9 | 87.2 | 85.3 | **87.6** |
| MMStar | 45.0 | 40.9 | 37.3 | **49.3** |
| MMMU | 45.6 | 43.7 | **46.7** | 42.4 |
| MathVista | 38.9 | 22.7 | 25.4 | **39.6** |
| AI2D | 73.9 | 73.5 | 68.1 | **75.2** |
| SQA | 78.6 | 73.6 | 73.1 | **79.7** |
| ChartQA | **35.3** | 20.9 | 14.0 | 33.7 |
| TextVQA | **62.1** | 53.5 | 49.1 | 57.9 |
| OCRBench | **43.1** | 24.1 | 5.6 | 34.2 |
| DocVQA | **29.9** | 16.6 | 12.6 | 20.7 |
| MMVP | 36.7 | 41.3 | 37.3 | **46.7** |
| RealWorldQA | 55.4 | **58.0** | 55.8 | 57.7 |
| CV-Bench 2D | **73.0** | 68.2 | 51.9 | 70.4 |
| CV-Bench 3D | 70.3 | 67.8 | 53.4 | **73.5** |

**Robotic intelligence (LIBERO and CALVIN)**

| Benchmark | SigLIP2 | DINOv3 | WebSSL | SdLIP |
| --- | ---: | ---: | ---: | ---: |
| LIBERO Spatial | 90.2 | 91.2 | 91.8 | **93.8** |
| LIBERO Object | 98.6 | 97.6 | 97.0 | **99.0** |
| LIBERO Goal | 89.8 | 90.6 | 94.0 | **94.6** |
| LIBERO Long | 73.6 | 82.8 | 78.6 | **85.6** |
| LIBERO Avg | 88.1 | 90.6 | 90.4 | **93.3** |
| CALVIN Task 1 | 93.2 | **95.1** | 83.6 | 93.6 |
| CALVIN Task 2 | 82.0 | 84.7 | 71.4 | **85.0** |
| CALVIN Task 3 | 71.6 | 74.2 | 61.2 | **76.3** |
| CALVIN Task 4 | 63.1 | 63.7 | 52.5 | **69.1** |
| CALVIN Task 5 | 52.1 | 53.2 | 42.0 | **61.5** |
| CALVIN Avg Len | 3.62 | 3.71 | 3.11 | **3.86** |

**Dense prediction (depth estimation and semantic segmentation)**

| Benchmark | SigLIP2 | DINOv3 | WebSSL | SdLIP |
| --- | ---: | ---: | ---: | ---: |
| KITTI AbsRel ↓ | 0.213 | 0.139 | 0.144 | **0.127** |
| KITTI δ1 ↑ | 63.3 | 81.7 | 81.0 | **84.7** |
| NYUv2 AbsRel ↓ | 0.179 | 0.115 | **0.110** | 0.114 |
| NYUv2 δ1 ↑ | 72.5 | 87.9 | **89.2** | 88.1 |
| ADE20K mIoU | 39.4 | 50.6 | 42.2 | **51.0** |
| PASCAL VOC mIoU | 72.7 | 83.3 | 77.2 | **84.5** |

## ⚙️ Setup

```bash
conda create -n sdlip python=3.10 -y && conda activate sdlip
pip install -e .
```

Repository layout:

```
sdlip/          # training & model package (pip install -e .)
├── model/
│   ├── sdlip_arch.py
│   ├── language_model/sdlip_qwen3.py     # SdLIPQwen3ForCausalLM
│   ├── multimodal_encoder/               # sdlip (default), sdlip_packed (dynres),
│   │                                     # baselines: dinov2/dinov3, siglip2
│   └── multimodal_projector/
├── ckpts/        # pretrained models
├── datasets/     # sft datasets, spatial datasets
├── data/         # sdlip_dataset.py
└── train/        # train.py + SdLIPTrainer
configs/        # example configs (configs/example/sdlip/)
scripts/        # deepspeed zero2/zero3 + example training scripts
```

## 🏋️ Training

```bash
# 1. alignment / sft
torchrun --nproc-per-node=8 sdlip/train/train.py    configs/example/sdlip/sdlip_composer_align_qwen3_8b.py
torchrun --nproc-per-node=8 sdlip/train/train.py configs/example/sdlip/sdlip_composer_sft_qwen3_8b.py

# 2. spatial sft (vision tower frozen)
torchrun --nproc-per-node=8 sdlip/train/train.py    configs/example/sdlip/sdlip_composer_sft_qwen3_8b_si.py
```

## 📖 Citation

If you find SdLIP useful in your research, please cite:

```bibtex
@article{hou2026sdlip,
  title   = {What and Where: Side-Decoupled Language-Image Pre-Training},
  author  = {Hou, Jinghua and Liu, Zhe and Lu, Yuxiang and Yang, Zhenya and Zhao, Hengshuang},
  journal = {arXiv preprint arXiv:2612.02243},
  year    = {2026}
}
```

## 🙏 Acknowledgements
[DINOv3](https://github.com/facebookresearch/dinov3)
[SenseNova-SI](https://github.com/OpenSenseNova/SenseNova-SI),
[EASI](https://github.com/lmms-lab-si).
We thank the authors of these open-source projects.

## 📄 License

This project is released under the Apache License 2.0. See [`LICENSE`](LICENSE) for details.
