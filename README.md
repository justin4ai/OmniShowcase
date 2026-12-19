<div align="center">
<h1>OmniShowcase</h1>
<h4>Omnidirectional Subject-Consistent Video Generation from Multi-View Images</h4>
<a href="https://justin4ai.github.io">Junyeong Ahn</a><sup>1*</sup> · 
<a href="https://gxonu.github.io/">Geonwoo Kim</a><sup>2*</sup> · 
<a href="https://kinam0252.github.io/">Kinam Kim</a><sup>1*</sup> · 
Gihwi Kim<sup>3</sup> · 
Hoonjin Jung<sup>3</sup> · 
<a href="https://whit3snow.github.io/">Hyojin Jang</a><sup>1</sup> · 
<a href="https://sites.google.com/site/jaegulchoo/">Jaegul Choo</a><sup>1</sup>
<br/><br/>
<sup>1</sup> KAIST AI &nbsp;&nbsp; <sup>2</sup> Inha University &nbsp;&nbsp; <sup>3</sup> FLIPTION
<br/>
<sub>* Equal contribution</sub>

<h3>ICLR 2027</h3>

<a href="https://huggingface.co/papers/2610.35684"><img src="assets/hf-paper-of-the-day.svg" alt="#1 Paper of the Day on Hugging Face Daily Papers" width="224"></a>

[![arXiv](https://img.shields.io/badge/arXiv-2610.35684-b31b1b.svg)](https://arxiv.org/abs/2610.35684)
[![Page](https://img.shields.io/badge/Project-Homepage-blue.svg)](https://justin4ai.github.io/OmniShowcase/)
[![Showcase-4K](https://img.shields.io/badge/%F0%9F%A4%97_Showcase--4K-Dataset-fbbf24)](https://huggingface.co/datasets/Justin4AI/Showcase-4K)
[![ShowcaseBench](https://img.shields.io/badge/%F0%9F%A4%97_ShowcaseBench-Dataset-fbbf24)](https://huggingface.co/datasets/Justin4AI/ShowcaseBench)

</div>





## 🎬 Teaser Video



https://github.com/user-attachments/assets/dee18f10-94d9-419f-ac2e-636b58062d1c






## About OmniShowcase

**OmniShowcase** generates videos of a specific object from a few multi-view reference images along diverse camera trajectories, up to full 360° orbits. It conditions a Wan2.1 image-to-video model, adapted with lightweight LoRA, on a turntable of surface-normal maps reconstructed from the references, keeping the subject's identity and 3D structure consistent as the viewpoint changes. We also release **Showcase-4K**, a synthesized training corpus spanning twelve camera motions, and **ShowcaseBench**, an evaluation set with source meshes and camera parameters.

## 🚀 Code Release

- ✅ Inference code
- ✅ Training code
- ✅ [Showcase-4K](https://huggingface.co/datasets/Justin4AI/Showcase-4K) (training dataset)
- ✅ [ShowcaseBench](https://huggingface.co/datasets/Justin4AI/ShowcaseBench) (evaluation benchmark)
- ✅ Data generation pipeline ([`data_generation/`](data_generation/README.md))

Give this repo a ⭐ to stay in the loop as each item above goes public.

## 🛠️ Environment Setup

### System Requirements

- **GPU**: about 60 GiB of VRAM for inference and about 110 GiB per GPU for training (480 × 832, 80 frames). Training uses 4 GPUs by default.
- **Python**: 3.10
- **PyTorch**: 2.x, with a build that matches your CUDA version

### Installation

```bash
conda create -n omnishowcase python=3.10 -y
conda activate omnishowcase

# Install PyTorch (choose the index url that matches your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install other dependencies
pip install -r requirements.txt
```

## 📥 Model Weights Download

### 💾 Wan2.1-I2V-14B Pretrained Model

Download [Wan2.1-I2V-14B-480P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) to `checkpoints/pretrained_model/`.

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Wan-AI/Wan2.1-I2V-14B-480P-Diffusers', local_dir='./checkpoints/pretrained_model/Wan2.1-I2V-14B-480P-Diffusers')"
```

### 💾 OmniShowcase LoRA Weights

The LoRA weights will be released on Hugging Face and linked here. Save them to `checkpoints/OmniShowcase/`.

```
checkpoints/
├── pretrained_model/
│   └── Wan2.1-I2V-14B-480P-Diffusers/
└── OmniShowcase/
    └── pytorch_lora_weights.safetensors
```

## 🎥 Inference

### Data Preparation

Example data will be released together with the model weights. To run your own data, prepare a folder with a `metadata.jsonl` file, the reference images, and the normal turntable of each subject:

```
your_dataset/
├── metadata.jsonl
└── my_object/
    ├── normal.mp4            # surface-normal turntable, 25 frames
    └── refs/
        ├── view0.png         # four views of the subject on a white background
        ├── view1.png
        ├── view2.png
        └── view3.png
```

The four views are ideally 90° apart (front, left, back, right), but photos from irregular angles also work.

`metadata.jsonl` has one JSON object per line. Paths are relative to the folder of the file.

```json
{"id": "my_object", "prompt": "...", "normal": "my_object/normal.mp4", "refs": ["my_object/refs/view0.png", "my_object/refs/view1.png", "my_object/refs/view2.png", "my_object/refs/view3.png"]}
```

<details>
<summary><b>Normal turntable</b></summary>

The normal turntable gives the model the 3D shape of the subject. It does not depend on the camera trajectory of the output video.
We reconstruct the subject from the four reference views with [MV-SAM3D](https://arxiv.org/abs/2603.11633), render the reconstruction from 25 evenly spaced views of a full turn at 15° elevation, and convert the rendered depth to surface normals on a white background.
The code for this step is in [`data_generation/`](data_generation/README.md). Set the MV-SAM3D path in `config.sh` and run from that folder, the first two commands in the MV-SAM3D environment:

```bash
source config.sh
python scripts/mvsam3d/build_oc_mvsam3d.py --sample_dir /path/to/your_dataset/my_object
python scripts/mvsam3d/render_depth_only.py --sample_dir /path/to/your_dataset/my_object
python scripts/depth_to_normal.py --sample_dir /path/to/your_dataset/my_object
```

This writes `/path/to/your_dataset/my_object/normal.mp4`.

</details>

<details>
<summary><b>Prompt format</b></summary>

A prompt has an introductory sentence, a description of the subject after `[CONDITION]`, and a description of the scene after `[VIDEO]`. It ends with one sentence that sets the camera trajectory:

```
This video demonstrates a multi-view capture of a <object>, showcasing the object as it rotates and moves across different viewpoints.
[CONDITION] The video starts with <the subject: shape, color, material>.
[VIDEO] The video begins with <the subject in the scene>. <camera sentence>
```

Write the prompt on a single line.

| Motion | Camera sentence |
|---|---|
| Orbit | The camera circles *[amount]* around the object. |
| Helix-Up | The camera circles *[amount]* around the object while rising. |
| Helix-Down | The camera circles *[amount]* around the object while descending. |
| Helix-In | The camera circles *[amount]* around the object while moving closer. |
| Arc-Up | The camera circles partway around the object, rising from eye level to look down on it while moving closer, ending in front, *[framing]*. |
| Arc-Down | The camera starts high above the object and comes down to eye level while circling partway around and moving closer, ending in front, *[framing]*. |
| Arc-In | The camera stays at eye level and circles partway around the object while moving closer, ending in a tight front view, *[framing]*. |
| Truck | The camera glides sideways past the object at eye level, holding its distance as the object sweeps through the frame, *[framing]*. |
| Dolly-In | The camera moves straight toward the object without circling, filling the frame, *[framing]*. |
| Dolly-Out | The camera moves straight back from the object without circling, revealing the space around it, *[framing]*. |
| Zoom-In | The camera stays in place and zooms in, narrowing the field of view, *[framing]*. |
| Zoom-Out | The camera stays in place and zooms out, widening the field of view, *[framing]*. |

- *[amount]*: `a quarter of the way` (90°), `halfway` (180°), `three-quarters of the way` (270°), `all the way` (360°)
- *[framing]*: where the object starts and ends in the frame, for example `with the object held at the center of the frame throughout` or `with the object starting on the left of the frame and settling into the center`. The full list is in the appendix of the paper.

</details>

### Quick Start

```bash
bash scripts/infer.sh your_dataset/metadata.jsonl
```

Results will be saved to `./results/` as 80-frame videos (480 × 832, 30 fps). Existing videos are skipped.

### Custom Inference Configuration

```bash
bash scripts/infer.sh your_dataset/metadata.jsonl results/seed43 --seed 43
```

See `python infer.py --help` for all options.

## 🏋️ Training

### Data Preparation

Training reads the same `metadata.jsonl` format with one more field, `target`, the path of the target video (the first 80 frames are used). Showcase-4K will be released in this format:

```
data/showcase4k/
├── metadata.jsonl
└── samples/
    └── 00000/
        ├── target.mp4
        ├── normal.mp4
        └── refs/view{0,1,2,3}.png
```

### Quick Start

```bash
bash scripts/train.sh
```

This trains a LoRA on Wan2.1-I2V-14B with the setting of the paper: 4 GPUs, a batch size of 1 per GPU, and 33,000 steps (about 5.5 days on four NVIDIA B200 GPUs).
The dataset is encoded once and cached in `./cache`. Checkpoints (about 5 GB each) are saved to `./results/OmniShowcase/` every 1,500 steps. Add `--checkpointing_limit` to keep only the latest ones.

### Custom Training Configuration

```bash
NUM_GPUS=2 bash scripts/train.sh your_dataset/metadata.jsonl results/your_model --batch_size 2
```

See `python finetune.py --help` for all options.

### Resume Training

Run the same command again. Training continues from the last checkpoint in the output folder.

## 🏭 Data Generation

The pipeline that builds Showcase-4K (rendering, scene compositing, reconstruction, VLM gates and captions) is in [`data_generation/`](data_generation/README.md).

## 🙏 Acknowledgements

This project is built upon the following works:

- [Wan2.1](https://github.com/Wan-Video/Wan2.1)
- [MV-SAM3D](https://arxiv.org/abs/2603.11633)

## 📝 Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{ahn2026omnishowcase,
      title={OmniShowcase: Omnidirectional Subject-Consistent Video Generation from Multi-View Images},
      author={Junyeong Ahn and Geonwoo Kim and Kinam Kim and Gihwi Kim and Hoonjin Jung and Hyojin Jang and Jaegul Choo},
      year={2026},
      eprint={2610.35684},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.35684},
}
```
