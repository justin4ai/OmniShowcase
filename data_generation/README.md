# Showcase-4K Data Generation

The pipeline used to build **Showcase-4K**. Blender renders a 3D asset along a camera trajectory and from four reference views, VACE composites the render into a scene, MV-SAM3D reconstructs the reference views into the normal turntable, and VLM gates (G1, G2, G3) decide which samples are kept.

| Stage | Step | Script |
|---|---|---|
| Assets | Objaverse candidates, G1 asset check, orbit manifest | `scripts/run_phase0.sh`, `render_multiview_4.py` |
| 1 to 3 | Target render, four reference views, inpainting inputs | `render_oc.py` |
| 4 to 5 | Scene compositing with VACE-14B | `scripts/v2v_persistent_worker.py` |
| 6 | G2: video check | `scripts/curation/vlm/gate_e2e.py` |
| 7 to 8 | MV-SAM3D reconstruction, G3: reconstruction check | `scripts/mvsam3d/run_mvsam3d_dispatcher.py` |
| 9 | Tarsier2 captions | `scripts/caption_targets.py` |
| 10 | Normal turntable | `scripts/depth_to_normal.py` |
| 11 | Export in the Showcase-4K layout | `scripts/export_dataset.py` |

Gate rubrics are in `scripts/curation/vlm/rubrics.py`, trajectories in `scripts/traj_categories.py`, scenes in `scripts/scene_bank.json`.

## 🛠️ Setup

```bash
conda create -n showcase-data python=3.10 -y && conda activate showcase-data
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install decord flash-attn --no-build-isolation
pip install wan@git+https://github.com/Wan-Video/Wan2.1
bash scripts/download_hdris.sh
```

Get the following and set their paths in `config.sh`. MV-SAM3D and Tarsier2 run in their own environments (`PIPE_MVSAM`, `PIPE_TARS`), each set up as its repository describes.

| Component | Source |
|---|---|
| Blender 5.1 | [blender.org](https://www.blender.org/download/) |
| VACE, Wan2.1-VACE-14B | [ali-vilab/VACE](https://github.com/ali-vilab/VACE), [Wan-AI/Wan2.1-VACE-14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) |
| MV-SAM3D | [devinli123/MV-SAM3D](https://github.com/devinli123/MV-SAM3D), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) |
| Tarsier2 | [bytedance/tarsier](https://github.com/bytedance/tarsier), [Tarsier2-7b](https://huggingface.co/omni-research/Tarsier2-7b-0115) |

The gates call Gemini 2.5 Flash through an OpenAI-compatible endpoint with your own key:

```bash
export GEMINI_API_KEY=<your key>
# other providers: export VLM_BASE_URL=<url> VLM_API_KEY=<key>
```

## 🚀 Usage

```bash
# orbit trajectories (LVIS categories, one per line)
bash scripts/run_phase0.sh --cats_file examples/cats.txt --gpu 0 --with_g1
bash run_pipeline.sh --batch orbit --manifest output/assets/manifests/orbit.json --gpus "0 1 2 3"

# extended trajectories (arc, truck, dolly, zoom)
bash run_extended.sh --batch extended --n 1300 --gpus "0 1 2 3" --cat_pool output/assets/cat_pool_g1.json
```

- Categories missing from `scripts/category_types.json` are added with `python scripts/classify_new_cats.py --cat_pool <pool>`.
- Real-scan assets can be added to the extended run with `--real_pool real.json`: `{"bowl": [{"source": "dtc", "uid8": "a1b2c3d4", "glb": "/path/to/bowl.glb", "front_az_deg": 270}]}`.
- `--from <stage>` resumes a run and `--only <stage>` runs one stage.

Each run exports the kept samples to `output/export/<batch>/` in the Showcase-4K layout (`metadata.jsonl`, `samples/<id>/`), which `finetune.py` reads directly. To train on several runs together:

```bash
python scripts/export_dataset.py --batches orbit extended --out output/export/all
```

## 📄 License

Apache 2.0. VACE, Wan2.1, MV-SAM3D, Depth Anything 3, Tarsier2 and the 3D assets keep their own licenses.
