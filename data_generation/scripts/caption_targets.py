import argparse
import os
import re
from pathlib import Path

import torch
import yaml

import transformers.processing_utils as _tpu
if not hasattr(_tpu, "_validate_images_text_input_order"):
    def _validate_images_text_input_order(images, text):
        def _is_txt(x):
            return isinstance(x, str) or (isinstance(x, (list, tuple)) and x and isinstance(x[0], str))
        if _is_txt(images) and not _is_txt(text):
            return text, images
        return images, text
    _tpu._validate_images_text_input_order = _validate_images_text_input_order

REPO = Path(os.environ.get("PIPE_REPO", str(Path(__file__).resolve().parents[1])))
TARSIER_REPO_DIR = os.environ.get("PIPE_TARS_PP", str(REPO / "ext/tarsier"))
TARSIER_CKPT = os.environ.get("PIPE_TARS_CKPT", "omni-research/Tarsier2-7b-0115")
TARSIER_CFG = os.environ.get("PIPE_TARS_CFG", f"{TARSIER_REPO_DIR}/configs/tarser2_default_config.yaml")

os.chdir(TARSIER_REPO_DIR)

import models.modeling_tarsier
from tasks.utils import load_model_and_processor
from dataset.utils import format_one_sample


SYSTEM_PROMPT = (
    "You are a video annotator for a 3D video generation dataset. "
    "Be observational, factual, and follow the response format exactly."
)

TARGET_PROMPT = """In this video, a 3D object is placed in a real-world scene. Focus your description on the object, where it is placed, the surrounding scene, and any visible action or scene change.

Describe the video in 2 to 3 sentences. The first sentence MUST start with "The video starts with" and contain the object, its placement, and the scene. Follow this structure precisely:

"The video starts with [object: shape, color, material, distinctive features] [placement phrase: e.g., placed on a wooden table / standing on a stone pedestal / resting on a tiled floor] in [scene location with lighting style]. [Optional second/third sentence: brief description of camera motion, scene change, or other notable action visible in the video]."

Example:
"The video starts with a digital watch with a metal bracelet placed on a rusty riveted metal table in a brick-walled loft with warm natural light from arched windows. The camera gradually moves closer to the watch, revealing the textured brick walls and wooden floor in more detail."

Respond ONLY with the description."""

GENERATE_KWARGS = {
    "do_sample": False,
    "max_new_tokens": 512,
    "top_p": 1,
    "temperature": 0,
    "use_cache": True,
}


def caption_one(model, processor, video_path: Path, instruction: str) -> str:
    sample = format_one_sample(str(video_path), instruction)
    sample["messages"].insert(0, {
        "role": "system",
        "content": [{"type": "text", "text": SYSTEM_PROMPT}],
    })
    batch = processor(sample)
    inputs = {k: v.to(model.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    out = model.generate(**inputs, **GENERATE_KWARGS)
    cap = processor.processor.tokenizer.decode(
        out[0][inputs["input_ids"][0].shape[0]:],
        skip_special_tokens=True,
    ).strip()
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--sample_ids_file", default="", help="file with one sample id per line")
    ap.add_argument("--shard", default="", help="'i/n': process every n-th sample starting at i")
    ap.add_argument("--force", action="store_true", help="overwrite existing captions")
    args = ap.parse_args()

    root = Path(args.dataset_root).resolve()
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_"))
    if args.sample_ids_file:
        wanted = {s.strip() for s in Path(args.sample_ids_file).read_text().splitlines() if s.strip()}
        dirs = [d for d in dirs if d.name in wanted]
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        dirs = dirs[si::sn]
    print(f"samples: {len(dirs)}")

    data_cfg = yaml.safe_load(open(TARSIER_CFG))
    model, processor = load_model_and_processor(TARSIER_CKPT, data_config=data_cfg)

    n_ok = n_err = 0
    for d in dirs:
        out = d / "caption_target_structured.txt"
        video = d / "target.mp4"
        if (out.exists() and not args.force) or not video.exists():
            continue
        cat = re.sub(r"_?\([^)]*\)", "", "_".join(d.name.split("_")[1:-1])).replace("_", " ").strip()
        hint = (f"The main object in this video is a {cat}. "
                f"Identify the object correctly as a {cat}, and describe it in natural, "
                f"specific terms — its actual color, material, brand, and distinctive features "
                f"as you observe them.\n")
        try:
            out.write_text(caption_one(model, processor, video, hint + TARGET_PROMPT))
            n_ok += 1
        except Exception as e:
            n_err += 1
            print(f"  [err] {d.name}: {e}")
    print(f"done: ok={n_ok} err={n_err}")


if __name__ == "__main__":
    main()
