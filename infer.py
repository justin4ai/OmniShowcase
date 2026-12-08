import argparse
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan
from diffusers.utils import export_to_video
from transformers import CLIPVisionModel

from core.pipeline import OmniShowcasePipeline
from core.utils import load_metadata, load_video


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OmniShowcase inference", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model_path", default="checkpoints/pretrained_model/Wan2.1-I2V-14B-480P-Diffusers")
    p.add_argument("--lora_path", default="checkpoints/OmniShowcase", help="folder that contains pytorch_lora_weights.safetensors")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--metadata", required=True, help="metadata.jsonl with id, prompt, normal and refs")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--normal_frames", type=int, default=25)
    p.add_argument("--target_frames", type=int, default=80)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale_text", type=float, default=5.0)
    p.add_argument("--guidance_scale_ref", type=float, default=5.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_pipeline(model_path: str, lora_path: str) -> OmniShowcasePipeline:
    pipe = OmniShowcasePipeline.from_pretrained(
        model_path,
        vae=AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32),
        image_encoder=CLIPVisionModel.from_pretrained(model_path, subfolder="image_encoder", torch_dtype=torch.float32),
        torch_dtype=torch.bfloat16,
    )
    pipe.load_lora_weights(lora_path, weight_name="pytorch_lora_weights.safetensors")
    return pipe.to("cuda")


def main() -> None:
    args = parse_args()
    samples = load_metadata(args.metadata)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in samples if not (output_dir / f"{s['id']}.mp4").exists()]
    print(f"{len(todo)} of {len(samples)} samples to generate (existing outputs are skipped)")
    if not todo:
        return
    pipe = load_pipeline(args.model_path, args.lora_path)

    for i, s in enumerate(todo):
        path = output_dir / f"{s['id']}.mp4"
        print(f"[{i + 1}/{len(todo)}] {path}")
        normal_video = load_video(s["normal"], args.normal_frames, args.height, args.width)
        frames = pipe(
            prompt=s["prompt"],
            normal_video=normal_video,
            ref_images=s["refs"],
            height=args.height,
            width=args.width,
            num_target_frames=args.target_frames,
            num_inference_steps=args.num_inference_steps,
            guidance_scale_text=args.guidance_scale_text,
            guidance_scale_ref=args.guidance_scale_ref,
            generator=torch.Generator().manual_seed(args.seed),
        ).frames[0]
        export_to_video(list(frames), str(path), fps=args.fps)


if __name__ == "__main__":
    main()
