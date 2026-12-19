import argparse, os, glob
import numpy as np
from PIL import Image
import imageio.v2 as imageio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asset")
    ap.add_argument("frames_dir")
    ap.add_argument("--output_base", default="output/prep")
    ap.add_argument("--mask_color", type=int, default=128, help="bg fill in src_video")
    ap.add_argument("--alpha_threshold", type=int, default=128, help="alpha > thresh => preserve")
    ap.add_argument("--fps", type=int, default=24)
    args = ap.parse_args()

    frame_paths = sorted(glob.glob(os.path.join(args.frames_dir, "frame_*.png")))
    assert frame_paths, f"no frames in {args.frames_dir}"
    print(f"[load] {len(frame_paths)} frames from {args.frames_dir}")

    out_dir = os.path.join(args.output_base, args.asset)
    os.makedirs(out_dir, exist_ok=True)
    src_video_path = os.path.join(out_dir, "src_video.mp4")
    src_mask_path  = os.path.join(out_dir, "src_mask.mp4")

    writer_video = imageio.get_writer(src_video_path, fps=args.fps, codec="libx264",
                                       quality=8, pixelformat="yuv420p", macro_block_size=1)
    writer_mask  = imageio.get_writer(src_mask_path,  fps=args.fps, codec="libx264",
                                       quality=8, pixelformat="yuv420p", macro_block_size=1)

    for fp in frame_paths:
        img = np.array(Image.open(fp))
        assert img.shape[-1] == 4, f"expected RGBA, got shape {img.shape} for {fp}"
        rgb, alpha = img[..., :3], img[..., 3]

        bool_obj = alpha > args.alpha_threshold
        mask = np.where(bool_obj, 0, 255).astype(np.uint8)
        mask_rgb = np.stack([mask, mask, mask], axis=-1)

        src_rgb = rgb.copy()
        src_rgb[~bool_obj] = args.mask_color

        writer_video.append_data(src_rgb)
        writer_mask.append_data(mask_rgb)

    writer_video.close()
    writer_mask.close()
    print(f"[done] {src_video_path}")
    print(f"[done] {src_mask_path}")


if __name__ == "__main__":
    main()
