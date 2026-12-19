import argparse
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np

SMOOTH_SIGMA = 1.5
BG_RGB = (255, 255, 255)
OUT_H, OUT_W, FPS = 480, 832, 8


def depth_to_normal_rgb(depth: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    d = depth.astype(np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    valid_mask = (d > 0) & np.isfinite(d)

    d_for_grad = d.copy()
    if valid_mask.any():
        d_for_grad[~valid_mask] = float(d[valid_mask].mean())
    else:
        d_for_grad[:] = 1.0
    if SMOOTH_SIGMA > 0:
        d_for_grad = cv2.GaussianBlur(d_for_grad, (0, 0), SMOOTH_SIGMA)

    dx = cv2.Scharr(d_for_grad, cv2.CV_32F, 1, 0) / 32.0
    dy = cv2.Scharr(d_for_grad, cv2.CV_32F, 0, 1) / 32.0
    if valid_mask.any():
        grad_mag = np.sqrt(dx ** 2 + dy ** 2)[valid_mask]
        scale = max(grad_mag.mean() * 2.0, 1e-4)
        nx, ny = -dx / scale, -dy / scale
    else:
        nx, ny = -dx, -dy
    nz = np.ones_like(dx)
    norm = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2) + 1e-8
    nx, ny, nz = nx / norm, ny / norm, nz / norm

    rgb = np.stack([(nx + 1) * 0.5, (ny + 1) * 0.5, (nz + 1) * 0.5], axis=-1)
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    bg = np.array(BG_RGB, dtype=np.uint8)
    rgb[~valid_mask] = bg
    rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return rgb


def write_h264_mp4(out_path: str, arr: np.ndarray, fps: int):
    import imageio.v3 as iio
    try:
        iio.imwrite(out_path, arr, plugin="FFMPEG", fps=fps, codec="libx264",
                    pixelformat="yuv420p",
                    ffmpeg_params=["-profile:v", "main", "-movflags", "+faststart"])
    except Exception:
        iio.imwrite(out_path, arr, plugin="pyav", fps=fps, codec="libx264",
                    out_pixel_format="yuv420p")


def find_depth_exrs(sample_dir: Path):
    for sub in (sample_dir / "mvsam3d" / "depth" / "exr",
                sample_dir / "mvsam3d" / "depth"):
        exrs = sorted(sub.glob("depth_*.exr"))
        if exrs:
            return exrs
    return []


def process_sample(args):
    sid, sample_dir, out_path, out_h, out_w, fps = args
    sample_dir = Path(sample_dir)
    out_path = Path(out_path)

    if out_path.exists() and out_path.stat().st_size > 1024:
        return f"skip-exists {sid}"

    exr_files = find_depth_exrs(sample_dir)
    if not exr_files:
        return f"WARN {sid}: no depth_*.exr under {sample_dir}/mvsam3d/depth[/exr]"

    frames = []
    for p in exr_files:
        d = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if d is None:
            return f"ERR {sid}: failed to read {p.name}"
        frames.append(depth_to_normal_rgb(d, out_h, out_w))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(frames, dtype=np.uint8)
    write_h264_mp4(str(out_path), arr, fps)
    return f"ok {sid} ({len(frames)} frames)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_dir", type=Path)
    ap.add_argument("--ds", type=Path)
    ap.add_argument("--sids_file", type=Path)
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 2) // 2)))
    a = ap.parse_args()

    if a.sample_dir:
        dirs = [a.sample_dir]
    elif a.ds and a.sids_file:
        dirs = [a.ds / ln.strip() for ln in open(a.sids_file) if ln.strip()]
    else:
        ap.error("give --sample_dir, or --ds with --sids_file")
    jobs = [(d.name, str(d), str(d / "normal.mp4"), OUT_H, OUT_W, FPS) for d in dirs]
    print(f"[job] {len(jobs)} samples, workers={a.workers}")

    ok = bad = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process_sample, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs)):
            msg = fut.result()
            if msg.startswith(("ok", "skip")):
                ok += 1
            else:
                bad += 1
                print(f"  {msg}")
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"  [{i+1}/{len(jobs)}] ok={ok} failed={bad}")

    print(f"\n-> saved: normal.mp4 in each sample folder ({ok} ok, {bad} failed)")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
