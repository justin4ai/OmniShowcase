import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

VACE_ROOT = os.environ.get("PIPE_VACE_ROOT")
if not VACE_ROOT:
    sys.exit("set PIPE_VACE_ROOT to the VACE repository (see config.sh)")
sys.path.insert(0, os.path.join(VACE_ROOT, "vace"))
sys.path.insert(0, VACE_ROOT)

import torch
import torchvision
import imageio
from models.wan import WanVace
from models.wan.configs import WAN_CONFIGS, SIZE_CONFIGS


def save_video_h264(video, out_path, fps):
    t = video[None].clamp(-1, 1)
    t = torch.stack([
        torchvision.utils.make_grid(u, nrow=1, normalize=True, value_range=(-1, 1))
        for u in t.unbind(2)
    ], dim=1).permute(1, 2, 3, 0)
    frames = (t * 255).type(torch.uint8).cpu().numpy()
    writer = imageio.get_writer(str(out_path), format="FFMPEG", fps=fps,
                                codec="libx264", quality=8)
    try:
        for f in frames:
            writer.append_data(f)
    finally:
        writer.close()


def setup_logger():
    logging.basicConfig(
        format="[%(asctime)s] [worker] %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )


def process_one(wan_vace, cfg, job, *, frame_num, size, sample_steps,
                guide_scale, sample_shift, sample_solver, device):
    sid = job["sid_full"]
    out_mp4 = Path(job["out_mp4"])
    if out_mp4.exists():
        logging.info(f"[skip-exist] {sid}")
        return "skip"

    sv = Path(job["src_video"]); sm = Path(job["src_mask"])
    if not sv.exists() or not sm.exists():
        logging.info(f"[skip-no-src] {sid}")
        return "skip"

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(out_mp4.stem + ".partial.mp4")
    if tmp_mp4.exists():
        tmp_mp4.unlink()
    t0 = time.time()
    try:
        src_video, src_mask, src_ref = wan_vace.prepare_source(
            [str(sv)], [str(sm)], [None],
            frame_num, SIZE_CONFIGS[size], device,
        )
        video = wan_vace.generate(
            job["prompt"], src_video, src_mask, src_ref,
            size=SIZE_CONFIGS[size],
            frame_num=frame_num,
            shift=sample_shift,
            sample_solver=sample_solver,
            sampling_steps=sample_steps,
            guide_scale=guide_scale,
            seed=int(job["seed"]),
            n_prompt=job.get("negative_prompt", ""),
            offload_model=False,
        )
        save_video_h264(video, tmp_mp4, cfg.sample_fps)
        sz = tmp_mp4.stat().st_size if tmp_mp4.exists() else 0
        if sz < 10_000:
            raise RuntimeError(f"encoded file is too small: {sz}B")
        os.replace(tmp_mp4, out_mp4)
        elapsed = time.time() - t0
        logging.info(f"[OK] {sid} seed={job['seed']} CFG={guide_scale} ({elapsed:.0f}s) → {out_mp4.name}")
        return "ok"
    except Exception as e:
        logging.error(f"[FAIL] {sid}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        return "fail"


def main():
    setup_logger()
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs_json", required=True)
    ap.add_argument("--ckpt_dir", default="models/Wan2.1-VACE-14B")
    ap.add_argument("--size", default="480p")
    ap.add_argument("--frame_num", type=int, default=81)
    ap.add_argument("--sample_steps", type=int, default=40)
    ap.add_argument("--sample_shift", type=float, default=16.0)
    ap.add_argument("--sample_solver", default="unipc")
    ap.add_argument("--guide_scale", type=float, default=7.5)
    args = ap.parse_args()

    cwd = os.getcwd()
    if not cwd.endswith("VACE"):
        os.chdir(VACE_ROOT)
        logging.info(f"chdir → {VACE_ROOT}")

    jobs = json.loads(Path(args.jobs_json).read_text())
    logging.info(f"loaded {len(jobs)} jobs from {args.jobs_json}")
    logging.info(f"GPU (CUDA_VISIBLE_DEVICES)={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
    logging.info(f"config: size={args.size} frames={args.frame_num} "
                 f"steps={args.sample_steps} CFG={args.guide_scale} shift={args.sample_shift}")

    cfg = WAN_CONFIGS["vace-14B"]
    t_init = time.time()
    logging.info("Initializing WanVace ...")
    wan_vace = WanVace(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=True,
    )
    logging.info(f"WanVace initialized in {time.time() - t_init:.0f}s")

    counts = {"ok": 0, "skip": 0, "fail": 0}
    t_start_loop = time.time()
    for i, job in enumerate(jobs, 1):
        logging.info(f"[{i}/{len(jobs)}] {job['sid_full']} seed={job['seed']}")
        status = process_one(
            wan_vace, cfg, job,
            frame_num=args.frame_num,
            size=args.size,
            sample_steps=args.sample_steps,
            guide_scale=args.guide_scale,
            sample_shift=args.sample_shift,
            sample_solver=args.sample_solver,
            device=0,
        )
        counts[status] += 1
        if i % 10 == 0 or i == len(jobs):
            elapsed_h = (time.time() - t_start_loop) / 3600
            rate = counts["ok"] / max(elapsed_h, 0.01)
            remaining = len(jobs) - i
            eta_h = remaining / max(rate, 0.01) if rate else 0
            logging.info(f"  progress: ok={counts['ok']} skip={counts['skip']} fail={counts['fail']}  "
                         f"({rate:.1f}/h, ETA {eta_h:.1f}h for {remaining} remaining)")

    logging.info(f"DONE: {counts['ok']} ok, {counts['skip']} skipped, {counts['fail']} failed")


if __name__ == "__main__":
    main()
