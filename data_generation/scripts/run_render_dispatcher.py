import os, sys, json, argparse, subprocess
from multiprocessing import Pool

BLENDER        = os.environ.get("PIPE_BLENDER", "blender")
RENDER_SCRIPT  = "render_oc.py"
HDRI_DIR       = os.environ.get("PIPE_HDRI_DIR", "assets/hdri_extra")
OBJECTS_ROOT   = "data/objects"
OUTPUT_BASE    = os.environ.get("PIPE_OUT", "output") + "/renders/default"
FFMPEG         = os.environ.get('PIPE_FFMPEG', 'ffmpeg')

def resolve_glb(objects_root, cat, uid8):
    for r in [x.strip() for x in objects_root.split(",")]:
        for cand in (f"{r}/{cat}/{uid8}/{uid8}.glb", f"{r}/{cat}/{uid8}.glb"):
            if os.path.exists(cand):
                return cand
    return None


def render_one(job):
    s = job["sample"]
    gpu = job["gpu"]
    out_base = job.get("output_base", OUTPUT_BASE)
    objects_root = job.get("objects_root", OBJECTS_ROOT)
    sample_id = s["sample_id"]
    cat = s["cat_short"]
    uid8 = s["uid8"]
    glb_cat = s.get("glb_cat") or cat
    sid_full = f"{sample_id}_{cat}_{uid8}"
    out_dir   = f"{out_base}/{sid_full}"
    final_mp4 = f"{out_dir}/{sid_full}.mp4"

    if os.path.exists(final_mp4):
        return ("skip", sid_full)

    asset = resolve_glb(objects_root, glb_cat, uid8)
    hdri  = f"{HDRI_DIR}/{s['hdri']}_2k.exr"
    if not asset: return ("err", f"{sid_full}: asset missing in {objects_root}")
    if not os.path.exists(hdri):  return ("err", f"{sid_full}: hdri missing {hdri}")

    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    cmd = [
        BLENDER, "--background", "--python", RENDER_SCRIPT, "--",
        "--asset", asset, "--output_dir", out_dir, "--hdri", hdri,
        "--samples", "64", "--bg_transparent",
        "--cam_mode", s["traj"],
        "--resolution_x", "832", "--resolution_y", "480",
        "--num_frames", "81", "--fps", "16",
        "--cam_dist_factor", str(s["cam_dist_factor"]),
        "--norm_mode", s.get("norm_mode", "max_extent"),
    ]
    if s.get("front_az_deg") is not None:
        cmd += ["--front_az_deg", str(s["front_az_deg"])]
    if s.get("cam_dir") is not None:
        cmd += ["--cam_dir", str(s["cam_dir"])]
    if s.get("frame_start"):
        cmd += ["--frame_start", str(s["frame_start"])]
    if s.get("frame_end"):
        cmd += ["--frame_end", str(s["frame_end"])]
    with open(f"{out_dir}/render.log", "w") as lf:
        r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        return ("err", f"{sid_full}: render rc={r.returncode}, see {out_dir}/render.log")

    frames_dir = f"{out_dir}/frames"
    if not os.path.isdir(frames_dir):
        return ("err", f"{sid_full}: no frames after render")

    ff = [FFMPEG, "-y", "-framerate", "16",
          "-i", f"{frames_dir}/frame_%04d.png",
          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
          final_mp4]
    r2 = subprocess.run(ff, capture_output=True, text=True)
    if r2.returncode != 0:
        return ("err", f"{sid_full}: ffmpeg rc={r2.returncode}")
    return ("ok", sid_full)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gpus", default="0 1")
    ap.add_argument("--per_gpu", type=int, default=1, help="processes per GPU")
    ap.add_argument("--output_base", default=OUTPUT_BASE, help="output dir for renders")
    ap.add_argument("--objects_root", default=OBJECTS_ROOT,
                    help=f"glb root, comma-separated for several (default: {OBJECTS_ROOT})")
    ap.add_argument("--picks_file", default=None,
                    help='only render these samples: json {"sids": [sid_full, ...]}')
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    all_samples = manifest["samples"]
    samples = all_samples
    if args.picks_file:
        keep = set(json.load(open(args.picks_file))["sids"])
        before = len(samples)
        samples = [s for s in samples if s["sid_full"] in keep]
        print(f"[picks] {args.picks_file}: {before} -> {len(samples)} samples")
    print(f"manifest: {len(all_samples)} total, rendering {len(samples)} samples")

    objects_roots = [r.strip() for r in args.objects_root.split(",")]
    missing = []
    for s in samples:
        cat, uid8 = s["cat_short"], s["uid8"]
        glb_cat = s.get("glb_cat") or cat
        if not resolve_glb(args.objects_root, glb_cat, uid8):
            missing.append(f"{s['sample_id']}_{cat}_{uid8}")
    if missing:
        print(f"\nPRE-FLIGHT FAIL: {len(missing)} sample(s) missing glb in any of {objects_roots}")
        for m in missing[:20]: print(f"  {m}")
        if len(missing) > 20: print(f"  ... +{len(missing)-20} more")
        sys.exit(1)
    print(f"[pre-flight] all {len(samples)} glbs found ")

    gpu_list = [int(x) for x in args.gpus.split()]
    workers = [g for g in gpu_list for _ in range(args.per_gpu)]
    n_workers = len(workers)
    print(f"using {len(gpu_list)} GPUs × {args.per_gpu} per_gpu = {n_workers} workers")

    jobs = [{"sample": s, "gpu": workers[i % n_workers], "output_base": args.output_base,
             "objects_root": args.objects_root}
            for i, s in enumerate(samples)]

    counters = {"ok": 0, "skip": 0, "err": 0}
    errors = []
    with Pool(n_workers) as pool:
        for status, msg in pool.imap_unordered(render_one, jobs):
            counters[status] += 1
            done = sum(counters.values())
            print(f"[{done:>3}/{len(jobs)}] [{status}] {msg}", flush=True)
            if status == "err":
                errors.append(msg)

    print(f"\n=== DONE === ok={counters['ok']} skip={counters['skip']} err={counters['err']}")
    if errors:
        print("\nErrors:")
        for e in errors[:10]: print(f"  {e}")

if __name__ == "__main__":
    main()
