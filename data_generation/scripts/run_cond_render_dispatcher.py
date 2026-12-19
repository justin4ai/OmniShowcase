import argparse
import json
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(os.environ.get("PIPE_REPO", Path(__file__).resolve().parent.parent))
BLENDER = os.environ.get("PIPE_BLENDER", "blender")
RENDER_SCRIPT = "render_oc.py"
HDRI_DEFAULT = os.environ.get("PIPE_HDRI", "assets/hdri_extra/photo_studio_01_2k.exr")
OBJECTS_ROOT = "data/objects"
DATASET_BASE = os.environ.get("PIPE_OUT", "output") + "/dataset"

MULTIVIEW_FRAME_INDICES = [0, 6, 12, 18]


def find_glb(objects_root, cat, uid8):
    for root in objects_root.split(","):
        base = REPO / root.strip() / cat
        for cand in (base / uid8 / f"{uid8}.glb", base / f"{uid8}.glb"):
            if cand.exists():
                return cand
    return None


def render_one(job):
    s = job["sample"]
    gpu = job["gpu"]
    batch = job["batch"]
    objects_root = job["objects_root"]
    sid = s["sample_id"]
    cat = s["cat_short"]
    glb_cat = s.get("glb_cat") or cat
    uid8 = s["uid8"]
    sid_full = f"{sid}_{cat}_{uid8}"
    out_dir = REPO / DATASET_BASE / batch / sid_full
    tmp_dir = out_dir / "_ref_render"
    mv_dir = out_dir / "multiview"
    last_view = mv_dir / f"view{len(MULTIVIEW_FRAME_INDICES)-1}.png"

    if last_view.exists():
        return ("skip", sid_full)

    asset = find_glb(objects_root, glb_cat, uid8)
    if asset is None:
        return ("err", f"{sid_full}: asset missing in any of [{objects_root}]")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    mv_dir.mkdir(exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    cmd = [
        BLENDER, "--background", "--python", RENDER_SCRIPT, "--",
        "--asset", str(asset),
        "--output_dir", str(tmp_dir),
        "--hdri", HDRI_DEFAULT,
        "--cam_mode", "orbit_360",
        "--easing", "linear",
        "--orbit_start_deg", "0",
        "--num_frames", "25", "--fps", "8",
        "--resolution_x", "832", "--resolution_y", "480",
        "--samples", "64", "--bg_white",
        "--target_diag", "1.0", "--cam_dist_factor", "2.5",
    ]
    log_file = out_dir / "ref_render.log"
    with open(log_file, "w") as lf:
        r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO))
    if r.returncode != 0:
        return ("err", f"{sid_full}: render rc={r.returncode}, log={log_file}")

    for view_idx, fidx in enumerate(MULTIVIEW_FRAME_INDICES):
        src = tmp_dir / "frames" / f"frame_{fidx:04d}.png"
        if not src.exists():
            return ("err", f"{sid_full}: missing frame_{fidx:04d}.png, log={log_file}")
        shutil.copy(str(src), str(mv_dir / f"view{view_idx}.png"))
    shutil.rmtree(tmp_dir)
    return ("ok", sid_full)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--gpus", default="1 2", help='space-sep GPU ids (e.g. "1 2")')
    ap.add_argument("--per_gpu", type=int, default=4, help="processes per GPU")
    ap.add_argument("--objects_root", default=OBJECTS_ROOT,
                    help=f"glb root, comma-separated for several (default: {OBJECTS_ROOT})")
    ap.add_argument("--align_gpu", default=None, help="GPU for alignment (default: first of --gpus)")
    ap.add_argument("--thumb_dir", default=os.environ.get("PIPE_THUMB_DIR", os.environ.get("PIPE_OUT","output")+"/thumbnails"),
                    help="Objaverse thumbnail dir used as the front reference")
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    all_samples = manifest["samples"]
    samples = all_samples

    print(f"manifest: {len(all_samples)} total, dispatching {len(samples)} samples")

    objects_roots = [r.strip() for r in args.objects_root.split(",")]
    missing = []
    for s in samples:
        cat = s["cat_short"]
        glb_cat = s.get("glb_cat") or cat
        uid8 = s["uid8"]
        if not find_glb(args.objects_root, glb_cat, uid8):
            missing.append(f"{s['sample_id']}_{cat}_{uid8}")
    if missing:
        print(f"\nPRE-FLIGHT FAIL: {len(missing)} sample(s) missing glb in any of {objects_roots}")
        for m in missing[:20]:
            print(f"  {m}")
        if len(missing) > 20:
            print(f"  ... +{len(missing)-20} more")
        sys.exit(1)
    print(f"[pre-flight] all {len(samples)} glbs found across {objects_roots} ")

    gpu_list = [int(x) for x in args.gpus.split()]
    workers = [g for g in gpu_list for _ in range(args.per_gpu)]
    n_workers = len(workers)
    print(f"workers: {len(gpu_list)} GPUs × {args.per_gpu} per_gpu = {n_workers}")

    jobs = [{"sample": s, "gpu": workers[i % n_workers], "batch": args.batch,
             "objects_root": args.objects_root}
            for i, s in enumerate(samples)]

    counters = {"ok": 0, "skip": 0, "err": 0}
    errors = []
    with Pool(n_workers) as pool:
        for status, msg in pool.imap_unordered(render_one, jobs):
            counters[status] += 1
            done = sum(counters.values())
            print(f"[{done:>4}/{len(jobs)}] [{status}] {msg}", flush=True)
            if status == "err":
                errors.append(msg)

    print(f"\n=== DONE === ok={counters['ok']} skip={counters['skip']} err={counters['err']}")
    if errors:
        print("\nFirst 10 errors:")
        for e in errors[:10]:
            print(f"  {e}")

    align_gpu = args.align_gpu if args.align_gpu is not None else args.gpus.split()[0]
    py = os.environ.get("PIPE_PY", sys.executable)
    batch_dir = REPO / DATASET_BASE / args.batch
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(align_gpu)}
    print(f"[align] auto_align_front on {args.batch} (GPU {align_gpu}) ...", flush=True)
    if subprocess.run([py, str(REPO / "scripts/auto_align_front.py"),
                       "--ds", str(batch_dir), "--thumb_dir", args.thumb_dir,
                       "--vlm_fallback"], env=env).returncode != 0:
        print("[align] auto_align_front failed; reference views are not front-aligned", flush=True)

    print(f"\nsaved: {REPO / DATASET_BASE / args.batch}/<sid_full>/")


if __name__ == "__main__":
    main()
