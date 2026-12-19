import argparse
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(os.environ.get("PIPE_REPO", str(Path(__file__).resolve().parents[2])))
DATASET_BASE = Path(os.environ.get("PIPE_OUT", str(REPO/"output"))) / "dataset"
BUILD_SCRIPT = REPO / "scripts/mvsam3d/build_oc_mvsam3d.py"
PYTHON = os.environ.get('PIPE_MVSAM', 'python')

N_VIEWS = 4


def has_multiview(sample_dir: Path) -> bool:
    return all((sample_dir / "multiview" / f"view{i}.png").exists() for i in range(N_VIEWS))


def has_outputs(sample_dir: Path) -> bool:
    return (sample_dir / "cond_mvsam3d.mp4").exists()


def parse_sid(sid_full: str):
    return sid_full.split("_", 1)[0] if "_" in sid_full else sid_full


def collect_picks(picks_file):
    if not picks_file:
        return None
    sids = set(json.load(open(picks_file))["sids"])
    print(f"[picks] {picks_file}: {len(sids)} sids")
    return sids


def process_one(job):
    sample_dir = Path(job["sample_dir"])
    gpu = job["gpu"]
    sid_full = sample_dir.name

    if has_outputs(sample_dir):
        return ("skip", sid_full)

    log_dir = sample_dir / "mvsam3d"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "dispatcher.log"

    cmd = [
        PYTHON, str(BUILD_SCRIPT),
        "--sample_dir", str(sample_dir),
        "--gpu", str(gpu),
    ]
    env = os.environ.copy()

    try:
        with open(log_path, "w") as lf:
            r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            return ("err", f"{sid_full}: rc={r.returncode} (see {log_path})")
        return ("ok", sid_full)
    except Exception as e:
        return ("err", f"{sid_full}: exception {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--gpus", default="0 1 2",
                    help='space-sep GPU ids (e.g. "0 1 2")')
    ap.add_argument("--per_gpu", type=int, default=2,
                    help="processes per GPU")
    ap.add_argument("--picks_file", type=str, default=None,
                    help="{'sids': [...]} restricting the samples")
    ap.add_argument("--align_gpu", default=None,
                    help="GPU for front alignment (default: first of --gpus)")
    ap.add_argument("--thumb_dir", default=os.environ.get("PIPE_THUMB_DIR", str(Path(os.environ.get("PIPE_OUT", str(REPO/"output"))) / "thumbnails")),
                    help="Objaverse thumbnails used as the front reference")
    args = ap.parse_args()

    keep_sids = collect_picks(args.picks_file)

    batch_dir = DATASET_BASE / args.batch
    if not batch_dir.exists():
        raise FileNotFoundError(f"Batch dir missing: {batch_dir}")

    unaligned = [d for d in batch_dir.iterdir()
                 if d.is_dir() and (d / "multiview" / "view0.png").exists()
                 and not (d / "multiview" / ".front_aligned").exists()]
    if unaligned:
        align_gpu = args.align_gpu if args.align_gpu is not None else args.gpus.split()[0]
        PY = os.environ.get('PIPE_PY', sys.executable)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(align_gpu)}
        print(f"[align] {len(unaligned)} samples not front-aligned -> auto_align_front (GPU {align_gpu}) ...", flush=True)
        subprocess.run([PY, str(REPO / "scripts/auto_align_front.py"),
                        "--ds", str(batch_dir), "--thumb_dir", args.thumb_dir], env=env)

    all_dirs = sorted(d for d in batch_dir.iterdir() if d.is_dir() and not d.name.startswith("_"))

    samples = []
    skipped = {"no_multiview": 0, "not_picked": 0}
    for d in all_dirs:
        if keep_sids is not None and d.name not in keep_sids and parse_sid(d.name) not in keep_sids:
            skipped["not_picked"] += 1
            continue
        if not has_multiview(d):
            skipped["no_multiview"] += 1
            continue
        samples.append(d)


    print(f"batch={args.batch}: {len(all_dirs)} dirs total")
    print(f"  candidates: {len(samples)} samples (skipped {skipped})")

    if not samples:
        print("nothing to dispatch.")
        return

    gpu_list = [int(x) for x in args.gpus.split()]
    workers = [g for g in gpu_list for _ in range(args.per_gpu)]
    n_workers = len(workers)
    print(f"workers: {len(gpu_list)} GPUs x {args.per_gpu} per_gpu = {n_workers}")

    jobs = [{"sample_dir": str(d), "gpu": workers[i % n_workers]}
            for i, d in enumerate(samples)]

    counters = {"ok": 0, "skip": 0, "err": 0}
    errors = []
    with Pool(n_workers) as pool:
        for status, msg in pool.imap_unordered(process_one, jobs):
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
    print(f"\n-> saved: {batch_dir}/<sid_full>/cond_mvsam3d.mp4")


if __name__ == "__main__":
    main()
