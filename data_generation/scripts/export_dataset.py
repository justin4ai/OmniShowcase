import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from traj_categories import caption_phrase, motion_of, trajectory_label

REPO = Path(os.environ.get("PIPE_REPO", str(Path(__file__).resolve().parents[1])))
PIPE_OUT = Path(os.environ.get("PIPE_OUT", str(REPO / "output")))

PHOTO_PREFIX = ("[MVVideo] Photorealistic real camera footage with natural lighting "
                "and realistic textures. ")
BLENDER_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def subject_x(K, RT):
    p = (BLENDER_TO_OPENCV @ RT) @ np.array([0.0, 0.0, 0.3, 1.0])
    u = K @ p[:3]
    return u[0] / u[2]


def export_sample(sid, s, ds, renders, out_dir):
    src = ds / sid
    cfg = json.load(open(renders / sid / "config.json"))
    cam = np.load(renders / sid / "cameras.npz")
    mode, fs, fe = cfg["cam_mode"], cfg.get("frame_start") or "", cfg.get("frame_end") or ""
    if motion_of(mode) == "Truck":
        moves_right = subject_x(cam["K"][0], cam["RT"][0]) < subject_x(cam["K"][-1], cam["RT"][-1])
        fs, fe = ("L", "R") if moves_right else ("R", "L")
    group, motion, label = trajectory_label(mode, fs, fe)

    body = (src / "caption_target_structured.txt").read_text(encoding="utf-8").strip()
    if not body:
        raise ValueError("empty caption")
    traj = caption_phrase(mode, fs, fe)
    prompt = PHOTO_PREFIX + (body if body.endswith(traj) else f"{body} {traj}")

    refs = [src / "multiview" / f"view{i}.png" for i in range(4)]
    for f in [src / "target.mp4", src / "normal.mp4", *refs]:
        if not f.exists():
            raise FileNotFoundError(f)
    (out_dir / "refs").mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "target.mp4", out_dir / "target.mp4")
    shutil.copy(src / "normal.mp4", out_dir / "normal.mp4")
    for i, r in enumerate(refs):
        shutil.copy(r, out_dir / "refs" / f"view{i}.png")
    np.savez(out_dir / "cameras.npz", K=cam["K"], RT=cam["RT"], trajectory=label,
             n_frames=cam["n_frames"], fps=cam["fps"], image_size=cam["image_size"],
             target_diag=cam["target_diag"], cam_dist_factor=cam["cam_dist_factor"])
    return ({"object_name": s["cat_short"], "group": group, "motion": motion, "trajectory": label,
             "prompt": prompt},
            {"asset_source": s.get("asset_source", "objaverse"), "asset_id": s.get("uid", s["uid8"])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", required=True, help="batch names under $PIPE_OUT/dataset")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    rows, n_skip = [], 0
    for batch in a.batches:
        ds = PIPE_OUT / "dataset" / batch
        renders = PIPE_OUT / "renders" / batch
        manifest = {s["sid_full"]: s for s in json.load(open(ds / "_run/manifest.json"))["samples"]}
        sids = [ln.strip() for ln in open(ds / "_run/final_pass.txt") if ln.strip()]
        print(f"[{batch}] {len(sids)} samples")
        for sid in sids:
            sample_id = f"{len(rows):05d}"
            rel = f"samples/{sample_id}"
            try:
                meta, asset = export_sample(sid, manifest[sid], ds, renders, a.out / rel)
            except Exception as e:
                print(f"  [skip] {sid}: {e}")
                shutil.rmtree(a.out / rel, ignore_errors=True)
                n_skip += 1
                continue
            rows.append({"id": sample_id, **meta,
                         "target": f"{rel}/target.mp4", "normal": f"{rel}/normal.mp4",
                         "refs": [f"{rel}/refs/view{i}.png" for i in range(4)],
                         "cameras": f"{rel}/cameras.npz", **asset})

    with open(a.out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{len(rows)} samples, {n_skip} skipped")
    print(f"-> saved: {a.out / 'metadata.jsonl'}")


if __name__ == "__main__":
    main()
