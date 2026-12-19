import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

REPO = Path(os.environ.get("PIPE_REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO/"scripts"))
from scene_bank import assign_scene, cat_type

OUT_MANIFEST = Path(os.environ.get("PIPE_OUT", str(REPO/"output")))/"assets/manifests/orbit.json"

HDRI = "photo_studio_01"
CAM_DIST = {"large": 3.0, "medium": 4.0, "helix_in": 5.0}
TRAJ_WEIGHTS = {
    "orbit_90": 36, "helix_up_90": 9, "helix_down_90": 8, "helix_in_90": 7,
    "orbit_180": 72, "helix_up_180": 18, "helix_down_180": 16, "helix_in_180": 14,
    "orbit_270": 108, "helix_up_270": 27, "helix_down_270": 23, "helix_in_270": 22,
    "orbit_360": 137, "helix_in_360": 53, "helix_up_360": 29, "helix_down_360": 21,
}


def traj_queue(n, rnd):
    total = sum(TRAJ_WEIGHTS.values())
    q = []
    for traj, w in TRAJ_WEIGHTS.items():
        q.extend([traj] * round(w * n / total))
    while len(q) < n:
        q.append("orbit_180")
    del q[n:]
    rnd.shuffle(q)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat_pool", required=True)
    ap.add_argument("--out", default=str(OUT_MANIFEST))
    ap.add_argument("--samples_per_uid", type=int, default=2)
    args = ap.parse_args()
    rnd = random.Random(42)

    cat_pool = json.loads(Path(args.cat_pool).read_text())["cat_pool"]
    print(f"[input] cat_pool: {len(cat_pool)} cat, {sum(len(v) for v in cat_pool.values())} uid")
    new_cats = [c for c in cat_pool if cat_type(c) is None]
    if new_cats:
        print(f"[warn] {len(new_cats)} categories without a type (run classify_new_cats.py): {new_cats[:10]}")

    entries = [(cat, u["uid8"], u["uid"], si)
               for cat in sorted(cat_pool) for u in cat_pool[cat]
               for si in range(args.samples_per_uid)]
    rnd.shuffle(entries)
    trajs = traj_queue(len(entries), rnd)

    nonhelix = [t for t in trajs if not t.startswith("helix_in")]
    sizes = [CAM_DIST["large"]] * (len(nonhelix) // 2) + [CAM_DIST["medium"]] * (len(nonhelix) - len(nonhelix) // 2)
    rnd.shuffle(sizes)
    sizes = iter(sizes)

    samples = []
    for idx, (cat, uid8, uid, si) in enumerate(entries):
        traj = trajs[idx]
        sc = assign_scene(cat, f"{uid8}_{si}")
        sid = f"t{idx+1:04d}"
        samples.append({
            "sample_id": sid, "sid_full": f"{sid}_{cat}_{uid8}",
            "cat_short": cat, "uid8": uid8, "uid": uid,
            "asset_source": "objaverse", "traj": traj, "hdri": HDRI,
            "scene": sc["scene"], "concrete_bg": sc["concrete_bg"],
            "cam_dist_factor": CAM_DIST["helix_in"] if traj.startswith("helix_in") else next(sizes),
            "norm_mode": "max_extent",
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"n_samples": len(samples), "samples": samples}, indent=2, ensure_ascii=False))
    print(f"\n-> saved: {out_path} ({len(samples)} samples)")
    print(f"  trajectories: {dict(Counter(s['traj'] for s in samples))}")
    print(f"  scenes {len({s['scene'] for s in samples})}, categories {len(cat_pool)}")


if __name__ == "__main__":
    main()
