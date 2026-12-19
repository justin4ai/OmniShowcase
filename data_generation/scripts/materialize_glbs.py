import json, glob, os, argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cat_pool", required=True)
ap.add_argument("--obj_root", default="data/objects")
ap.add_argument("--cache", default=os.path.expanduser("~/.objaverse/hf-objaverse-v1/glbs"))
a = ap.parse_args()

pool = json.load(open(a.cat_pool)).get("cat_pool", {})
made, exist, miss = 0, 0, []
for cat, items in pool.items():
    for it in items:
        uid, uid8 = it["uid"], it["uid8"]
        hits = glob.glob(f"{a.cache}/*/{uid}.glb")
        if not hits:
            miss.append((cat, uid8)); continue
        dst_dir = Path(f"{a.obj_root}/{cat}/{uid8}"); dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{uid8}.glb"
        if dst.is_symlink() or dst.exists(): exist += 1
        else: os.symlink(hits[0], dst); made += 1
print(f"[materialize_glbs] new={made} existing={exist} missing={len(miss)} → {a.obj_root}")
for m in miss[:10]: print("  MISS:", m)
