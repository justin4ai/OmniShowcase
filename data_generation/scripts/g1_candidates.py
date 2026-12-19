import argparse, json, glob, os, sys, subprocess
from pathlib import Path

REPO = Path(os.environ.get("PIPE_REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO / "scripts/curation"))
from vlm.g1_asset import judge as g1_judge
from common.io_utils import vlm_client, call_cost

BL = os.environ.get("PIPE_BLENDER", "blender")
MV4 = str(REPO / "render_multiview_4.py")
HDRI = os.environ.get("PIPE_HDRI", "assets/hdri_extra/photo_studio_01_2k.exr")


def render_4views(glb, out_dir, gpu):
    if all((out_dir / f"view{i}.png").exists() for i in range(4)):
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    subprocess.run([BL, "--background", "--python", MV4, "--",
                    "--asset", str(glb), "--output_dir", str(out_dir),
                    "--hdri", HDRI,
                    "--resolution_x", "832", "--resolution_y", "480", "--samples", "64"],
                   env=env, cwd=str(REPO), capture_output=True)
    return all((out_dir / f"view{i}.png").exists() for i in range(4))


def main():
    ap = argparse.ArgumentParser()
    out_root = os.environ.get("PIPE_OUT", str(REPO / "output"))
    ap.add_argument("--pool_root", default=f"{out_root}/assets/pools/auto_curate")
    ap.add_argument("--cand_mv", default=f"{out_root}/assets/pools/g1_multiview",
                    help="where the candidate four-view renders are cached")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--model", default="gemini-2.5-flash")
    a = ap.parse_args()

    import objaverse
    client = vlm_client()
    pool, cost, nkeep, nrej, nerr = {}, 0.0, 0, 0, 0

    for pf in sorted(glob.glob(f"{REPO / a.pool_root}/*/_picks.json")):
        cat = os.path.basename(os.path.dirname(pf))
        picks = [p for p in json.load(open(pf))
                 if p.get("uid8") and p.get("reject_reason", "ok") == "ok"]
        kept = []
        for p in picks:
            uid, uid8 = p["uid"], p["uid8"]
            glb = objaverse.load_objects([uid]).get(uid)
            if not glb:
                nerr += 1; continue
            mvdir = REPO / a.cand_mv / cat / uid8
            if not render_4views(glb, mvdir, a.gpu):
                nerr += 1; continue
            views = [str(mvdir / f"view{i}.png") for i in range(4)]
            sid = f"a0001_{cat}_{uid8}"
            j, pin, pout = g1_judge(client, a.model, sid, views)
            cost += call_cost(a.model, pin, pout)
            if j.get("is_qualified_score") == 1:
                kept.append({"uid8": uid8, "uid": uid, "name": p["name"], "score": p["score"]}); nkeep += 1
            else:
                nrej += 1
        if kept:
            pool[cat] = kept
        print(f"  {cat:22s} keep {len(kept)}/{len(picks)}", flush=True)

    (REPO / a.out).write_text(json.dumps({"cat_pool": pool}, indent=1, ensure_ascii=False))
    print(f"\nG1: qualified {nkeep}, rejected {nrej}, err {nerr}, cost ${cost:.3f}")
    print(f"→ saved: {a.out}  ({len(pool)} cat)  → build_final_manifest --cat_pool {a.out}")


if __name__ == "__main__":
    main()
