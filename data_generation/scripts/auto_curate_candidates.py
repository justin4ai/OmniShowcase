import os, json, random, argparse, subprocess
from pathlib import Path

REPO             = Path(__file__).resolve().parent.parent
BLENDER          = os.environ.get("PIPE_BLENDER", "blender")
QUICK_RENDER_PY  = str(REPO / "scripts/_quick_albedo_render.py")
_WARM = {"done": False}
OUTPUT_ROOT      = os.path.join(os.environ.get("PIPE_OUT", str(REPO / "output")), "assets/pools/auto_curate")

REJECT_WHITE_RATIO   = 0.97
REJECT_BLACK_RATIO   = 0.50
REJECT_COLOR_VAR_MIN = 0.04
REJECT_BBOX_ASPECT   = 25.0
REJECT_FLATNESS      = 0.2
REJECT_VERTS_MIN     = 500
REJECT_VERTS_MAX     = 2_500_000
REJECT_OBJ_RATIO_MIN = 0.02

def compute_pixel_metrics(png_path):
    from PIL import Image
    import numpy as np
    img = np.asarray(Image.open(png_path).convert("RGB")) / 255.0
    rgb = img.reshape(-1, 3)
    obj_mask = rgb.max(axis=1) < 0.97
    if obj_mask.sum() < 100:
        return {"white_ratio": 1.0, "black_ratio": 0.0, "color_variance": 0.0, "saturation_mean": 0.0,
                "obj_pixel_ratio": float(obj_mask.mean())}
    obj_rgb = rgb[obj_mask]
    white_r = float((rgb.max(axis=1) > 0.97).mean())
    black_r = float((rgb.max(axis=1) < 0.05).mean())
    color_var = float(obj_rgb.std(axis=0).mean())
    rgb_max = obj_rgb.max(axis=1)
    rgb_min = obj_rgb.min(axis=1)
    sat = (rgb_max - rgb_min) / (rgb_max + 1e-6)
    return {
        "white_ratio": white_r,
        "black_ratio": black_r,
        "color_variance": color_var,
        "saturation_mean": float(sat.mean()),
        "obj_pixel_ratio": float(obj_mask.mean()),
    }

def compute_glb_metrics(glb_path):
    import trimesh
    try:
        scene = trimesh.load(glb_path, force="scene")
        verts = sum(int(g.vertices.shape[0]) for g in scene.geometry.values())
        faces = sum(int(g.faces.shape[0])    for g in scene.geometry.values())
        has_tex = False
        for g in scene.geometry.values():
            v = getattr(g, "visual", None)
            mat = getattr(v, "material", None) if v is not None else None
            if mat is not None and (getattr(mat, "image", None) is not None
                                    or getattr(mat, "baseColorTexture", None) is not None):
                has_tex = True; break
        bounds = scene.bounds
        if bounds is not None:
            extents = bounds[1] - bounds[0]
            extents = sorted(extents)
            aspect = extents[2] / max(extents[0], 1e-3)
            flatness = extents[0] / max(extents[1], 1e-3)
        else:
            aspect = -1.0
            flatness = -1.0
        size_mb = round(os.path.getsize(glb_path) / (1024*1024), 2)
        return {"verts": verts, "faces": faces, "size_mb": size_mb,
                "has_texture": bool(has_tex), "bbox_aspect": float(aspect), "flatness": float(flatness)}
    except Exception as e:
        return {"verts": -1, "faces": -1, "size_mb": -1,
                "has_texture": False, "bbox_aspect": -1.0, "flatness": -1.0, "error": str(e)}

def compute_score(m):
    if m.get("white_ratio", 0) > REJECT_WHITE_RATIO:                     return -1.0, "white_out"
    if m.get("black_ratio", 0) > REJECT_BLACK_RATIO:                     return -1.0, "black_out"
    if m.get("obj_pixel_ratio", 0) < REJECT_OBJ_RATIO_MIN:                return -1.0, "no_object"
    if m.get("color_variance", 0) < REJECT_COLOR_VAR_MIN:                return -1.0, "low_variance"
    if m.get("verts", 0) < REJECT_VERTS_MIN:                             return -1.0, "low_verts"
    if m.get("verts", 0) > REJECT_VERTS_MAX:                             return -1.0, "high_verts"
    if m.get("bbox_aspect", 0) > REJECT_BBOX_ASPECT:                     return -1.0, "bad_aspect"
    if 0 <= m.get("flatness", 1.0) < REJECT_FLATNESS:                    return -1.0, "flat_slab"

    score = (
        0.40 * max(0, 1.0 - m.get("white_ratio", 1) - m.get("black_ratio", 1))
        + 0.20 * min(m.get("color_variance", 0) / 0.2, 1.0)
        + 0.15 * min(m.get("saturation_mean", 0) / 0.3, 1.0)
        + 0.10 * (1.0 if m.get("has_texture", False) else 0.0)
        + 0.10 * min(m.get("viewCount", 0) / 500, 1.0)
        + 0.05 * (1.0 if 1000 <= m.get("verts", 0) <= 1_000_000 else 0.5)
    )
    return float(score), "ok"

def curate_one(cat, lvis_d, n_init, n_pick, gpu, output_root):
    print(f"\n=== [{cat}] ===")
    cat_dir = os.path.join(output_root, cat)
    os.makedirs(cat_dir, exist_ok=True)

    if cat not in lvis_d:
        print(f"  ERROR: {cat} not in LVIS")
        return None
    all_uids = lvis_d[cat]
    print(f"  LVIS uids: {len(all_uids)}, sampling {n_init}")

    rng = random.Random(42)
    sample_uids = rng.sample(all_uids, min(n_init, len(all_uids)))

    import objaverse
    ann = objaverse.load_annotations(sample_uids)
    print(f"  Downloading {len(sample_uids)} glbs (cache reused)...")
    glb_paths = objaverse.load_objects(sample_uids)

    candidates = []
    for uid in sample_uids:
        a = ann.get(uid) or {}
        glb = glb_paths.get(uid)
        if not glb or not os.path.exists(glb):
            print(f"  [skip {uid[:8]}] no glb"); continue

        png = os.path.join(cat_dir, f"{uid[:8]}.png")
        if not os.path.exists(png):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            timeout = 120 if _WARM["done"] else 1800
            try:
                r = subprocess.run([BLENDER, "--background", "--python", QUICK_RENDER_PY, "--", glb, png],
                                   env=env, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                print(f"  [skip {uid[:8]}] render timeout (>{timeout}s, large GLB)")
                continue
            _WARM["done"] = True
            if r.returncode != 0 or not os.path.exists(png):
                print(f"  [skip {uid[:8]}] render fail")
                continue

        glb_m       = compute_glb_metrics(glb)
        pix_m       = compute_pixel_metrics(png)
        m = {**glb_m, **pix_m,
             "viewCount": int(a.get("viewCount", 0)),
             "name": (a.get("name") or "")[:60]}
        score, reason = compute_score(m)
        m["score"] = score
        m["reject_reason"] = reason
        m["uid"] = uid; m["uid8"] = uid[:8]
        candidates.append(m)
        print(f"  {uid[:8]}  score={score:>5.2f}  {reason:14s}  white={m['white_ratio']:.2f} cvar={m['color_variance']:.2f} sat={m['saturation_mean']:.2f} v{m.get('verts',-1)}")

    valid = [c for c in candidates if c["score"] >= 0]
    valid.sort(key=lambda x: -x["score"])
    picks = valid[:n_pick]

    json.dump(candidates, open(os.path.join(cat_dir, "_candidates_scored.json"), "w"), indent=2)
    json.dump(picks,      open(os.path.join(cat_dir, "_picks.json"), "w"), indent=2)

    print(f"\n  PICKS ({len(picks)}/{n_pick}):")
    for p in picks: print(f"    {p['uid8']}  score={p['score']:.2f}  {p['name']}")
    print(f"  REJECTED: {len(candidates) - len(valid)}")

    return picks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats",      help="comma-separated LVIS categories (or use --cats_file)")
    ap.add_argument("--cats_file", help="path to file with one cat per line (# = comment)")
    ap.add_argument("--n_init", type=int, default=15, help="random sample per category")
    ap.add_argument("--n_pick", type=int, default=3, help="top picks per category")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--output_root", default=OUTPUT_ROOT)
    args = ap.parse_args()

    if not args.cats and not args.cats_file:
        ap.error("either --cats or --cats_file required")

    import objaverse
    lvis_d = objaverse.load_lvis_annotations()

    if args.cats_file:
        with open(args.cats_file) as f:
            cats = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    else:
        cats = [c.strip() for c in args.cats.split(",") if c.strip()]
    summary = {}
    for cat in cats:
        picks = curate_one(cat, lvis_d, args.n_init, args.n_pick, args.gpu, args.output_root)
        summary[cat] = picks if picks else []

    print("\n=== SUMMARY ===")
    for cat, picks in summary.items():
        print(f"  {cat:20s}  picks={len(picks)}")
        for p in picks:
            print(f"    {p['uid8']}  score={p['score']:.2f}  {p.get('name','')}")

if __name__ == "__main__":
    main()
