import argparse, hashlib, json, os, random, sys
from pathlib import Path

REPO = Path(os.environ.get("PIPE_REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO / "scripts"))
import traj_categories as T
from scene_bank import CAT_TYPES, LOCATIONS, assemble, compatible_locations

OUT_DIR = Path(os.environ.get("PIPE_OUT", str(REPO / "output"))) / "assets/manifests"
OBJECTS_ROOT = REPO / os.environ.get("PIPE_OBJ_ROOT", "data/objects")
HDRI_DIR = REPO / Path(os.environ.get("PIPE_HDRI", "assets/hdri_extra/photo_studio_01_2k.exr")).parent

MOTION_WEIGHTS = {"Arc-Up": 86, "Arc-Down": 254, "Arc-In": 376, "Truck": 184,
                  "Dolly-In": 44, "Dolly-Out": 54, "Zoom-In": 1, "Zoom-Out": 1}
ARC_FRAMING = {("L", "C"): 10, ("R", "C"): 10, ("C", "L"): 1, ("C", "R"): 1, ("L", "R"): 1, ("R", "L"): 1}
CROSS_DIRS = [1, -1]

HDRI = "kloofendal_misty_morning_puresky"
INDOOR_RATIO = 0.6

CAM_DIST = {"Arc-Up": 4.8, "Arc-Down": 4.8, "Arc-In": 4.8, "Truck": 4.4,
            "Dolly-In": 5.6, "Dolly-Out": 4.2, "Zoom-In": 5.6, "Zoom-Out": 4.2}


def glb_index(root=None):
    root = Path(root or OBJECTS_ROOT)
    idx = {}
    for cat in os.listdir(root):
        d = root / cat
        if not d.is_dir():
            continue
        for e in os.listdir(d):
            if (d / e / f"{e}.glb").exists():
                idx.setdefault(e, cat)
            elif e.endswith(".glb"):
                idx.setdefault(e[:-4], cat)
    return idx


def build_slots(n):
    n_modes = {}
    for m in T.EXTENDED_MODES:
        n_modes[T.motion_of(m)] = n_modes.get(T.motion_of(m), 0) + 1
    slots = []
    for m in T.EXTENDED_MODES:
        cat = T.motion_of(m)
        if cat == "Truck":
            variants = {(("", ""), d): 1 for d in CROSS_DIRS}
        elif cat.startswith("Arc"):
            variants = {(c, 1): w for c, w in ARC_FRAMING.items()}
        else:
            variants = {(("C", "C"), 1): 1}
        tot = sum(variants.values())
        for (combo, d), w in variants.items():
            slots.append([m, cat, combo, d, MOTION_WEIGHTS[cat] / n_modes[cat] * w / tot])
    total = sum(s[4] for s in slots)
    quota = [n * s[4] / total for s in slots]
    counts = [int(q) for q in quota]
    for i in sorted(range(len(slots)), key=lambda i: counts[i] - quota[i])[:n - sum(counts)]:
        counts[i] += 1
    return [(m, cat, combo, d, k) for (m, cat, combo, d, _), k in zip(slots, counts)]


def assign_scene_weighted(cat, key, indoor_ratio=INDOOR_RATIO):
    locs = sorted(compatible_locations(cat))
    if not locs:
        return None
    ind = [l for l in locs if LOCATIONS[l]["setting"] == "indoor"]
    out = [l for l in locs if LOCATIONS[l]["setting"] == "outdoor"]
    h = int(hashlib.md5(f"{cat}{key}".encode()).hexdigest(), 16)
    want_indoor = (h % 1000) < indoor_ratio * 1000
    grp = ind if (want_indoor and ind) else (out or ind)
    loc = grp[(h // 1000) % len(grp)]
    return {"scene": loc, "concrete_bg": assemble(loc, f"{cat}{key}")}


def load_real_assets(path):
    pool = json.load(open(path))
    real = []
    for cat, items in pool.items():
        assert cat in CAT_TYPES, f"unknown real-asset category: {cat}"
        for it in items:
            link_dir = OBJECTS_ROOT / f"real_{it['source']}" / it["uid8"]
            link_dir.mkdir(parents=True, exist_ok=True)
            link = link_dir / f"{it['uid8']}.glb"
            if not link.exists():
                os.symlink(os.path.realpath(it["glb"]), link)
            real.append({"uid8": it["uid8"], "cat_short": cat,
                         "glb_cat": f"real_{it['source']}",
                         "source": it["source"], "front_az_deg": int(it["front_az_deg"])})
    return real


def objaverse_uids(a, gidx):
    full = {}
    if a.cat_pool:
        for items in json.load(open(a.cat_pool))["cat_pool"].values():
            for it in items:
                full[it["uid8"]] = it.get("uid", it["uid8"])
    elif a.uids_file:
        for ln in open(a.uids_file):
            if ln.strip():
                full[ln.strip()] = ln.strip()
    else:
        for u, c in gidx.items():
            if not c.startswith("real_"):
                full[u] = u
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1300, help="number of samples to generate")
    ap.add_argument("--batch", default="extended")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cat_pool", default=None)
    ap.add_argument("--uids_file", default=None)
    ap.add_argument("--real_pool", default=None)
    ap.add_argument("--real_per_asset", type=int, default=2)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    slots = build_slots(a.n)

    real_assets = load_real_assets(a.real_pool) if a.real_pool else []
    real_queue = real_assets * a.real_per_asset
    rng.shuffle(real_queue)
    n_real = len(real_queue)
    real_pos = set()
    if n_real:
        step = a.n / n_real
        p = 0.0
        for _ in range(n_real):
            i = int(p)
            while i in real_pos:
                i += 1
            real_pos.add(i)
            p += step
        print(f"  real {len(real_assets)} x {a.real_per_asset} = {n_real} ({n_real/a.n*100:.1f}%)")

    gidx = glb_index()
    full_uid = objaverse_uids(a, gidx)
    obj_pool = [u for u in sorted(full_uid) if u in gidx]
    rng.shuffle(obj_pool)
    print(f"  objaverse pool {len(obj_pool):,} (of {len(full_uid):,} with a GLB)")

    samples = []
    obj_i = 0
    real_i = 0
    for mode, cat, (fs, fe), cdir, k in slots:
        for _ in range(k):
            gi = len(samples)
            if gi in real_pos:
                r = real_queue[real_i]; real_i += 1
                u, cat_short, glb_cat = r["uid8"], r["cat_short"], r["glb_cat"]
                extra = {"uid": u, "asset_source": r["source"], "front_az_deg": r["front_az_deg"]}
            else:
                u = obj_pool[obj_i % len(obj_pool)]; obj_i += 1
                glb_cat = gidx[u]
                cat_short = glb_cat
                extra = {"uid": full_uid[u], "asset_source": "objaverse"}
            sc = assign_scene_weighted(cat_short, f"{u}_{gi}")
            assert sc, f"no compatible scene: {cat_short}"
            sid = f"e{gi+1:04d}"
            samples.append({
                "sample_id": sid, "sid_full": f"{sid}_{cat_short}_{u}",
                "cat_short": cat_short, "glb_cat": glb_cat, "uid8": u, **extra,
                "traj": mode, "motion": cat,
                "frame_start": fs, "frame_end": fe, "cam_dir": cdir,
                "scene": sc["scene"], "concrete_bg": sc["concrete_bg"],
                "hdri": HDRI, "cam_dist_factor": CAM_DIST[cat], "norm_mode": "max_extent",
            })
    assert real_i == n_real, (real_i, n_real)

    for s in samples:
        T.assert_allowed(s["traj"])
        assert T.caption_phrase(s["traj"], s["frame_start"], s["frame_end"]), s["sid_full"]
        assert s["sid_full"].isascii(), s["sid_full"]
    assert len({s["sid_full"] for s in samples}) == len(samples), "duplicate sid"
    for s in samples:
        if T.motion_of(s["traj"]) == "Truck":
            assert not s["frame_start"] and not s["frame_end"], s["sid_full"]
            assert s["cam_dir"] in (1, -1), s["sid_full"]
    for s in samples:
        if s["asset_source"] != "objaverse":
            p = OBJECTS_ROOT / s["glb_cat"] / s["uid8"] / f"{s['uid8']}.glb"
            assert p.exists(), f"missing real-asset GLB link: {p}"
    if not (HDRI_DIR / f"{HDRI}_2k.exr").exists():
        print(f"[warn] HDRI not found: {HDRI_DIR / f'{HDRI}_2k.exr'}")
    n_ind = sum(1 for s in samples if LOCATIONS[s["scene"]]["setting"] == "indoor")
    ratio = n_ind / len(samples)
    if len(samples) >= 500:
        assert abs(ratio - INDOOR_RATIO) < 0.03, f"indoor ratio off target: {ratio:.3f}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{a.batch}.json"
    json.dump({"n_samples": len(samples), "samples": samples}, open(out, "w"), ensure_ascii=False, indent=1)

    n_real_s = sum(1 for s in samples if s["asset_source"] != "objaverse")
    print(f"\n  {len(samples):,} samples, objaverse {len(samples)-n_real_s:,} + real {n_real_s}, "
          f"assets {len({s['uid8'] for s in samples}):,}, scenes {len({s['scene'] for s in samples}):,}")
    print(f"  indoor {n_ind:,} ({ratio*100:.1f}%) / outdoor {len(samples)-n_ind:,} ({(1-ratio)*100:.1f}%)")
    print(f"-> saved: {out}")


if __name__ == "__main__":
    main()
