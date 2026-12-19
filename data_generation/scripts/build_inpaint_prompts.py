import hashlib
import os
import re
from pathlib import Path

import yaml

TRAJ_DESC = Path(os.environ.get("PIPE_REPO", Path(__file__).resolve().parent.parent)) / "scripts/traj_desc.yaml"

NEG_CORE = ("blurry background, bokeh, shallow depth of field, defocused background, "
            "floating object, levitating, object disconnected from the ground, "
            "distorted object, morphed object, extra parts fused to the object, "
            "pedestal under the object, base plate beneath the object, "
            "washed out colors, muted colors, "
            "dark scene, dim lighting, deep shadows, spotlight on the subject, "
            "museum display case, "
            "plain white background, empty backdrop, "
            "plain background, featureless background, gradient backdrop, blank wall behind, "
            "person, people")
NEG_POOL = [
    "moody lighting", "low-key lighting", "nighttime",
    "low resolution", "low quality", "jpeg artifacts", "compression artifacts", "grainy noise",
    "underexposed", "harsh glare",
    "plastic look", "waxy texture", "3D render look", "CGI aesthetic",
    "video game graphics", "unrealistic materials",
    "flickering", "motion blur", "ghosting", "temporal jitter", "warping background", "scene drift",
    "duplicated object", "cloned object", "extra object", "cropped subject",
    "watermark", "text overlay", "signature", "logo",
]


def build_neg(uid_seed, k=5):
    h = int(hashlib.md5(str(uid_seed).encode()).hexdigest(), 16)
    idxs = [(h // (13 ** i)) % len(NEG_POOL) for i in range(k)]
    picked = [NEG_POOL[i] for i in dict.fromkeys(idxs)]
    return NEG_CORE + ", " + ", ".join(picked)


def load_traj_desc():
    d = yaml.safe_load(TRAJ_DESC.read_text())
    return d["orbit"], d["extended"]


_ART_A = re.compile(r"^(uni|use|user|usu|uti|ubi|uga|urug|utop|euro|eu|ewe|one|once)", re.I)
_ART_AN = re.compile(r"^(hour|honest|heir|honou?r)", re.I)
_ART_AN_LETTERS = set("AEFHILMNORSX")


def article(phrase):
    w = phrase.split()[0] if phrase.split() else phrase
    if _ART_AN.match(w): return "an"
    if _ART_A.match(w):  return "a"
    if len(w) > 1 and w[0].isupper() and w[1].isupper():
        return "an" if w[0] in _ART_AN_LETTERS else "a"
    if w[:1].isdigit():
        return "an" if re.match(r"^(8|11|18)(?!\d)", w) else "a"
    return "an" if w[:1].lower() in "aeiou" else "a"


TAIL = ("The entire surrounding scene remains absolutely stationary in 3D world space, "
        "with no rotating background and no scene drift between frames.")


def build_orbit_prompt(scene_id, concrete_bg, traj_desc_tmpl):
    scene = scene_id.replace("_", " ")
    traj = traj_desc_tmpl.format(object="object")
    return (f"The object rests on a flat surface at the center of {article(scene)} {scene}, firmly grounded. "
            f"The {scene} contains {concrete_bg}, rendered with rich material and surface detail. "
            f"The camera performs {traj}, as different angles of the object come into view, "
            f"captured as a still from a high-quality documentary photograph, "
            f"every element sharply in focus from foreground to background, "
            f"photorealistic detail, natural lighting, no CGI, no cartoon look, no 3D render aesthetic. "
            f"{TAIL}")


def build_extended_prompt(scene_id, concrete_bg, traj_desc_tmpl):
    scene = scene_id.replace("_", " ")
    traj = traj_desc_tmpl.format(object="object")
    traj = traj if traj.rstrip().endswith(".") else traj.rstrip() + "."
    return (f"The object rests on a flat surface at the center of {article(scene)} {scene}, firmly grounded, "
            f"with nothing resting on it, attached to it, or leaning against it, "
            f"the surface continuing past the edges of the frame on every side. "
            f"The {scene} extends in all directions and continues beyond the frame on every side, "
            f"with {concrete_bg} kept small and unobtrusive in the distance, "
            f"the scene itself layered in depth from textured foreground ground "
            f"to structures receding far behind, rendered with rich material and surface detail. "
            f"{traj} The object is the clear focal subject of the shot, "
            f"and no surrounding prop rivals it in prominence or scale. Captured in a smooth continuous shot, "
            f"every element sharply in focus from foreground to background, "
            f"photorealistic detail, natural lighting, no CGI, no cartoon look, no 3D render aesthetic. "
            f"{TAIL}")


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--picks_file", default="")
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    prep, out = Path(a.prep).resolve(), Path(a.out).resolve()
    keep = set(json.load(open(a.picks_file))["sids"]) if a.picks_file else None
    bysid = {s["sid_full"]: s for s in json.load(open(a.manifest))["samples"]}
    orbit_desc, ext_desc = load_traj_desc()
    jobs = []
    for d in sorted(prep.glob("*/src_video.mp4")):
        sid = d.parent.name
        s = bysid.get(sid)
        if not s or (keep is not None and sid not in keep):
            continue
        if s["traj"] in ext_desc:
            prompt = build_extended_prompt(s["scene"], s["concrete_bg"], ext_desc[s["traj"]])
        else:
            prompt = build_orbit_prompt(s["scene"], s["concrete_bg"], orbit_desc[s["traj"]])
        jobs.append({"sid_full": sid, "src_video": str(d), "src_mask": str(d.parent / "src_mask.mp4"),
                     "prompt": re.sub(r"\s{2,}", " ", prompt), "negative_prompt": build_neg(s["uid8"]),
                     "seed": 42, "out_mp4": str(out / sid / "seed42_v2v.mp4")})
    (out / "_jobs").mkdir(parents=True, exist_ok=True)
    (out / "_jobs/_all.json").write_text(json.dumps(jobs, indent=1, ensure_ascii=False))
    for g in range(a.shards):
        (out / f"_jobs/_shard{g}.json").write_text(json.dumps(jobs[g::a.shards], indent=1, ensure_ascii=False))
    print(f"{len(jobs)} jobs -> {a.shards} shards")


if __name__ == "__main__":
    main()
