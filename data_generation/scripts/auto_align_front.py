import os, sys, re, json, argparse
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F

REPO = Path(os.environ.get("PIPE_REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO/"scripts/curation"))
from transformers import AutoImageProcessor, AutoModel

MODEL_ID = "facebook/dinov2-base"
CONFIDENCE_THRESH = 0.05


def embed(model, processor, imgs, device):
    inputs = processor(images=imgs, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs)
    feats = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out.last_hidden_state[:, 0]
    return F.normalize(feats, dim=-1)


def cyclic_rename(mv_dir: Path, front: int) -> bool:
    if front == 0: return False
    files = [mv_dir/f"view{i}.png" for i in range(4)]
    if not all(f.exists() for f in files): return False
    for i in range(4):
        files[i].rename(mv_dir/f"_tmp_view{i}.png")
    for n in range(4):
        (mv_dir/f"_tmp_view{(front+n)%4}.png").rename(mv_dir/f"view{n}.png")
    return True


def uid8_of(sid):
    m = re.match(r"^[a-z]\d+_.*_([0-9a-f]{8})$", sid)
    return m.group(1) if m else None


def detect_front(model, proc, device, views, thumb):
    vi = [Image.open(v).convert("RGB") for v in views]
    ti = Image.open(thumb).convert("RGB")
    vf = embed(model, proc, vi, device)
    tf = embed(model, proc, [ti], device)
    sims = (vf @ tf.T).squeeze(-1).cpu().tolist()
    ss = sorted(sims, reverse=True)
    front = sims.index(ss[0]); delta = ss[0] - ss[1]
    return front, delta, [round(x, 3) for x in sims]


FRONT_PROMPT = """You are given 4 rendered views of the SAME 3D object, taken at 90-degree yaw intervals (view0, view1, view2, view3).
Pick the single MOST REPRESENTATIVE view — the one an artist would choose as the catalog/thumbnail image because it
conveys the object's identity and shape best. This is NOT necessarily the geometric front.
- ELONGATED objects (shark, alligator, dolphin, car, bicycle, skateboard, sofa, train): the SIDE PROFILE is
  almost always most representative — the head-on/nose view is foreshortened and hides the shape. Prefer the side.
- FACED objects (character, figurine, clock, TV, camera, shoe): the FRONT (face / dial / screen) is most representative.
- Rotationally symmetric objects (vase, cup, ball): any view works — pick the least-occluded, most detailed one.
Judge by how much of the object's distinctive silhouette and detail is visible, not by which side is "the front".
Output ONLY JSON: {"front_view": 0, "rationale": "one short sentence"}"""


def detect_front_vlm(client, model, views):
    import cv2
    from common.io_utils import b64_jpg, img_block, text_block, parse_json
    content = [text_block("4 views of the same object at 90-degree yaw intervals:")]
    for i, v in enumerate(views):
        content += [text_block(f"[view{i}]"), img_block(b64_jpg(cv2.imread(str(v))))]
    content += [text_block("Which view is the canonical FRONT? Output ONLY the JSON.")]
    r = client.chat.completions.create(model=model, max_tokens=1200, temperature=0.0,
        messages=[{"role": "system", "content": FRONT_PROMPT}, {"role": "user", "content": content}])
    try:
        j = parse_json(r.choices[0].message.content or "")
    except Exception:
        j = {}
    fv = j.get("front_view") if isinstance(j, dict) else None
    ok = isinstance(fv, (int, float)) and 0 <= int(fv) <= 3
    return (int(fv) if ok else None), str(j.get("rationale", ""))[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, help="dataset dir (<sid>/multiview/view0-3.png)")
    ap.add_argument("--thumb_dir", default=os.environ.get("PIPE_THUMB_DIR", str(REPO/"output/thumbnails")))
    ap.add_argument("--vlm_fallback", action="store_true",
                    help="judge assets without a thumbnail with a VLM (one call per asset)")
    ap.add_argument("--vlm_model", default="gemini-2.5-flash")
    a = ap.parse_args()

    ds = Path(a.ds) if os.path.isabs(a.ds) else REPO/a.ds
    thumb_dir = Path(a.thumb_dir)
    out = ds/"_auto_front_map.json"

    sids = sorted(d.name for d in ds.glob("*") if (d/"multiview/view0.png").exists())
    print(f"[auto_align] ds={ds}  samples {len(sids)}  model={MODEL_ID}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval().to(device)

    front_map, no_thumb, low_conf, rows, already = {}, [], [], [], []
    vlm_client_, vlm_cache, vlm_used, vlm_fail = None, {}, [], []
    for sid in sids:
        mv = ds/sid/"multiview"
        if (mv/".front_aligned").exists():
            already.append(sid); continue
        views = [mv/f"view{k}.png" for k in range(4)]
        thumb = thumb_dir/f"{uid8_of(sid)}.jpg"
        if not thumb.exists():
            if not a.vlm_fallback:
                no_thumb.append(sid); continue
            u8 = uid8_of(sid)
            if u8 in vlm_cache:
                front, why = vlm_cache[u8]
            else:
                if vlm_client_ is None:
                    from common.io_utils import vlm_client
                    vlm_client_ = vlm_client()
                front, why = detect_front_vlm(vlm_client_, a.vlm_model, views)
                vlm_cache[u8] = (front, why)
            if front is None:
                vlm_fail.append(sid); no_thumb.append(sid); continue
            front_map[sid] = front; vlm_used.append(sid)
            rows.append((sid, front, 1.0, f"vlm:{why}", "vlm"))
            continue
        front, delta, sims = detect_front(model, proc, device, views, thumb)
        front_map[sid] = front
        if delta < CONFIDENCE_THRESH: low_conf.append(sid)
        rows.append((sid, front, delta, sims, "dino"))

    out.write_text(json.dumps(front_map, indent=1, ensure_ascii=False))
    print(f"front map saved: {out}")

    applied = noop = 0
    for sid, front, delta, sims, src in rows:
        mv = ds/sid/"multiview"
        conf = "" if delta >= CONFIDENCE_THRESH else " [low-conf]"
        tag = "no-op(front=0)" if front == 0 else "APPLY"
        print(f"  {sid[:38]:38s} [{src}] front=v{front} delta={delta:.3f}{conf} sims={sims} -> {tag}")
        if front != 0:
            if cyclic_rename(mv, front): applied += 1
        else:
            noop += 1
        (mv/".front_aligned").write_text(json.dumps({"front": front, "delta": round(delta, 3), "src": src}))

    n_dino = sum(1 for r in rows if r[4] == "dino")
    print(f"\ndetected {len(rows)} (dino {n_dino} + vlm {len(vlm_used)})  applied {applied}  "
          f"no-op {noop}  already aligned {len(already)}  low-conf {len(low_conf)}")
    if vlm_used:
        print(f"  VLM fallback: {len(vlm_used)} samples ({len(vlm_cache)} calls, model {a.vlm_model})")
    if vlm_fail:
        print(f"  VLM failed on {len(vlm_fail)} samples, left unaligned: {vlm_fail[:5]}")
    if no_thumb:
        tail = "" if a.vlm_fallback else " (use --vlm_fallback)"
        print(f"  no thumbnail: {len(no_thumb)} skipped{tail}: {no_thumb[:5]}")


if __name__ == "__main__":
    main()
