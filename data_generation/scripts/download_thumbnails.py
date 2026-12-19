import argparse
import json
import os
import socket
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cat_pool", required=True)
ap.add_argument("--thumb_dir",
                default=os.environ.get("PIPE_THUMB_DIR", os.environ.get("PIPE_OUT", "output") + "/thumbnails"))
ap.add_argument("--target_w", type=int, default=1024)
ap.add_argument("--timeout", type=int, default=20)
a = ap.parse_args()

socket.setdefaulttimeout(a.timeout)


def fetch_thumb(annotation, target_w):
    imgs = (annotation or {}).get("thumbnails", {}).get("images", [])
    if not imgs:
        return None
    return min(imgs, key=lambda x: abs(x.get("width", 0) - target_w)).get("url")


pool = json.load(open(a.cat_pool)).get("cat_pool", {})
pairs = {it["uid"]: it["uid8"] for items in pool.values() for it in items}
out = Path(a.thumb_dir)
out.mkdir(parents=True, exist_ok=True)

todo = {uid: u8 for uid, u8 in pairs.items() if not (out / f"{u8}.jpg").exists()}
exist = len(pairs) - len(todo)
print(f"[download_thumbnails] uids {len(pairs)}, existing {exist}, to download {len(todo)} -> {out}")

made, no_url, fail = 0, [], []
if todo:
    import objaverse
    ann = objaverse.load_annotations(list(todo))
    for uid, u8 in todo.items():
        url = fetch_thumb(ann.get(uid), a.target_w)
        if not url:
            no_url.append(u8)
            continue
        try:
            urllib.request.urlretrieve(url, out / f"{u8}.jpg")
            made += 1
        except Exception as e:
            fail.append((u8, str(e)[:60]))

print(f"[download_thumbnails] new={made} existing={exist} no_url={len(no_url)} fail={len(fail)}")
for u8, e in fail[:10]:
    print("  FAIL:", u8, e)
if no_url:
    print(f"  no thumbnail (alignment falls back to the VLM): {no_url[:10]}")
print(f"-> saved: {out}/ ({made} new, {exist + made} available)")
