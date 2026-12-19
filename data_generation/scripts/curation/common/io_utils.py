import os
import base64
import json
import re
from pathlib import Path

REPO = os.environ.get("PIPE_REPO", str(Path(__file__).resolve().parents[3]))

BASE_URL = os.environ.get("VLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
PRICE = {
    "gemini-2.5-flash": (3e-07, 2.5e-06),
}


def load_key():
    k = os.environ.get("VLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not k:
        raise RuntimeError("No API key found. Set GEMINI_API_KEY (or VLM_API_KEY) to your own key, "
                           "e.g. `export GEMINI_API_KEY=...`.")
    return k.strip()


def vlm_client():
    from openai import OpenAI
    return OpenAI(base_url=BASE_URL, api_key=load_key())


def call_cost(model, in_tok, out_tok):
    ic, oc = PRICE.get(model, (0, 0))
    return in_tok * ic + out_tok * oc


def b64_jpg(img, maxside=None, q=85):
    import cv2
    if maxside is None:
        maxside = int(os.environ.get("VLM_MAXSIDE", 512))
    h, w = img.shape[:2]
    s = maxside / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode()


def sample_frames(mp4, n):
    import cv2
    cap = cv2.VideoCapture(mp4)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 81
    out = []
    for i in [int(k * (tot - 1) / (n - 1)) for k in range(n)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        r, f = cap.read()
        if r:
            out.append(f)
    cap.release()
    return out


def img_block(b64):
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def text_block(t):
    return {"type": "text", "text": t}


def cat_of(sid):
    m = re.match(r"^[a-z]\d+_(.*)_[0-9a-f]{8}$", sid)
    return m.group(1) if m else sid


def locate_multiview(sid, ds):
    views = [f"{ds}/{sid}/multiview/view{i}.png" for i in range(4)]
    return [p if os.path.exists(p) else None for p in views]


def parse_json(txt):
    if not txt:
        return {}
    t = re.sub(r"^```(json)?|```$", "", txt.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        return json.loads(m.group(0)) if m else {}
