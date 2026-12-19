import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CUR = os.path.dirname(HERE)
sys.path.insert(0, CUR)
from common.io_utils import b64_jpg, sample_frames, img_block, text_block, parse_json
from vlm.rubrics import G2_RUBRIC

NFRAMES = 16


def judge(client, model, tg, views):
    import cv2
    content = [text_block("=== (1) REAL ORIGINAL object — reference photos (ground truth): ===")]
    for i, v in enumerate(views):
        if v and os.path.exists(v):
            content += [text_block(f"[REFERENCE view{i}]"), img_block(b64_jpg(cv2.imread(v)))]
    content += [text_block("=== (2) GENERATED turntable video to CHECK (16 frames): ===")]
    for k, f in enumerate(sample_frames(tg, NFRAMES)):
        content += [text_block(f"[GENERATED frame {k+1}]"), img_block(b64_jpg(f))]
    content += [text_block("Now evaluate. Any part in GENERATED but absent in REFERENCE = object_integrity 0.")]
    _rubric = G2_RUBRIC
    if os.environ.get("G2_RUBRIC_VARIANT", "").lower() in ("ext", "ext_traj"):
        from vlm.rubrics import G2_EXT_TRAJ_RUBRIC
        _rubric = G2_EXT_TRAJ_RUBRIC
    r = client.chat.completions.create(model=model, max_tokens=4000, temperature=0.0,
        messages=[{"role": "system", "content": _rubric}, {"role": "user", "content": content}])
    return parse_json(r.choices[0].message.content), r.usage.prompt_tokens, r.usage.completion_tokens

