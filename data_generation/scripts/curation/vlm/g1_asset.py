import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CUR = os.path.dirname(HERE)
sys.path.insert(0, CUR)
from common.io_utils import b64_jpg, img_block, text_block, cat_of, parse_json
from vlm.rubrics import G1_RUBRIC


def judge(client, model, sid, views):
    import cv2
    cat = cat_of(sid).replace("_", " ")
    content = [text_block(f"Object category label: '{cat}'. Reference render views of the 3D asset:")]
    for i, v in enumerate(views):
        if v and os.path.exists(v):
            content += [text_block(f"[view{i}]"), img_block(b64_jpg(cv2.imread(v)))]
    content += [text_block("Evaluate the asset per the scorecard.")]
    r = client.chat.completions.create(model=model, max_tokens=4000, temperature=0.0,
        messages=[{"role": "system", "content": G1_RUBRIC}, {"role": "user", "content": content}])
    return parse_json(r.choices[0].message.content), r.usage.prompt_tokens, r.usage.completion_tokens

