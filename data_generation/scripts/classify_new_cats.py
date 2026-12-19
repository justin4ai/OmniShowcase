import argparse, json, os, sys
from pathlib import Path

REPO = Path(os.environ.get("PIPE_REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO / "scripts/curation"))
sys.path.insert(0, str(REPO / "scripts"))
from common.io_utils import vlm_client, parse_json
from scene_bank import CAT_TYPES

TYPES = sorted(set(CAT_TYPES.values()))


def classify(client, model, cat):
    label = cat.replace("_", " ")
    prompt = (f"Object category: '{label}'.\n"
              f"Classify it into EXACTLY ONE type from: {TYPES}.\n"
              f'Output ONLY JSON: {{"type": "<one type>"}}')
    r = client.chat.completions.create(model=model, max_tokens=100, temperature=0.0,
        messages=[{"role": "user", "content": prompt}])
    return parse_json(r.choices[0].message.content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat_pool", required=True)
    ap.add_argument("--model", default="gemini-2.5-flash")
    a = ap.parse_args()

    pool = json.load(open(a.cat_pool))["cat_pool"]
    new_cats = [c for c in pool if c not in CAT_TYPES]
    print(f"{len(new_cats)} new categories (model={a.model})")
    if not new_cats:
        return

    client = vlm_client()
    for c in new_cats:
        t = classify(client, a.model, c).get("type")
        CAT_TYPES[c] = t if t in TYPES else "decor"
        print(f"  {c:22s} {CAT_TYPES[c]}")

    path = REPO / "scripts/category_types.json"
    path.write_text("{\n" + ",\n".join(f" {json.dumps(c)}: {json.dumps(CAT_TYPES[c])}" for c in sorted(CAT_TYPES)) + "\n}\n")
    print(f"-> saved: {path} ({len(CAT_TYPES)} categories)")


if __name__ == "__main__":
    main()
