import os, sys, json, argparse, subprocess
from multiprocessing import Pool

ENV_PY      = os.environ.get('PIPE_PY', sys.executable)
PREP_SCRIPT = "scripts/prepare_inpainting_inputs.py"
RENDER_BASE_DEFAULT = os.environ.get("PIPE_OUT", "output") + "/renders/default"
OUT_BASE_DEFAULT    = os.environ.get("PIPE_OUT", "output") + "/prep/default"

RENDER_BASE = RENDER_BASE_DEFAULT
OUT_BASE = OUT_BASE_DEFAULT

def prep_one(sample):
    sid       = sample["sample_id"]
    cat       = sample["cat_short"]
    uid8      = sample["uid8"]
    sid_full  = f"{sid}_{cat}_{uid8}"
    frames    = f"{RENDER_BASE}/{sid_full}/frames"
    out_video = f"{OUT_BASE}/{sid_full}/src_video.mp4"
    out_mask  = f"{OUT_BASE}/{sid_full}/src_mask.mp4"

    if os.path.exists(out_video) and os.path.exists(out_mask):
        return ("skip", sid_full)
    if not os.path.isdir(frames):
        return ("err", f"{sid_full}: frames dir missing ({frames})")

    cmd = [ENV_PY, PREP_SCRIPT, sid_full, frames, "--output_base", OUT_BASE, "--fps", "16"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return ("err", f"{sid_full}: rc={r.returncode} | {(r.stderr or r.stdout)[-200:]}")
    return ("ok", sid_full)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--render_base", default=RENDER_BASE_DEFAULT, help="render dir")
    ap.add_argument("--out_base", default=OUT_BASE_DEFAULT, help="prep output dir")
    args = ap.parse_args()
    global RENDER_BASE, OUT_BASE
    RENDER_BASE = args.render_base
    OUT_BASE = args.out_base

    manifest = json.load(open(args.manifest))
    samples  = manifest["samples"]
    print(f"manifest: {len(samples)} samples, workers={args.workers}")

    os.makedirs(OUT_BASE, exist_ok=True)

    counters = {"ok": 0, "skip": 0, "err": 0}
    errors   = []
    with Pool(args.workers) as pool:
        for status, msg in pool.imap_unordered(prep_one, samples):
            counters[status] += 1
            done = sum(counters.values())
            print(f"[{done:>3}/{len(samples)}] [{status}] {msg}", flush=True)
            if status == "err":
                errors.append(msg)

    print(f"\n=== DONE === ok={counters['ok']} skip={counters['skip']} err={counters['err']}")
    if errors:
        print("\nErrors (first 10):")
        for e in errors[:10]: print(f"  {e}")

if __name__ == "__main__":
    main()
