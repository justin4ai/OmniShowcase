#!/bin/bash
set -uo pipefail
source "$(dirname "$0")/../config.sh"
cd "$(dirname "$0")/.." ; REPO=$(pwd)
PY=$PIPE_PY
CATS_FILE=""; GPU=0; N_INIT=15; N_PICK=3; WITH_G1=""; G1_MODEL=gemini-2.5-flash
POOL_ROOT=${POOL_ROOT:-$PIPE_OUT/assets/pools/auto_curate}
OUT_POOL=""
OUT_MANIFEST=$PIPE_OUT/assets/manifests/orbit.json
while [ $# -gt 0 ]; do case "$1" in
  --cats_file) CATS_FILE=$2; shift 2;; --gpu) GPU=$2; shift 2;;
  --n_init) N_INIT=$2; shift 2;; --n_pick) N_PICK=$2; shift 2;;
  --out_pool) OUT_POOL=$2; shift 2;; --out_manifest) OUT_MANIFEST=$2; shift 2;;
  --with_g1) WITH_G1=1; shift;; --g1_model) G1_MODEL=$2; shift 2;;
  --only_curate) ONLY_CURATE=1; shift;;
  --only_glue) ONLY_GLUE=1; shift;;
  *) echo "unknown arg: $1"; exit 1;; esac; done
ONLY_CURATE=${ONLY_CURATE:-0}; ONLY_GLUE=${ONLY_GLUE:-0}
[ -z "$OUT_POOL" ] && { [ -n "$WITH_G1" ] && OUT_POOL=$PIPE_OUT/assets/cat_pool_g1.json || OUT_POOL=$PIPE_OUT/assets/cat_pool_auto.json; }
mkdir -p "$(dirname "$OUT_POOL")"
[ -z "$CATS_FILE" ] && { echo "ERR: --cats_file is required (one LVIS category per line)"; exit 1; }

if [ "$ONLY_GLUE" = "1" ]; then echo "[A] skip (--only_glue)"; else
echo "[A] auto_curate G0 (download, render, score, pick) ..."
[ -f "$CATS_FILE" ] || { echo "cats_file not found: $CATS_FILE"; exit 1; }
if ! $PY scripts/auto_curate_candidates.py --cats_file "$CATS_FILE" \
     --n_init $N_INIT --n_pick $N_PICK --gpu $GPU --output_root $POOL_ROOT; then
  echo "auto_curate failed"; exit 1
fi
fi
if [ "$ONLY_CURATE" = "1" ]; then echo "ALL_DONE_PHASE0_CURATE (run again with --only_glue)"; exit 0; fi

if [ -n "$WITH_G1" ]; then
  echo "[B] G1 gate (four HDRI views + VLM) -> $OUT_POOL"
  $PY scripts/g1_candidates.py --pool_root "$POOL_ROOT" --gpu "$GPU" --model "$G1_MODEL" --out "$OUT_POOL"
else
  echo "[B] category pool from all G0 picks -> $OUT_POOL"
  $PY - "$POOL_ROOT" "$OUT_POOL" <<'PY'
import json,sys,glob,os
root,out=sys.argv[1],sys.argv[2]; pool={}
for pf in glob.glob(f"{root}/*/_picks.json"):
    cat=os.path.basename(os.path.dirname(pf))
    picks=json.load(open(pf))
    kept=[{"uid8":p["uid8"],"uid":p["uid"],"name":p["name"],"score":p["score"]}
          for p in picks if p.get("uid8") and p.get("reject_reason","ok")=="ok"]
    if kept: pool[cat]=kept
json.dump({"cat_pool":pool},open(out,"w"),indent=1,ensure_ascii=False)
print(f"cat_pool: {len(pool)} categories, {sum(len(v) for v in pool.values())} uids -> {out}")
PY
fi

echo "[B2] materialize GLBs -> $PIPE_OBJ_ROOT"
$PY scripts/materialize_glbs.py --cat_pool "$OUT_POOL" --obj_root "$PIPE_OBJ_ROOT"

echo "[B3] download thumbnails -> $PIPE_THUMB_DIR"
$PY scripts/download_thumbnails.py --cat_pool "$OUT_POOL" --thumb_dir "$PIPE_THUMB_DIR"

echo "[C] build_final_manifest -> $OUT_MANIFEST"
$PY scripts/build_final_manifest.py --cat_pool "$OUT_POOL" --out "$OUT_MANIFEST"

echo "-> manifest: $OUT_MANIFEST"
echo "   next: bash run_pipeline.sh --batch <name> --manifest $OUT_MANIFEST --gpus \"0 1\""
echo "ALL_DONE_PHASE0"
