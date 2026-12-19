#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"
source config.sh

BATCH="extended"; N=1300; GPUS="0"; PER_GPU=4; FROM=1; ONLY=""; MAN_ARGS=()
while [ $# -gt 0 ]; do case "$1" in
  --batch) BATCH=$2; shift 2;; --n) N=$2; shift 2;;
  --gpus) GPUS=$2; shift 2;; --per_gpu) PER_GPU=$2; shift 2;;
  --from) FROM=$2; shift 2;; --only) ONLY=$2; shift 2;;
  --uids_file|--cat_pool|--real_pool|--real_per_asset|--seed) MAN_ARGS+=("$1" "$2"); shift 2;;
  *) echo "unknown arg: $1"; exit 1;; esac; done

export G2_RUBRIC_VARIANT=ext
export VLM_MAXSIDE=768

MAN="$PIPE_OUT/assets/manifests/${BATCH}.json"
if [ ! -f "$MAN" ]; then
  $PIPE_PY scripts/build_extended_manifest.py --n "$N" --batch "$BATCH" "${MAN_ARGS[@]}" || exit 1
else
  echo "reusing existing manifest $MAN (delete it to rebuild with new options)"
fi

ARGS=(--batch "$BATCH" --manifest "$MAN" --gpus "$GPUS" --per_gpu "$PER_GPU" --from "$FROM")
[ -n "$ONLY" ] && ARGS+=(--only "$ONLY")
bash run_pipeline.sh "${ARGS[@]}"
