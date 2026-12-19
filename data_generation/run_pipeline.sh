#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"
source config.sh

BATCH=""; MANIFEST=""; GPUS="0"; PER_GPU=4; FROM=1; ONLY=""; PICKS_FILE=""
while [ $# -gt 0 ]; do case "$1" in
  --batch) BATCH=$2; shift 2;; --manifest) MANIFEST=$2; shift 2;;
  --gpus) GPUS=$2; shift 2;; --per_gpu) PER_GPU=$2; shift 2;;
  --from) FROM=$2; shift 2;; --only) ONLY=$2; shift 2;;
  --picks_file) PICKS_FILE=$2; shift 2;;
  *) echo "unknown arg: $1"; exit 1;; esac; done
[ -z "$BATCH" ] && { echo "--batch is required"; exit 1; }
[ -z "$MANIFEST" ] && { echo "--manifest is required"; exit 1; }
G1=$(echo $GPUS | awk '{print $1}')
NGPU=$(echo $GPUS | wc -w)

RENDERS=$PIPE_OUT/renders/$BATCH
PREP=$PIPE_OUT/prep/$BATCH
V2V=$PIPE_OUT/v2v/$BATCH
DS=$PIPE_OUT/dataset/$BATCH
RUN=$DS/_run; mkdir -p "$RUN"
EXPORT=$PIPE_OUT/export/$BATCH
cp "$MANIFEST" "$RUN/manifest.json"
TIMING=$RUN/pipeline_timing.tsv; [ -f "$TIMING" ] || echo -e "stage\tsec" > "$TIMING"
run_stage(){ [ -n "$ONLY" ] && [ "$1" != "$ONLY" ] && return 1; [ "$1" -lt "$FROM" ] && return 1; return 0; }
t0(){ SS=$(date +%s); echo "[$(date +%H:%M:%S)] >>> stage $1"; }
t1(){ local e=$(date +%s); echo -e "$1\t$((e-SS))" >> "$TIMING"; echo "[$(date +%H:%M:%S)] <<< stage $1: $((e-SS))s"; }
fail(){ echo "!!! stage $1 failed, see $2" >&2; exit 1; }
waitall(){ local rc=0 p; for p in "${PIDS[@]}"; do wait "$p" || rc=1; done; PIDS=(); return $rc; }

echo "=== batch=$BATCH gpus='$GPUS' manifest=$MANIFEST from=$FROM only=${ONLY:-all} ==="

if run_stage 1; then t0 "1_traj_render"
  P1_ARG=""; [ -n "$PICKS_FILE" ] && P1_ARG="--picks_file $PICKS_FILE"
  $PIPE_PY scripts/run_render_dispatcher.py --manifest "$MANIFEST" --gpus "$GPUS" \
    --per_gpu $PER_GPU --output_base $RENDERS \
    --objects_root "$PIPE_OBJ_ROOT" $P1_ARG > "$RUN/1_render.log" 2>&1 || fail 1 "$RUN/1_render.log"
  t1 "1_traj_render"; fi

if run_stage 2; then t0 "2_cond_multiview"
  $PIPE_PY scripts/run_cond_render_dispatcher.py --manifest "$MANIFEST" --batch $BATCH \
    --gpus "$GPUS" --per_gpu $PER_GPU --objects_root "$PIPE_OBJ_ROOT" > "$RUN/2_cond.log" 2>&1 || fail 2 "$RUN/2_cond.log"
  t1 "2_cond_multiview"; fi

if run_stage 3; then t0 "3_prep"
  $PIPE_PY scripts/run_prep_dispatcher.py --manifest "$MANIFEST" \
    --render_base $RENDERS --out_base $PREP --workers 8 > "$RUN/3_prep.log" 2>&1 || fail 3 "$RUN/3_prep.log"
  t1 "3_prep"; fi

if run_stage 4; then t0 "4_v2v"
  $PIPE_PY scripts/build_inpaint_prompts.py --manifest "$MANIFEST" --prep "$PREP" --out "$V2V" \
    --shards $NGPU ${PICKS_FILE:+--picks_file "$PICKS_FILE"} > "$RUN/4_jobs.log" 2>&1 || fail 4 "$RUN/4_jobs.log"
  i=0; PIDS=()
  for gpu in $GPUS; do
    CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PIPE_PY \
      scripts/v2v_persistent_worker.py --jobs_json "$V2V/_jobs/_shard${i}.json" \
      --ckpt_dir "$PIPE_VACE_CKPT" --frame_num 81 --sample_steps 40 --guide_scale 3.5 >> "$RUN/4_v2v_gpu${gpu}.log" 2>&1 &
    PIDS+=($!); i=$((i+1))
  done
  waitall || fail 4 "$RUN/4_v2v_gpu*.log"
  t1 "4_v2v"; fi

if run_stage 5; then t0 "5_assemble_target"
  for d in $V2V/*/; do sid=$(basename "$d"); [ -f "$d/seed42_v2v.mp4" ] || continue
    mkdir -p "$DS/$sid"; cp "$d/seed42_v2v.mp4" "$DS/$sid/target.mp4"; done
  t1 "5_assemble_target"; fi

if run_stage 6; then t0 "6_gate_g2"
  $PIPE_PY scripts/curation/vlm/gate_e2e.py --ds $DS --stage g2 --picks_out "$RUN/g2_picks.json" \
    > "$RUN/6_gate_g2.log" 2>&1 || fail 6 "$RUN/6_gate_g2.log"
  t1 "6_gate_g2"; fi

if run_stage 7; then t0 "7_mvsam3d"
  $PIPE_MVSAM scripts/mvsam3d/run_mvsam3d_dispatcher.py --batch $BATCH --gpus "$GPUS" \
    --per_gpu $PER_GPU --picks_file "$RUN/g2_picks.json" --align_gpu $G1 > "$RUN/7_mvsam3d.log" 2>&1 || fail 7 "$RUN/7_mvsam3d.log"
  t1 "7_mvsam3d"; fi

if run_stage 8; then t0 "8_gate_g3"
  $PIPE_PY scripts/curation/vlm/gate_e2e.py --ds $DS --stage g3 > "$RUN/8_gate_g3.log" 2>&1 || fail 8 "$RUN/8_gate_g3.log"
  $PIPE_PY -c "import json,sys; r=json.load(open(sys.argv[1]))['rows']; print('\n'.join(x['sid'] for x in r if x['verdict']=='PASS'))" \
    "$DS/_gate_report.json" > "$RUN/final_pass.txt" || fail 8 "$DS/_gate_report.json"
  t1 "8_gate_g3"; fi

if run_stage 9; then t0 "9_caption"
  NTASK=$(( NGPU * PER_GPU )); k=0; PIDS=()
  for gpu in $GPUS; do for _ in $(seq $PER_GPU); do
    CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$PIPE_TARS_PP $PIPE_TARS scripts/caption_targets.py \
      --dataset_root "$DS" --sample_ids_file "$RUN/final_pass.txt" --shard $k/$NTASK >> "$RUN/9_caption.log" 2>&1 &
    PIDS+=($!); k=$((k+1))
  done; done
  waitall || fail 9 "$RUN/9_caption.log"
  t1 "9_caption"; fi

if run_stage 10; then t0 "10_normal"
  $PIPE_MVSAM scripts/mvsam3d/run_depth_dispatcher.py --batch $BATCH --sids_file "$RUN/final_pass.txt" \
    --gpus "$GPUS" --per_gpu $PER_GPU > "$RUN/10_depth.log" 2>&1 || fail 10 "$RUN/10_depth.log"
  $PIPE_PY scripts/depth_to_normal.py --ds $DS --sids_file "$RUN/final_pass.txt" \
    > "$RUN/10_normal.log" 2>&1 || fail 10 "$RUN/10_normal.log"
  t1 "10_normal"; fi

if run_stage 11; then t0 "11_export"
  $PIPE_PY scripts/export_dataset.py --batches $BATCH --out "$EXPORT" \
    > "$RUN/11_export.log" 2>&1 || fail 11 "$RUN/11_export.log"
  t1 "11_export"; fi

echo "dataset: $EXPORT/metadata.jsonl"
