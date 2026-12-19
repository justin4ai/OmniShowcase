export PIPE_REPO="${PIPE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export PIPE_OUT="$(realpath -m "${PIPE_OUT:-$PIPE_REPO/output}")"

export PIPE_PY="${PIPE_PY:-python}"
export PIPE_MVSAM="${PIPE_MVSAM:-$PIPE_PY}"
export PIPE_TARS="${PIPE_TARS:-python}"
export PIPE_FFMPEG="${PIPE_FFMPEG:-ffmpeg}"

export PIPE_VACE_ROOT="${PIPE_VACE_ROOT:-$PIPE_REPO/ext/VACE}"
export PIPE_VACE_CKPT="${PIPE_VACE_CKPT:-$PIPE_VACE_ROOT/models/Wan2.1-VACE-14B}"
export PIPE_MVSAM_ROOT="${PIPE_MVSAM_ROOT:-$PIPE_REPO/ext/MV-SAM3D}"
export PIPE_TARS_PP="${PIPE_TARS_PP:-$PIPE_REPO/ext/tarsier}"
export PIPE_TARS_CKPT="${PIPE_TARS_CKPT:-omni-research/Tarsier2-7b-0115}"
export PIPE_TARS_CFG="${PIPE_TARS_CFG:-$PIPE_TARS_PP/configs/tarser2_default_config.yaml}"
export PIPE_BLENDER="${PIPE_BLENDER:-$PIPE_REPO/ext/blender-5.1.0-linux-x64/blender}"
export PIPE_BLENDER_LIBS="${PIPE_BLENDER_LIBS:-}"
if [ -n "$PIPE_BLENDER_LIBS" ]; then export LD_LIBRARY_PATH="$PIPE_BLENDER_LIBS:${LD_LIBRARY_PATH:-}"; fi

export PIPE_OBJ_ROOT="${PIPE_OBJ_ROOT:-$PIPE_REPO/data/objects}"
export PIPE_THUMB_DIR="${PIPE_THUMB_DIR:-$PIPE_OUT/thumbnails}"
export PIPE_HDRI_DIR="${PIPE_HDRI_DIR:-$PIPE_REPO/assets/hdri_extra}"
export PIPE_HDRI="${PIPE_HDRI:-$PIPE_HDRI_DIR/photo_studio_01_2k.exr}"

export VLM_BASE_URL="${VLM_BASE_URL:-https://generativelanguage.googleapis.com/v1beta/openai/}"
