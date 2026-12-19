#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../config.sh"
mkdir -p "$PIPE_HDRI_DIR"
for name in photo_studio_01 kloofendal_misty_morning_puresky; do
  out="$PIPE_HDRI_DIR/${name}_2k.exr"
  [ -s "$out" ] && continue
  curl -fL --retry 3 -o "$out.part" "https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/${name}_2k.exr"
  mv "$out.part" "$out"
done
ls -lh "$PIPE_HDRI_DIR"
