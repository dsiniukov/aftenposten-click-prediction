#!/usr/bin/env bash
# Run `python -m apc.followup.experiment <stage> ...` in the protocol-v1 image (exploratory follow-up, not protocol-v1).
#   code     : this checkout, read-only at /work
#   data     : $APC_DATA_DIR, an apc-input/1 directory, read-only at /data (the restricted loader decodes development
#              rows only; docs/input-schema.md)
#   outputs  : runs/followup at /out (git-ignored)
#   v1 fits  : reconstruct stage only: fits/ of the two protocol-v1 selection runs, read-only under /v1sel (folds 1
#              and 2 are read; no assessment or evaluation run directory is mounted). The run directories are the
#              owner's and are not published; set APC_V1_SELECTION_DIR if they are not under runs/selection.
#   network  : none
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
image="${APC_IMAGE:-apc:protocol-v1}"
out="$repo/runs/followup"
mkdir -p "$out"
: "${APC_DATA_DIR:?set APC_DATA_DIR to an apc-input/1 directory (docs/input-schema.md)}"
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
args=(--rm --network none --cpus "${APC_DOCKER_CPUS:-8}"
      -v "$repo:/work:ro" -v "$out:/out" -v "$APC_DATA_DIR:/data:ro"
      -e APC_IMAGE_ID="$image_id" -e APC_OUTPUT_DIR=/out -e APC_DATA_DIR=/data)
if [[ "${1:-}" == "reconstruct" ]]; then
  sel="${APC_V1_SELECTION_DIR:-$repo/runs/selection}"
  args+=(-v "$sel/20261208T191518Z-4f19dc5-select-P-tuning/fits:/v1sel/tuning:ro"
         -v "$sel/20261208T210443Z-4f19dc5-select-all/fits:/v1sel/all:ro")
fi
exec docker run "${args[@]}" --entrypoint python "$image" -m apc.followup.experiment "$@"
