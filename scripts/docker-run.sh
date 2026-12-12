#!/usr/bin/env bash
# Run `python -m apc <args>` in the protocol-v1 image.
#   code     : this checkout, read-only at /work (the manifest records its commit and clean-tree state)
#   data     : $APC_DATA_DIR, read-only at /data (only when set; synthetic commands do not need it)
#   outputs  : $APC_OUTPUT_DIR or ./runs, at /out
#   network  : none (the pipeline never contacts any service)
# The image id is passed in as APC_IMAGE_ID and recorded in every run manifest.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
image="${APC_IMAGE:-apc:protocol-v1}"
out="${APC_OUTPUT_DIR:-$repo/runs}"
mkdir -p "$out"
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
args=(--rm --network none --cpus "${APC_DOCKER_CPUS:-8}"
      -v "$repo:/work:ro" -v "$out:/out"
      -e APC_IMAGE_ID="$image_id" -e APC_OUTPUT_DIR=/out)
if [[ -n "${APC_DATA_DIR:-}" ]]; then
  args+=(-v "$APC_DATA_DIR:/data:ro" -e APC_DATA_DIR=/data)
fi
exec docker run "${args[@]}" "$image" "$@"
