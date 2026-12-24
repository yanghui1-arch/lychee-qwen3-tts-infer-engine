#!/usr/bin/env bash
# Optional Linux-only MPS wrapper; never modifies global compute mode or GPU clocks.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v nvidia-cuda-mps-control >/dev/null || { echo 'NVIDIA MPS control utility not found'; exit 2; }
root=$(mktemp -d "${TMPDIR:-/tmp}/fastest-qwen3-mps.XXXXXX")
mkdir -m 700 "$root/pipe" "$root/log"
export CUDA_MPS_PIPE_DIRECTORY="$root/pipe" CUDA_MPS_LOG_DIRECTORY="$root/log"
child=''
cleanup(){
 if [[ -n $child ]] && kill -0 "$child" 2>/dev/null; then kill -TERM "$child"; wait "$child" || true; fi
 if [[ -f $CUDA_MPS_PIPE_DIRECTORY/nvidia-cuda-mps-control.pid ]]; then printf 'quit\n' | nvidia-cuda-mps-control || true; fi
 # Preserve the private driver logs for troubleshooting; no global daemon touched.
 echo "Private MPS logs: $root/log" >&2
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
nvidia-cuda-mps-control -d
test -f "$CUDA_MPS_PIPE_DIRECTORY/nvidia-cuda-mps-control.pid"
# All descendant stage workers inherit the private MPS pipe.
bash scripts/serve.sh sustained "${1:?usage: scripts/serve_mps.sh /absolute/path/to/Qwen3-TTS-12Hz-1.7B-Base}" & child=$!
wait "$child"
