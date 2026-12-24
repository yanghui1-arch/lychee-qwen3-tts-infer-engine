#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-balanced}"
model="${2:?usage: scripts/serve.sh {low_latency|balanced|throughput|sustained} /absolute/path/to/Qwen3-TTS-12Hz-1.7B-Base}"
case "$profile" in low_latency|balanced|throughput|sustained);;*)echo Invalid profile;exit 2;;esac
test -d "$model" || { echo "Download the official model and its speech_tokenizer first.";exit 2; }
model="$(realpath "$model")"
site=$(.venv/bin/python -c 'import pathlib,vllm_omni; print(pathlib.Path(vllm_omni.__file__).parent)')
engine="$PWD/.runtime/$profile"
if ! test -d "$engine/vllm_omni"; then
 mkdir -p "$(dirname "$engine")"
 stage="$(mktemp -d "$PWD/.runtime/build.XXXXXX")"
 cp -a "$site" "$stage/vllm_omni"
 patch -d "$stage" -p1 < "$PWD/patches/$profile.patch"
 mv "$stage" "$engine"
fi
export PYTHONPATH="$engine" VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SPEAKER_SAMPLES_DIR="$PWD/.runtime/speakers"
mkdir -p "$SPEAKER_SAMPLES_DIR"
if [[ $profile != low_latency ]];then
 export LYCHEE_CODEC_TABLES=1 LYCHEE_CODEC_SUFFIX=1 LYCHEE_CODEC_SUFFIX_MIN_CTX=32
 export LYCHEE_CODEC_SUFFIX_GRAPH_SHAPES=1:6:5,1:7:6,1:8:7,1:13:8,1:29:13,2:6:5
 if [[ $profile == sustained ]];then export LYCHEE_CODEC_SUFFIX_GRAPH_MIB=300 LYCHEE_CODEC_SUFFIX_GRAPH_SHAPES=1:6:5,1:7:6 FASTEST_FIRST_LANE=0; elif [[ $profile == throughput ]];then export LYCHEE_CODEC_SUFFIX_GRAPH_MIB=300; else export LYCHEE_CODEC_SUFFIX_GRAPH_MIB=600;fi
fi
exec .venv/bin/vllm serve "$model" --omni --host 127.0.0.1 --port "${PORT:-8091}" --deploy-config "$PWD/configs/$profile.yaml" --trust-remote-code
