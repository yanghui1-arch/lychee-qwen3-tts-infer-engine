#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install 'torch==2.11.0' 'vllm==0.24.0' 'vllm-omni==0.24.0' 'transformers==5.15.1' 'tokenizers==0.22.2'
