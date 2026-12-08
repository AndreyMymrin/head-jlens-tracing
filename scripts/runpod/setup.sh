#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
nvidia-smi
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch>=2.7' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[gpu,dev]'
python -m pip check
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m head_jlens_tracing.cli preflight --config configs/experiments/boxes/pilot.json --device cuda
