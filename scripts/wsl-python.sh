#!/usr/bin/env bash
# Run a project module using the CUDA libraries installed in the WSL environment.
set -euo pipefail
cd "$(dirname "$0")/.."
venv="$PWD/.venv_wsl"
nvidia="$venv/lib/python3.11/site-packages/nvidia"
libraries=$(find "$nvidia" -type d -name lib | sort | paste -sd:)
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$nvidia/cuda_nvcc/bin:$venv/bin:$PATH"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
export TF_CUDNN_USE_AUTOTUNE="${TF_CUDNN_USE_AUTOTUNE:-0}"
export TF_CUDNN_WORKSPACE_LIMIT_IN_MB=64
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$nvidia/cuda_nvcc"
exec "$venv/bin/python" -u "$@"
