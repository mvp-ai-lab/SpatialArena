#!/bin/bash
# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

#SBATCH --job-name=build-pi4-env
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00

# Builds the `pi4` conda env for PI4 (github.com/yyfz/Pi4). Pi4 pins torch 2.12.1 (cu126), triton 3.7.1 and a
# FlexGEMM commit (requirements-cu126.txt), which si_bench's torch 2.6 cannot host. The env also gets the few
# packages spatialarena.models needs to run a model and write its artifacts. The engine picks it for PI4
# (run_method_case_list.sh, PI4_BENCHMARK_PYTHON). Built on a GPU node: FlexGEMM compiles against CUDA.

set -euo pipefail

ENV_NAME=${ENV_NAME:-pi4}
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}  # unset under sbatch --export=NIL
CONDA_BASE=${CONDA_BASE:-${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")}}
CONDA_BASE=${CONDA_BASE:-$HOME/anaconda3}
SPATIALARENA_ROOT=${SPATIALARENA_ROOT:-$HOME/spatialarena}
PI4_CODE_PATH=${PI4_CODE_PATH:-${METHOD_CODE_ROOT:-$SPATIALARENA_ROOT/benchmarks/_model_codes}/Pi4}

# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
    conda create -n "$ENV_NAME" python=3.11 -y
fi
PYTHON="$CONDA_BASE/envs/$ENV_NAME/bin/python"
echo "Host: $(hostname)"
echo "Python: $PYTHON"
echo "Pi4 code: $PI4_CODE_PATH"

"$PYTHON" -m pip install --upgrade pip
# Pi4's own pins (torch, triton, FlexGEMM, its example extras). Pi4 itself is put on sys.path by --code_path,
# so it is installed without its dependencies again.
(cd "$PI4_CODE_PATH" && "$PYTHON" -m pip install -r requirements-cu126.txt)
# What spatialarena.models needs to run a model and export depth, cameras and points.
"$PYTHON" -m pip install scipy imageio plyfile PyYAML tqdm

"$PYTHON" - <<'EOF'
import torch
import flex_gemm  # noqa: F401
import pi4
import scipy  # noqa: F401
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("pi4", pi4.__file__)
EOF
