#!/usr/bin/env bash
# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

#SBATCH --job-name=dl-terrasky3d
#SBATCH --output=dl-terrasky3d_%j.log
#SBATCH --error=dl-terrasky3d_%j.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00

# HOME is unset under sbatch --export=NIL.
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}

set -euo pipefail

# TerraSky3D (CVPR 3DMV Workshop 2026, arXiv:2603.28287), CC BY 4.0, from HF
# dataset mattia-durso/TerraSky3D. Downloads the 12 official test scene tars
# (~17.5 GB total: 9 ground ~10.4 GB + 3 aerial+ground ~7.1 GB). The tars are
# kept intact; scripts/preprocess/materialize_terrasky3d.py reads the selected
# frames and COLMAP sparse models straight out of them.
#
# Usage: bash scripts/download/terrasky3d.sh [scene ...]
# Idempotent: archives that are already downloaded are reused.

DATA_ROOT_PATH=${DATA_ROOT_PATH:-${SPATIALARENA_ROOT:-$HOME/spatialarena}/benchmarks/SfM_source}
TERRASKY3D_PATH=${TERRASKY3D_PATH:-$DATA_ROOT_PATH/terrasky3d}
TERRASKY3D_REPO=${TERRASKY3D_REPO:-mattia-durso/TerraSky3D}
# Pinned revision of the HF dataset repo (read 2026-12-17).
TERRASKY3D_REVISION=${TERRASKY3D_REVISION:-86e15a103fe6bd11eff4c6e8bfc28ffba26ef179}
if [ -n "${PYTHON:-}" ]; then
    PYTHON_BIN=$PYTHON
elif [ -x "$HOME/anaconda3/envs/si_bench/bin/python" ]; then
    PYTHON_BIN=$HOME/anaconda3/envs/si_bench/bin/python
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=$(command -v python3)
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN=$(command -v python)
else
    echo "Error: python3/python not found; set PYTHON=/path/to/python" >&2
    exit 1
fi
# Keep the HF cache (and its xet chunk store) off the home quota.
export HF_HOME=${HF_HOME:-$DATA_ROOT_PATH/.hf_home}

if [ "$#" -gt 0 ]; then
    SCENES=("$@")
else
    SCENES=(
        graz_church
        graz_townhall
        graz_university
        munich_frauenkirche
        munich_marienplatz
        munich_theatine_church
        salzburg_andrakirche
        salzburg_recthe_altstadt
        vienna_state_opera
        udine_devils_bridge
        udine_fagagna_church
        udine_villalta_castle
    )
fi

mkdir -p "$TERRASKY3D_PATH"
for scene in "${SCENES[@]}"; do
    echo "[download] test/$scene.tar from $TERRASKY3D_REPO @ $TERRASKY3D_REVISION"
    TERRASKY3D_PATH="$TERRASKY3D_PATH" \
    TERRASKY3D_REPO="$TERRASKY3D_REPO" \
    TERRASKY3D_REVISION="$TERRASKY3D_REVISION" \
    SCENE="$scene" \
    "$PYTHON_BIN" - <<'PY'
import os
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id=os.environ["TERRASKY3D_REPO"],
    repo_type="dataset",
    filename=f"test/{os.environ['SCENE']}.tar",
    revision=os.environ["TERRASKY3D_REVISION"],
    local_dir=os.environ["TERRASKY3D_PATH"],
)
PY
done

cat <<EOF
TerraSky3D test tars ready under:
  $TERRASKY3D_PATH

Materialize into the canonical SfM layout with:
  python scripts/preprocess/materialize_terrasky3d.py \\
    --source_root "$TERRASKY3D_PATH" \\
    --benchmark_root "${SPATIALARENA_ROOT:-$HOME/spatialarena}/benchmarks"
EOF
