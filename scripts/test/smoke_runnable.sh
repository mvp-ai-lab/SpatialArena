#!/bin/bash
# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

# Checks that the package and its command-line entry points run, without any
# dataset, checkpoint or GPU. The pull-request workflow runs it after
# `pip install -e .`; run it locally from the repository root:
#
#   bash scripts/test/smoke_runnable.sh
#
# 1. Prints the environment report (python -m spatialarena.collect_env).
# 2. Imports every spatialarena module. Modules whose only missing import is an
#    optional dependency (OPTIONAL_DEPS) are reported and skipped.
# 3. Runs --help of each command-line entry point.
# 4. Plans every config in configs/benchmark/ (the run matrix, no scripts).
#
# Plans resolve ${SPATIALARENA_ROOT} in the configs; it defaults to an empty
# temporary directory, so nothing is written to a real benchmark root.

set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python}"
export OPTIONAL_DEPS="${OPTIONAL_DEPS:-pyrender textual}"
scratch="$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/spatialarena-smoke.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
export SPATIALARENA_ROOT="${SPATIALARENA_ROOT:-$scratch}"

echo "::group::Environment"
"$PYTHON" -m spatialarena.collect_env
echo "::endgroup::"

echo "::group::Import every module"
"$PYTHON" - <<'EOF'
import importlib
import os
import pkgutil
import sys

import spatialarena

optional = set(os.environ["OPTIONAL_DEPS"].split())
failed = []
skipped = 0
modules = list(pkgutil.walk_packages(spatialarena.__path__, "spatialarena."))
for module in modules:
    try:
        importlib.import_module(module.name)
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] in optional:
            print(f"skipped {module.name} (optional {error.name})")
            skipped += 1
        else:
            failed.append(f"{module.name}: {error!r}")
    except Exception as error:  # pylint: disable=broad-exception-caught
        failed.append(f"{module.name}: {error!r}")
imported = len(modules) - len(failed) - skipped
print(f"imported {imported}/{len(modules)} modules, {skipped} skipped")
for line in failed:
    print(f"FAILED {line}", file=sys.stderr)
sys.exit(1 if failed else 0)
EOF
echo "::endgroup::"

echo "::group::Command-line --help"
for module in run_config dispatcher slam_protocol download collect_env; do
    echo "python -m spatialarena.$module --help"
    "$PYTHON" -m "spatialarena.$module" --help >/dev/null
done
echo "::endgroup::"

echo "::group::Plan every config"
for config in configs/benchmark/*.yaml; do
    "$PYTHON" -m spatialarena.run_config "$config" plan |
        tail -n 1 | sed "s|^|$config: |"
done
echo "::endgroup::"

echo "smoke_runnable: all checks passed"
