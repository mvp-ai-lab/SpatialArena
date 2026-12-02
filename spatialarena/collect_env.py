# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Prints the running system and Python environment for a bug report.

    python -m spatialarena.collect_env          # Markdown, to paste in an issue
    python -m spatialarena.collect_env --json   # the same as JSON

The report covers the operating system, the Python interpreter and the kind of
environment it runs in (conda, venv, uv or the system Python), the versions of
SpatialArena's dependencies, PyTorch's CUDA build and the visible GPUs, and the
git commit of the checkout. The home directory is shown as `~`, so the report
can be posted publicly without the user name; nothing is sent anywhere.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
from typing import Any

# Distribution names, in the order of requirements.txt; textual and pytest are
# the optional `board` and `test` extras.
PACKAGES = (
    "numpy",
    "torch",
    "torchvision",
    "open3d",
    "opencv-python",
    "pycolmap",
    "scipy",
    "scikit-learn",
    "huggingface_hub",
    "trimesh",
    "viser",
    "tyro",
    "webdataset",
    "matplotlib",
    "pillow",
    "OpenEXR",
    "h5py",
    "PyYAML",
    "textual",
    "pytest",
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_NOT_FOUND = "not found"


def _redact(text: str) -> str:
    """Replaces the home directory in a path or command output with `~`."""
    home = str(pathlib.Path.home())
    if home in ("", "/"):
        return text
    return text.replace(home, "~")


def _run(command: list[str], cwd: pathlib.Path | None = None) -> str | None:
    """Runs a command and returns its stripped stdout, or None if it fails."""
    if shutil.which(command[0]) is None:
        return None
    try:
        completed = subprocess.run(command,
                                   cwd=cwd,
                                   capture_output=True,
                                   text=True,
                                   timeout=20,
                                   check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _os_name() -> str:
    """Returns the distribution name (Linux) or the platform description."""
    os_release = pathlib.Path("/etc/os-release")
    if os_release.is_file():
        for line in os_release.read_text(errors="replace").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return platform.platform()


def system_info() -> dict[str, Any]:
    """Returns the operating system, kernel, CPU and job system."""
    libc_name, libc_version = platform.libc_ver()
    slurm = _run(["sinfo", "--version"])
    return {
        "os": _os_name(),
        "kernel": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "libc": f"{libc_name} {libc_version}".strip() or _NOT_FOUND,
        "cpu_count": os.cpu_count(),
        "slurm": slurm or _NOT_FOUND,
    }


def environment_kind(prefix: pathlib.Path | None = None,
                     base_prefix: pathlib.Path | None = None,
                     environ: dict[str, str] | None = None) -> str:
    """Names the kind of Python environment that `prefix` is.

    Args:
        prefix: The environment's `sys.prefix` (default: the running one).
        base_prefix: The interpreter's `sys.base_prefix` (default: the running
            one). It differs from `prefix` inside a venv.
        environ: The environment variables (default: `os.environ`).

    Returns:
        "conda (<name>)", "uv venv", "venv", "virtualenv" or "system".
    """
    if prefix is None:
        prefix = pathlib.Path(sys.prefix)
    if base_prefix is None:
        base_prefix = pathlib.Path(sys.base_prefix)
    if environ is None:
        environ = dict(os.environ)
    if (prefix / "conda-meta").is_dir():
        name = environ.get("CONDA_DEFAULT_ENV") or prefix.name
        return f"conda ({name})"
    if prefix == base_prefix:
        return "system"
    config = prefix / "pyvenv.cfg"
    if config.is_file():
        keys = set()
        for line in config.read_text(errors="replace").splitlines():
            keys.add(line.split("=", 1)[0].strip().lower())
        if "uv" in keys:
            return "uv venv"
        if "virtualenv" in keys:
            return "virtualenv"
    return "venv"


def python_info() -> dict[str, Any]:
    """Returns the interpreter, its environment kind and its pip version."""
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": _redact(sys.executable),
        "environment": environment_kind(),
        "pip": package_version("pip"),
    }


def package_version(distribution: str) -> str:
    """Returns the installed version of a distribution, or "not found"."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return _NOT_FOUND


def spatialarena_info() -> dict[str, Any]:
    """Returns the installed version and the checkout's git state."""
    commit = _run(["git", "rev-parse", "--short=12", "HEAD"], cwd=_REPO_ROOT)
    changes = _run(["git", "status", "--porcelain", "--untracked-files=no"],
                   cwd=_REPO_ROOT)
    if commit is None:
        git_state = _NOT_FOUND
    elif changes:
        git_state = f"{commit} (with uncommitted changes)"
    else:
        git_state = commit
    return {
        "version": package_version("spatialarena"),
        "location": _redact(str(_REPO_ROOT)),
        "git_commit": git_state,
    }


def gpu_info() -> dict[str, Any]:
    """Returns PyTorch's CUDA build, the GPUs it sees and the driver."""
    info: dict[str, Any] = {
        "nvidia_driver": _NOT_FOUND,
        "nvcc": _NOT_FOUND,
    }
    driver = _run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if driver:
        info["nvidia_driver"] = driver.splitlines()[0].strip()
    nvcc = _run(["nvcc", "--version"])
    if nvcc:
        info["nvcc"] = nvcc.splitlines()[-1].strip()
    if importlib.util.find_spec("torch") is None:
        info["torch_cuda"] = "torch not installed"
        return info
    try:
        import torch  # pylint: disable=import-outside-toplevel
    except Exception as error:  # pylint: disable=broad-exception-caught
        info["torch_cuda"] = f"torch import failed: {error!r}"
        return info
    info["torch_cuda"] = torch.version.cuda or "CPU build"
    info["cuda_available"] = torch.cuda.is_available()
    info["cudnn"] = _NOT_FOUND
    if torch.cuda.is_available():
        info["cudnn"] = torch.backends.cudnn.version() or _NOT_FOUND
    gpus = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            memory_gb = properties.total_memory / 2**30
            gpus.append(f"{properties.name} ({memory_gb:.0f} GB, "
                        f"sm_{properties.major}{properties.minor})")
    info["gpus"] = gpus
    return info


def collect() -> dict[str, Any]:
    """Collects the full report."""
    return {
        "system": system_info(),
        "python": python_info(),
        "spatialarena": spatialarena_info(),
        "gpu": gpu_info(),
        "packages": {
            name: package_version(name) for name in PACKAGES
        },
    }


def to_markdown(report: dict[str, Any]) -> str:
    """Formats a report as a Markdown list, one section per heading."""
    lines = []
    for section, values in report.items():
        lines.append(f"**{section}**")
        for key, value in values.items():
            if isinstance(value, list):
                value = "; ".join(value) if value else "none"
            lines.append(f"- {key}: {value}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    """Prints the report."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json",
                        action="store_true",
                        help="Print JSON instead of Markdown.")
    args = parser.parse_args(argv)
    report = collect()
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(to_markdown(report), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
