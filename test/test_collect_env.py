# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Tests for the bug-report environment collector."""

import json
import pathlib

from spatialarena import collect_env


def test_environment_kind_conda(tmp_path: pathlib.Path) -> None:
    (tmp_path / "conda-meta").mkdir()
    kind = collect_env.environment_kind(tmp_path, pathlib.Path("/usr"),
                                        {"CONDA_DEFAULT_ENV": "bench"})
    assert kind == "conda (bench)"


def test_environment_kind_uv_and_plain_venv(tmp_path: pathlib.Path) -> None:
    base = pathlib.Path("/usr")
    (tmp_path / "pyvenv.cfg").write_text("home = /usr/bin\nuv = 0.9.0\n")
    assert collect_env.environment_kind(tmp_path, base, {}) == "uv venv"
    (tmp_path / "pyvenv.cfg").write_text("home = /usr/bin\n")
    assert collect_env.environment_kind(tmp_path, base, {}) == "venv"


def test_environment_kind_system(tmp_path: pathlib.Path) -> None:
    assert collect_env.environment_kind(tmp_path, tmp_path, {}) == "system"


def test_report_hides_home_directory(capsys) -> None:
    assert collect_env.main(["--json"]) == 0
    output = capsys.readouterr().out
    report = json.loads(output)
    assert set(report) == {
        "system", "python", "spatialarena", "gpu", "packages"
    }
    assert str(pathlib.Path.home()) + "/" not in output
    assert collect_env.main([]) == 0
    assert "**python**" in capsys.readouterr().out
