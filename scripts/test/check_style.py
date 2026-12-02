# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Checks the coding style of a change, as the pull-request workflow does.

    python scripts/test/check_style.py --base origin/main

Whole-repository checks (every tracked file):
    - Python files compile and stay within the 120-character hard limit.
    - Shell scripts pass `bash -n`.
    - JSON files parse.
    - The webpage's JavaScript passes `node --check` (skipped without node).

Checks of the change against the merge base with `--base` (the working tree,
so uncommitted edits count too):
    - The changed lines of Python files are formatted as `yapf` (the repo's
      `.style.yapf`) would format them. Lines the change does not touch are
      left alone, so older code never blocks a pull request.
    - New Python and shell files start with the copyright and SPDX header.

pylint runs separately: `python -m pylint spatialarena scripts test app`.
Exits with 1 if any check fails, printing every problem.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import py_compile
import re
import shutil
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HARD_LINE_LIMIT = 120
SPDX_LINE = "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0"
# Vendored code keeps its upstream formatting.
VENDORED_PREFIXES = ("spatialarena/eval/tnt_tools/",)
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _git(*args: str) -> str:
    """Runs git in the repository and returns its stdout."""
    return subprocess.run(["git", *args],
                          cwd=REPO_ROOT,
                          capture_output=True,
                          text=True,
                          check=True).stdout


def tracked_files(*patterns: str) -> list[str]:
    """Returns the tracked files matching the git pathspecs that exist."""
    names = _git("ls-files", "-z", "--", *patterns).split("\0")
    return [name for name in names if name and (REPO_ROOT / name).is_file()]


def changed_line_ranges(diff: str) -> dict[str, list[tuple[int, int]]]:
    """Parses a `git diff --unified=0` into the added line ranges per file.

    Args:
        diff: The diff text.

    Returns:
        For each file with added or modified lines, its (first, last) line
        numbers in the new version, 1-based and inclusive.
    """
    ranges: dict[str, list[tuple[int, int]]] = {}
    current = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[4:]
            current = path[2:] if path.startswith("b/") else None
            continue
        match = _HUNK.match(line)
        if match is None or current is None:
            continue
        first = int(match.group(1))
        count = 1 if match.group(2) is None else int(match.group(2))
        if count > 0:
            ranges.setdefault(current, []).append((first, first + count - 1))
    return ranges


def check_python_files(files: list[str]) -> list[str]:
    """Compiles each file and checks the hard line-length limit."""
    problems = []
    for name in files:
        path = REPO_ROOT / name
        try:
            py_compile.compile(str(path), doraise=True, cfile=None)
        except py_compile.PyCompileError as error:
            problems.append(f"{name}: does not compile: {error.msg}")
        lines = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(lines.splitlines(), start=1):
            if len(line) > HARD_LINE_LIMIT:
                problems.append(f"{name}:{number}: {len(line)} characters "
                                f"(limit {HARD_LINE_LIMIT})")
    return problems


def check_shell_files(files: list[str]) -> list[str]:
    """Runs `bash -n` on each shell script."""
    problems = []
    for name in files:
        completed = subprocess.run(["bash", "-n", name],
                                   cwd=REPO_ROOT,
                                   capture_output=True,
                                   text=True,
                                   check=False)
        if completed.returncode != 0:
            problems.append(f"{name}: bash -n: {completed.stderr.strip()}")
    return problems


def check_json_files(files: list[str]) -> list[str]:
    """Parses each JSON file."""
    problems = []
    for name in files:
        try:
            json.loads((REPO_ROOT / name).read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as error:
            problems.append(f"{name}: invalid JSON: {error}")
    return problems


def check_javascript_files(files: list[str]) -> list[str]:
    """Runs `node --check` on each script; skipped when node is missing."""
    if shutil.which("node") is None:
        print("check_style: node not found, JavaScript not checked")
        return []
    problems = []
    for name in files:
        completed = subprocess.run(["node", "--check", name],
                                   cwd=REPO_ROOT,
                                   capture_output=True,
                                   text=True,
                                   check=False)
        if completed.returncode != 0:
            problems.append(f"{name}: node --check: "
                            f"{completed.stderr.strip()}")
    return problems


def check_yapf(ranges: dict[str, list[tuple[int, int]]]) -> list[str]:
    """Checks that yapf leaves the changed lines of each file unchanged."""
    problems = []
    for name, file_ranges in sorted(ranges.items()):
        command = [sys.executable, "-m", "yapf", "--diff"]
        for first, last in file_ranges:
            command += ["--lines", f"{first}-{last}"]
        completed = subprocess.run([*command, name],
                                   cwd=REPO_ROOT,
                                   capture_output=True,
                                   text=True,
                                   check=False)
        if completed.stdout.strip():
            problems.append(f"{name}: changed lines are not yapf-formatted "
                            "(run `python -m yapf -i "
                            f"{name}`, or apply this diff):\n"
                            f"{completed.stdout.rstrip()}")
        elif completed.returncode not in (0, 1):
            problems.append(f"{name}: yapf failed: "
                            f"{completed.stderr.strip()}")
    return problems


def check_headers(files: list[str]) -> list[str]:
    """Checks that each new file has the SPDX header in its first lines."""
    problems = []
    for name in files:
        text = (REPO_ROOT / name).read_text(encoding="utf-8", errors="replace")
        if SPDX_LINE not in "\n".join(text.splitlines()[:5]):
            problems.append(f"{name}: new file without the copyright and "
                            "SPDX header (see AGENTS.md)")
    return problems


def _is_checked_python(name: str) -> bool:
    """Whether a path is first-party Python code."""
    return name.endswith(".py") and not name.startswith(VENDORED_PREFIXES)


def change_checks(base: str) -> list[str]:
    """Runs the checks of the change since the merge base with `base`."""
    merge_base = _git("merge-base", base, "HEAD").strip()
    diff = _git("diff", "--unified=0", "--no-color", "--no-ext-diff",
                "--diff-filter=AM", merge_base, "--", "*.py")
    ranges = {
        name: file_ranges
        for name, file_ranges in changed_line_ranges(diff).items()
        if _is_checked_python(name) and (REPO_ROOT / name).is_file()
    }
    added = _git("diff", "--name-only", "--diff-filter=A", merge_base, "--",
                 "*.py", "*.sh").split()
    added = [
        name for name in added
        if not name.startswith(VENDORED_PREFIXES) and (REPO_ROOT /
                                                       name).is_file()
    ]
    print(f"check_style: {len(ranges)} changed Python file(s), "
          f"{len(added)} new file(s) since {merge_base[:12]}")
    return check_yapf(ranges) + check_headers(added)


def main(argv: list[str] | None = None) -> int:
    """Runs the checks and prints every problem."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--base",
        help="Also check the change since the merge base with this ref "
        "(e.g. origin/main).")
    args = parser.parse_args(argv)

    python_files = tracked_files("*.py")
    problems = check_python_files(python_files)
    problems += check_shell_files(tracked_files("*.sh"))
    problems += check_json_files(tracked_files("*.json"))
    problems += check_javascript_files(tracked_files("app/*.js"))
    if args.base:
        problems += change_checks(args.base)

    for problem in problems:
        print(problem)
    print(f"check_style: {len(python_files)} Python files; "
          f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
