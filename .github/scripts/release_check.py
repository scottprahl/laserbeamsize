"""Check that the version and changelog are ready for a release.

- __version__ must be newer than every version tag on the origin remote.
- The first CHANGELOG.rst section must be "X.Y.Z (YYYY-MM-DD)" for that version.

Only the standard library is used, so no environment is needed to run this.
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO = "laserbeamsize"
ROOT = Path(__file__).resolve().parents[2]
VERSION = r"(\d+)\.(\d+)\.(\d+)"


def parse(text: str) -> tuple[int, ...] | None:
    """Return X.Y.Z or vX.Y.Z as a tuple of integers, or None for anything else."""
    match = re.fullmatch("v?" + VERSION, text)
    return tuple(int(part) for part in match.groups()) if match else None


def package_version() -> str:
    """Return __version__ without importing the package."""
    text = (ROOT / REPO / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "(.+)"$', text, re.MULTILINE)
    if match is None:
        sys.exit(f"❌ no __version__ found in {REPO}/__init__.py")
    return match.group(1)


def released_versions() -> list[tuple[int, ...]]:
    """Return every version tagged on origin; local tags can be out of date."""
    command = ["git", "ls-remote", "--tags", "--refs", "origin"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"❌ could not read the tags on origin:\n{result.stderr.strip()}")
    tags = [line.rsplit("/", 1)[-1] for line in result.stdout.splitlines()]
    return [version for version in map(parse, tags) if version is not None]


def changelog_problem(version: str) -> str | None:
    """Return what is wrong with the newest CHANGELOG.rst section, or None."""
    text = (ROOT / "CHANGELOG.rst").read_text(encoding="utf-8")
    match = re.search(r"^(.+)\n-{3,}$", text, re.MULTILINE)
    heading = match.group(1).strip() if match else ""
    dated = re.fullmatch(re.escape(version) + r" \((\d{4}-\d{2}-\d{2})\)", heading)
    if dated is None:
        return f'the first CHANGELOG.rst section is "{heading}", not "{version} (YYYY-MM-DD)"'
    try:
        date.fromisoformat(dated.group(1))
    except ValueError:
        return f"{dated.group(1)} in CHANGELOG.rst is not a valid date"
    return None


def main() -> None:
    """Report every problem, and exit with an error if there are any."""
    version = package_version()
    problems = []

    current = parse(version)
    newest = max(released_versions(), default=(0, 0, 0))
    if current is None:
        problems.append(f"__version__ is {version}, which is not X.Y.Z")
    elif current <= newest:
        problems.append(f"__version__ is {version}, but {'.'.join(map(str, newest))} is already tagged")

    problem = changelog_problem(version)
    if problem is not None:
        problems.append(problem)

    if problems:
        sys.exit("\n".join(f"❌ {text}" for text in problems))
    print(f"✅ {version} is ready to release")


if __name__ == "__main__":
    main()
