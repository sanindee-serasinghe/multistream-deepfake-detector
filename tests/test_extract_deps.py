"""The pyproject extract extra and legacy/requirements-extract.txt stay in lockstep."""

from __future__ import annotations

import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _requirement_lines(path: Path) -> list[str]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return lines


def test_extract_extra_matches_requirements_file() -> None:
    requirements = _requirement_lines(_ROOT / "legacy" / "requirements-extract.txt")
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = pyproject["project"]["optional-dependencies"]["extract"]
    assert extra == requirements
    assert pyproject["project"]["requires-python"] == ">=3.11"
