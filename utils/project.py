"""Shared project paths used by command-line entry points."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve_project_path(path: Path | None, default: str | Path) -> Path:
    """Resolve an optional CLI/config path relative to the project root."""
    resolved = Path(default) if path is None else Path(path)
    return resolved if resolved.is_absolute() else ROOT / resolved


__all__ = ["ROOT", "resolve_project_path"]
