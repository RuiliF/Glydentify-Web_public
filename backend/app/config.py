"""Filesystem configuration for the Glydentify web backend.

The prediction model (``Glydentify``) is a separate repository that may be
checked out anywhere, so its location comes from the environment. The evidence
agent lives in this repository's ``agent/`` directory by default and can be
pointed elsewhere the same way.

Paths are resolved and validated at import time so a misconfigured checkout
fails at startup with an actionable message, rather than surfacing later as an
``ImportError`` for ``src.model`` or a silent subprocess failure.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_HINT = "See .env.example for the full list of settings."


def required_dir(var: str, description: str, default: Path | None = None) -> Path:
    """Resolve ``var`` (or ``default``) to an existing directory, or explain what is missing."""
    raw = os.environ.get(var, "").strip()
    if not raw and default is None:
        raise RuntimeError(f"{var} is not set; point it at {description}. {_HINT}")
    path = Path(raw).expanduser() if raw else default
    if not path.is_dir():
        raise RuntimeError(
            f"{var} is set to {raw!r}, which is not a directory. "
            f"It must point at {description}. {_HINT}"
        )
    return path.resolve()


def required_file(var: str, default: Path, description: str) -> Path:
    """Resolve ``var`` to an existing file, falling back to ``default``.

    Symlinks are deliberately not followed. A virtualenv interpreter is a
    symlink to the base interpreter, and it is the *path used to invoke it* that
    tells Python which environment to load — resolving it would silently drop
    the venv and run against system site-packages.
    """
    raw = os.environ.get(var, "").strip()
    path = Path(raw).expanduser() if raw else default
    if not path.is_file():
        source = f"{var} is set to {raw!r}, which" if raw else f"{path} (the default location)"
        raise RuntimeError(
            f"{source} is not a file. It must point at {description}. "
            f"Set {var} if it lives elsewhere. {_HINT}"
        )
    return Path(os.path.abspath(path))


def optional_path(var: str, default: Path) -> Path:
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser().resolve() if raw else default


def data_dir() -> Path:
    """Where prediction jobs and evidence results are written."""
    return optional_path("GLYDENTIFY_DATA_DIR", REPO_ROOT / "data")
