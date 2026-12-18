"""Shared database paths for direct agent runs and the web bridge."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def database_path(*parts: str) -> str:
    root = Path(os.environ.get("RAG_DB_DIR") or REPO_ROOT / "db").expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    return str(root.joinpath(*parts))
