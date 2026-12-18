"""Stub out heavy ML dependencies so tests run without GPU or installed models."""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import MagicMock

# ── satisfy app.config before any app import ─────────────────────────────────
# config.py validates the model and agent checkout paths at import time, so the
# tests point them at a throwaway tree that has the right shape. Nothing is read
# from it: the modules those paths would load are stubbed below.

_FAKE_ROOT = Path(tempfile.mkdtemp(prefix="glydentify-web-tests-"))
(_FAKE_ROOT / "model" / "src").mkdir(parents=True, exist_ok=True)
(_FAKE_ROOT / "agent" / ".venv" / "bin").mkdir(parents=True, exist_ok=True)
(_FAKE_ROOT / "agent" / ".venv" / "bin" / "python").touch()
os.environ.setdefault("GLYDENTIFY_MODEL_ROOT", str(_FAKE_ROOT / "model"))
os.environ.setdefault("RAG_GLYDENTIFY_ROOT", str(_FAKE_ROOT / "agent"))
os.environ.setdefault("GLYDENTIFY_DATA_DIR", str(_FAKE_ROOT / "data"))


def _make_pkg(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = []  # type: ignore[attr-defined]
    mod.__package__ = name
    return mod


# ── build stub tree before any app imports ───────────────────────────────────

_STUBS = [
    "torch", "torch.nn", "torch.nn.functional", "torch.cuda",
    "numpy",
    "Bio", "Bio.PDB", "Bio.PDB.mmcifio", "Bio.SeqUtils",
    "esm", "esm.utils",
    "transformers",
    "src", "src.model", "src.utils",
]
for _name in _STUBS:
    if _name not in sys.modules:
        sys.modules[_name] = _make_pkg(_name)

# torch stubs
_torch = sys.modules["torch"]
_torch.cuda = sys.modules["torch.cuda"]  # type: ignore[attr-defined]
_torch.cuda.is_available = lambda: False  # type: ignore[attr-defined]
_torch.nn = sys.modules["torch.nn"]  # type: ignore[attr-defined]
_torch.nn.Module = object  # type: ignore[attr-defined]

# esm stubs
sys.modules["esm.utils"].encoding = types.ModuleType("encoding")  # type: ignore[attr-defined]

# Bio stubs
sys.modules["Bio.PDB"].MMCIFParser = object  # type: ignore[attr-defined]
sys.modules["Bio.PDB"].PDBIO = object  # type: ignore[attr-defined]
sys.modules["Bio.PDB"].PDBParser = object  # type: ignore[attr-defined]
sys.modules["Bio.PDB.mmcifio"].MMCIFIO = object  # type: ignore[attr-defined]
sys.modules["Bio.SeqUtils"].seq1 = lambda x: x  # type: ignore[attr-defined]

# numpy stubs
sys.modules["numpy"].ndarray = object  # type: ignore[attr-defined]
sys.modules["numpy"].array = lambda *a, **k: None  # type: ignore[attr-defined]

# transformers stubs
sys.modules["transformers"].AutoTokenizer = object  # type: ignore[attr-defined]

# src stubs
sys.modules["src.model"].GTDonorPredictor = object  # type: ignore[attr-defined]
sys.modules["src.utils"].get_struc_seq = lambda *a, **kw: None  # type: ignore[attr-defined]

# ── patch GlydentifyService so the module-level singleton doesn't blow up ────
import unittest.mock as _mock

_svc_patcher = _mock.patch(
    "app.glydentify_service.GlydentifyService.__init__",
    return_value=None,
)
_svc_patcher.start()
