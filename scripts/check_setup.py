#!/usr/bin/env python3
"""Check RAG dependencies and data without running inference or paid API calls."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[1] / "agent"
sys.path.insert(0, str(AGENT_ROOT))
from src.utils.paths import database_path

BINARIES = ("diamond", "hmmscan", "blastp", "mmseqs", "foldseek")
MODULES = ("langgraph", "langchain_core", "langchain_openai", "langchain_ollama",
           "openai", "Bio", "numpy", "pandas", "requests", "bs4", "fitz", "markdown",
           "pydantic", "dotenv")
CORE_FILES = (
    "CAZy.dmnd", "dbCAN.hmm", "dbCAN.hmm.h3f", "dbCAN.hmm.h3i",
    "dbCAN.hmm.h3m", "dbCAN.hmm.h3p",
    *("swissprot_db." + suffix for suffix in ("pdb", "phr", "pin", "pot", "psq", "ptf", "pto")),
    "templates/1JG7.pdb", "templates/1KWS.pdb", "templates/3RCE.pdb",
)


def check_setup(check_llm: bool = False) -> list[str]:
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append(f"Use the agent's separate Python 3.12 environment (running {sys.version.split()[0]})")
    for name in MODULES:
        if importlib.util.find_spec(name) is None:
            errors.append(f"Missing Python module {name}; install agent/requirements.txt")
    for name in BINARIES:
        if not shutil.which(name):
            errors.append(f"Missing executable on PATH: {name}")
    paths = [Path(database_path(name)) for name in CORE_FILES]
    training = Path(os.getenv("GLYDENTIFY_TRAINING_DB") or database_path("training", "trainingDB")).expanduser()
    paths.extend(Path(str(training) + suffix) for suffix in ("", ".dbtype", ".index", "_h", "_h.dbtype", "_h.index"))
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty database file: {path}")
    try:
        from src.utils.llm_factory import get_model_config
        config = get_model_config()
        if config["provider"] == "openai":
            if not os.getenv("OPENAI_API_KEY", "").strip():
                errors.append("OPENAI_API_KEY is not set")
        elif check_llm:
            base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            with urllib.request.urlopen(base + "/api/tags", timeout=10) as response:
                installed = {item["name"] for item in json.load(response).get("models", [])}
            for model in config["models"]:
                if model not in installed:
                    errors.append(f"Ollama model not installed: {model}; pull it or restrict OLLAMA_MODELS")
    except Exception as exc:
        errors.append(f"LLM setup check failed: {exc}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-llm", action="store_true",
                        help="also query Ollama's installed model list; never sends an OpenAI request")
    args = parser.parse_args()
    errors = check_setup(args.check_llm)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        return 1
    print("Setup checks passed: Python modules, tools, core databases, and LLM configuration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
