"""Offline regression tests for installation, data integrity, and LLM selection."""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]      # agent/
SCRIPTS = REPO_ROOT.parent / "scripts"               # setup scripts live at the repo root
sys.path.insert(0, str(SCRIPTS))

import build_training_db  # noqa: E402
import check_setup  # noqa: E402
from src.utils import llm_factory, paths  # noqa: E402


@pytest.fixture(autouse=True)
def clean_config(monkeypatch):
    for name in ("LLM_PROVIDER", "OLLAMA_MODEL", "OLLAMA_MODELS", "OPENAI_MODEL",
                 "RAG_DB_DIR", "GLYDENTIFY_TRAINING_DB"):
        monkeypatch.delenv(name, raising=False)


def write_csv(path, sequence="MASE", accession="shared"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Uniprot", "Sequence", "Nucleotide_Sugars"])
        writer.writeheader()
        writer.writerow({"Uniprot": accession, "Sequence": sequence, "Nucleotide_Sugars": "['UDP-Glucose']"})


@pytest.mark.parametrize("layout", ("tracked", "legacy"))
def test_training_builder_accepts_both_layouts_and_keeps_both_folds(tmp_path, layout):
    for fold in ("gta", "gtb"):
        name = f"{fold}/train.csv" if layout == "tracked" else f"{fold}_train.csv"
        write_csv(tmp_path / name, "ma se")
    out = tmp_path / "training.fasta"
    assert build_training_db.build_fasta(tmp_path, out) == 2
    assert out.read_text() == (
        ">shared|gta fold=gta donor=UDP-Glucose\nMASE\n"
        ">shared|gtb fold=gtb donor=UDP-Glucose\nMASE\n"
    )


def test_training_builder_prefers_tracked_sources(tmp_path):
    for fold in ("gta", "gtb"):
        write_csv(tmp_path / fold / "train.csv", "MASE")
        write_csv(tmp_path / f"{fold}_train.csv", "WRONG")
    out = tmp_path / "training.fasta"
    build_training_db.build_fasta(tmp_path, out)
    assert "WRONG" not in out.read_text()


def test_missing_fold_does_not_truncate_existing_fasta(tmp_path):
    write_csv(tmp_path / "gta/train.csv")
    out = tmp_path / "training.fasta"
    out.write_text("previous data")
    with pytest.raises(FileNotFoundError, match="gtb"):
        build_training_db.build_fasta(tmp_path, out)
    assert out.read_text() == "previous data"


def test_training_cli_missing_mmseqs_fails_before_writing(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "build_training_db.py"),
         "--data-dir", str(tmp_path), "--out", str(tmp_path / "output")],
        env={**os.environ, "PATH": ""}, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "install MMseqs2" in result.stderr
    assert not (tmp_path / "output").exists()


def test_database_root_is_shared_and_relative_to_repo(monkeypatch):
    monkeypatch.setenv("RAG_DB_DIR", "external-db")
    assert paths.database_path("training", "trainingDB") == str(paths.REPO_ROOT / "external-db/training/trainingDB")
    monkeypatch.setenv("RAG_DB_DIR", "/tmp/custom-rag-db")
    assert paths.database_path("CAZy.dmnd") == "/tmp/custom-rag-db/CAZy.dmnd"


def test_ollama_subset_and_default_follow_configuration(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODELS", "qwen3.5:9b,qwen3.5:27b")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:9b")
    config = llm_factory.get_model_config()
    assert config["default"] == "qwen3.5:9b"
    assert list(config["models"]) == ["qwen3.5:9b", "qwen3.5:27b"]
    with pytest.raises(ValueError, match="Unknown model"):
        llm_factory.resolve_model("gpt-oss:120b")


def test_openai_uses_configured_model_not_ollama_tag(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_MODEL", "deployment-model")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:9b")
    monkeypatch.setattr(llm_factory, "ChatOpenAI", lambda **kwargs: kwargs)
    assert llm_factory.get_model_config()["default"] == "deployment-model"
    assert llm_factory.get_llm()["model"] == "deployment-model"
    with pytest.raises(ValueError, match="Unknown model"):
        llm_factory.resolve_model("qwen3.5:9b")


@pytest.mark.parametrize("config", [
    {"LLM_PROVIDER": "invalid"},
    {"LLM_PROVIDER": "openai"},
    {"OLLAMA_MODELS": ""},
    {"OLLAMA_MODELS": "unknown"},
    {"OLLAMA_MODELS": "qwen3.5:9b", "OLLAMA_MODEL": "qwen3.5:27b"},
])
def test_invalid_llm_config_fails_clearly(monkeypatch, config):
    for name, value in config.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        llm_factory.get_model_config()


def test_runner_bad_model_exits_nonzero_with_progress(tmp_path):
    initial = tmp_path / "input.json"
    initial.write_text(json.dumps({"input_query": "MASE", "llm_model": "not-supported"}))
    output = tmp_path / "output"
    result = subprocess.run([sys.executable, str(REPO_ROOT / "runner.py"),
                             "--input", str(initial), "--output-dir", str(output)],
                            cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    progress = json.loads((output / "progress.json").read_text())
    assert progress["status"] == "error"
    assert progress["step"] == "config"


def test_preflight_reports_missing_mmseqs(monkeypatch):
    monkeypatch.setattr(check_setup.shutil, "which", lambda name: None if name == "mmseqs" else "/bin/" + name)
    errors = check_setup.check_setup()
    assert "Missing executable on PATH: mmseqs" in errors


def test_failed_createdb_preserves_existing_database(tmp_path):
    for fold in ("gta", "gtb"):
        write_csv(tmp_path / fold / "train.csv")
    output = tmp_path / "output"
    output.mkdir()
    for name in ("training.fasta", "trainingDB", "trainingDB.idx"):
        (output / name).write_text("previous")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "mmseqs"
    executable.write_text("#!/bin/sh\nexit 17\n")
    executable.chmod(0o755)
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "build_training_db.py"),
         "--data-dir", str(tmp_path), "--out", str(output)],
        env={**os.environ, "PATH": str(bin_dir)}, capture_output=True, text=True,
    )
    assert result.returncode != 0
    for name in ("training.fasta", "trainingDB", "trainingDB.idx"):
        assert (output / name).read_text() == "previous"


def test_preflight_checks_installed_ollama_subset(monkeypatch):
    import io
    monkeypatch.setenv("OLLAMA_MODELS", "qwen3.5:9b")
    monkeypatch.setattr(check_setup.urllib.request, "urlopen",
                        lambda *args, **kwargs: io.BytesIO(b'{"models": []}'))
    errors = check_setup.check_setup(check_llm=True)
    assert any("Ollama model not installed: qwen3.5:9b" in item for item in errors)


def test_setup_db_checks_tools_before_downloading(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("dirname", "curl", "gzip", "hmmpress", "mmseqs"):
        (bin_dir / name).symlink_to(shutil.which(name) or "/bin/false")
    result = subprocess.run(
        ["/bin/bash", str(SCRIPTS / "setup_db.sh"), str(tmp_path / "db")],
        env={"PATH": str(bin_dir), "GLYDENTIFY_MODEL_ROOT": str(tmp_path)},
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "makeblastdb is required" in result.stderr
    assert not (tmp_path / "db").exists()
