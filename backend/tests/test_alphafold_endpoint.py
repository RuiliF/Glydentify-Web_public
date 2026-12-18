"""Tests for the POST /api/protein/alphafold endpoint.

Heavy ML dependencies are stubbed in conftest.py.
"""
from __future__ import annotations

import json
import urllib.error
from http.client import HTTPMessage
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import _normalize_afdb_accession

# ── unit tests for accession normalisation ──────────────────────────────────


def test_normalize_plain_accession():
    assert _normalize_afdb_accession("P16442") == "P16442"


def test_normalize_afdb_style_id():
    assert _normalize_afdb_accession("AF-P16442-F1-v6") == "P16442"


def test_normalize_afdb_model_style():
    assert _normalize_afdb_accession("AF-P16442-F1-model_v6") == "P16442"


def test_normalize_lowercase():
    assert _normalize_afdb_accession("p16442") == "P16442"


# ── integration tests through the FastAPI test client ───────────────────────

_MOCK_PREDICTION = [
    {
        "uniprotAccession": "P16442",
        "latestVersion": 6,
        "cifUrl": "https://alphafold.ebi.ac.uk/files/AF-P16442-F1-model_v6.cif",
    }
]
_MOCK_CIF = b"data_AF-P16442-F1-v6\n# stub cif"


def _make_urlopen_side_effect(meta_payload, cif_bytes):
    """Return a side_effect function that serves meta then cif responses."""
    call_count = {"n": 0}

    def _side_effect(req, timeout=None):
        call_count["n"] += 1
        resp = MagicMock()
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        if call_count["n"] == 1:
            resp.read.return_value = json.dumps(meta_payload).encode()
        else:
            resp.read.return_value = cif_bytes
        return resp

    return _side_effect


@pytest.fixture()
def client_and_svc():
    chain = MagicMock()
    chain.chain_id = "A"
    chain.residue_count = 42
    chain.sequence = "ACDE" * 10

    job_dir = MagicMock()
    job_dir.name = "job-test-123"

    svc = MagicMock()
    svc.device = "cpu"
    svc.create_job.return_value = job_dir
    svc.save_upload.return_value = Path("/tmp/AF-P16442-F1-model_v6.cif")
    svc.parse_chains.return_value = [chain]

    import app.main as main_mod

    with patch.object(main_mod, "service", svc):
        yield TestClient(main_mod.app, raise_server_exceptions=False), svc


class TestFetchAlphafold:
    def test_p16442_resolves_and_downloads(self, client_and_svc):
        client, svc = client_and_svc
        with patch(
            "urllib.request.urlopen",
            side_effect=_make_urlopen_side_effect(_MOCK_PREDICTION, _MOCK_CIF),
        ):
            resp = client.post("/api/protein/alphafold", json={"accession": "P16442"})

        assert resp.status_code == 200, resp.json()
        body = resp.json()
        assert body["job_id"] == "job-test-123"
        assert len(body["chains"]) == 1
        assert body["chains"][0]["chain_id"] == "A"

        call_args = svc.save_upload.call_args
        assert "v6" in call_args.args[1]

    def test_afdb_style_input_normalized(self, client_and_svc):
        client, _ = client_and_svc
        with patch(
            "urllib.request.urlopen",
            side_effect=_make_urlopen_side_effect(_MOCK_PREDICTION, _MOCK_CIF),
        ):
            resp = client.post(
                "/api/protein/alphafold", json={"accession": "AF-P16442-F1-v6"}
            )

        assert resp.status_code == 200

    def test_empty_afdb_api_result_returns_404(self, client_and_svc):
        client, _ = client_and_svc

        def _urlopen(req, timeout=None):
            resp = MagicMock()
            resp.__enter__ = lambda s: s
            resp.__exit__ = MagicMock(return_value=False)
            resp.read.return_value = b"[]"
            return resp

        with patch("urllib.request.urlopen", side_effect=_urlopen):
            resp = client.post("/api/protein/alphafold", json={"accession": "NOTREAL"})

        assert resp.status_code == 404
        assert "No AlphaFold structure found" in resp.json()["detail"]

    def test_metadata_404_returns_404(self, client_and_svc):
        client, _ = client_and_svc

        def _urlopen(req, timeout=None):
            raise urllib.error.HTTPError(url=req.full_url, code=404, msg="Not Found", hdrs=HTTPMessage(), fp=None)

        with patch("urllib.request.urlopen", side_effect=_urlopen):
            resp = client.post("/api/protein/alphafold", json={"accession": "NOTREAL"})

        assert resp.status_code == 404

    def test_metadata_502_on_server_error(self, client_and_svc):
        client, _ = client_and_svc

        def _urlopen(req, timeout=None):
            raise urllib.error.HTTPError(url=req.full_url, code=500, msg="Server Error", hdrs=HTTPMessage(), fp=None)

        with patch("urllib.request.urlopen", side_effect=_urlopen):
            resp = client.post("/api/protein/alphafold", json={"accession": "P16442"})

        assert resp.status_code == 502

    def test_cif_download_failure_returns_502(self, client_and_svc):
        client, _ = client_and_svc
        call_count = {"n": 0}

        def _urlopen(req, timeout=None):
            call_count["n"] += 1
            if call_count["n"] == 1:
                resp = MagicMock()
                resp.__enter__ = lambda s: s
                resp.__exit__ = MagicMock(return_value=False)
                resp.read.return_value = json.dumps(_MOCK_PREDICTION).encode()
                return resp
            raise urllib.error.HTTPError(url=req.full_url, code=503, msg="Service Unavailable", hdrs=HTTPMessage(), fp=None)

        with patch("urllib.request.urlopen", side_effect=_urlopen):
            resp = client.post("/api/protein/alphafold", json={"accession": "P16442"})

        assert resp.status_code == 502
        assert "CIF download failed" in resp.json()["detail"]
