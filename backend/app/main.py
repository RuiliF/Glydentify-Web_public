from __future__ import annotations

import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from . import config
from .glydentify_service import GlydentifyService
from .protein_resolve import resolve_protein
from .evidence_service import EvidenceService
from .safety import (
    GpuGate,
    MAX_UPLOAD_BYTES,
    PublicRateLimitMiddleware,
    QueueFullError,
    assert_data_capacity,
)

DATA_DIR = config.data_dir()
JOBS_DIR = DATA_DIR / "jobs"
EVIDENCE_DIR = DATA_DIR / "evidence"

from .usage import emitter as usage, context as usage_context, CorrelationMiddleware
import time as _usage_time
import uuid as _usage_uuid

app = FastAPI(title="Glydentify Web API", version="0.2.0")
_default_cors_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
_extra_cors_origins = [
    origin.strip()
    for origin in os.environ.get("GLYDENTIFY_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_cors_origins + _extra_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(PublicRateLimitMiddleware)
if CorrelationMiddleware is not None:
    app.add_middleware(CorrelationMiddleware)
service = GlydentifyService(JOBS_DIR)
GPU_GATE = GpuGate(max_waiting=int(os.environ.get("PREDICTION_MAX_QUEUED", "8")))
evidence_service = EvidenceService(
    EVIDENCE_DIR,
    jobs_dir=JOBS_DIR,
)


async def _read_upload(file: UploadFile) -> bytes:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Structure uploads are limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB.",
        )
    return content


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class ChainResponse(BaseModel):
    job_id: str
    structure_file: str
    chains: list[dict]


class ResolveRequest(BaseModel):
    query: str


class VerifyRequest(BaseModel):
    job_id: str | None = None
    query: str
    resolved_entity: dict | None = None
    prediction: dict | None = None
    force_refresh: bool = False
    literature_search_mode: str = "fast"
    max_literature_candidates: int | None = None
    max_homologs_to_search: int | None = None
    include_cazy_family_sweep: bool | None = None
    include_tier_b_homologs: bool | None = None
    full_text_policy: str | None = None
    llm_model: str | None = None


class TrainingSimilarityRequest(BaseModel):
    sequence: str
    fold: str | None = None


class AlphaFoldRequest(BaseModel):
    accession: str


class SaprotSequenceRequest(BaseModel):
    job_id: str
    chain_id: str
    plddt_threshold: float = 70.0


_AFDB_META_URL = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
_AFDB_FILES_URL = "https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v{version}.cif"
_AFDB_ACCESSION_RE = __import__("re").compile(
    r"^(?:AF-)?([A-Z0-9]+?)(?:-F\d+)?(?:-(?:model_)?v\d+)?$", __import__("re").IGNORECASE
)


def _write_job_manifest(job_dir, **fields) -> None:
    """Record what a job is about, merged into <job>/job.json.

    A job directory otherwise only holds files, so nothing states which protein
    it belongs to. Persisting the accession, sequence and structure origin means
    a job can be re-opened later -- from an evidence link, say -- without
    re-deriving any of it or re-fetching the structure.
    """
    path = job_dir / "job.json"
    current: dict = {}
    if path.exists():
        try:
            current = json.loads(path.read_text())
        except Exception:
            current = {}
    current.update({k: v for k, v in fields.items() if v is not None})
    current.setdefault("job_id", job_dir.name)
    current.setdefault(
        "created_at", __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat()
    )
    try:
        path.write_text(json.dumps(current, indent=2))
    except Exception:
        pass


def _chain_payload(chains) -> list[dict]:
    return [
        {
            "chain_id": c.chain_id,
            "residue_count": c.residue_count,
            "sequence": c.sequence,
            "sequence_preview": c.sequence[:40],
        }
        for c in chains
    ]


def _normalize_afdb_accession(raw: str) -> str:
    m = _AFDB_ACCESSION_RE.match(raw.strip())
    if not m:
        return raw.strip().upper()
    return m.group(1).upper()


# ---------------------------------------------------------------------------
# Health / misc
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict:
    rag_db = Path(
        os.environ.get("RAG_DB_DIR", str(config.REPO_ROOT / "agent" / "db"))
    )
    required_tools = ("diamond", "hmmscan", "blastp", "mmseqs", "foldseek")
    missing_tools = [name for name in required_tools if shutil.which(name) is None]
    db_ready = all(
        (rag_db / name).is_file()
        for name in ("CAZy.dmnd", "dbCAN.hmm", "training/trainingDB")
    )
    return {
        "ok": True,
        "device": getattr(service, "device", "unknown"),
        "rag_ready": db_ready and not missing_tools,
        "missing_tools": missing_tools,
        "gpu_queue": GPU_GATE.status(),
        "active_work": service.status(),
        "evidence_queue": evidence_service.status(),
        "retention": "indefinite",
    }


@app.get("/api/donors")
def donors(model_type: str, fold: str) -> dict:
    try:
        return {"donors": service.list_donors(model_type, fold)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Protein lookup
# ---------------------------------------------------------------------------


@app.post("/api/protein/resolve")
def protein_resolve(body: ResolveRequest) -> dict:
    """
    Resolve a UniProt accession, NCBI accession, gene/protein name, or raw
    amino-acid sequence to a canonical entity.
    """
    try:
        result = resolve_protein(body.query)
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sequence/training-similarity")
def sequence_training_similarity(body: TrainingSimilarityRequest) -> dict:
    """How close a sequence is to the training data, before any prediction.

    Surfaced next to the input so a user can see whether they are asking the
    model about something it has seen relatives of, or something out of
    distribution -- possibly not a glycosyltransferase at all. It never blocks a
    prediction; it qualifies how much to trust one.
    """
    from .evidence_service import training_similarity

    try:
        return training_similarity(body.sequence, body.fold)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/protein/alphafold")
def fetch_alphafold(body: AlphaFoldRequest) -> dict:
    """
    Fetch the AlphaFold CIF for a UniProt accession, save it to a new job,
    parse chains, and return the same {job_id, chains} shape as
    /api/structures/chains so the frontend can treat it identically.
    """
    assert_data_capacity(DATA_DIR)
    accession = _normalize_afdb_accession(body.accession)

    # --- resolve CIF URL via AFDB prediction API ---
    meta_url = _AFDB_META_URL.format(accession=accession)
    try:
        req = urllib.request.Request(meta_url, headers={"User-Agent": "Glydentify-Web/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            predictions = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise HTTPException(
                status_code=404,
                detail=f"No AlphaFold structure found for {accession}.",
            ) from exc
        raise HTTPException(
            status_code=502, detail=f"AlphaFold metadata fetch failed: {exc}"
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"AlphaFold metadata fetch failed: {exc}"
        ) from exc

    # pick the UniProt-canonical entry (uniprotAccession matches exactly)
    entry = next(
        (p for p in predictions if p.get("uniprotAccession", "").upper() == accession),
        predictions[0] if predictions else None,
    )
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"No AlphaFold structure found for {accession}.",
        )

    # derive cif_url and version label
    cif_url: str | None = entry.get("cifUrl")
    version: str = str(entry.get("latestVersion") or entry.get("entryVersion") or "")
    if cif_url is None:
        if not version:
            # try allVersions list as last resort
            all_versions = entry.get("allVersions") or []
            if all_versions:
                version = str(max(int(v) for v in all_versions))
        if version:
            cif_url = _AFDB_FILES_URL.format(accession=accession, version=version)
        else:
            raise HTTPException(
                status_code=404,
                detail=f"No AlphaFold structure found for {accession}.",
            )

    # --- download the CIF ---
    try:
        req = urllib.request.Request(cif_url, headers={"User-Agent": "Glydentify-Web/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cif_bytes = resp.read(MAX_UPLOAD_BYTES + 1)
            if len(cif_bytes) > MAX_UPLOAD_BYTES:
                raise ValueError("AlphaFold structure exceeds the public size limit.")
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"AlphaFold CIF download failed ({cif_url}): {exc}",
        ) from exc

    version_label = version or "unknown"
    filename = f"AF-{accession}-F1-model_v{version_label}.cif"

    try:
        job_dir = service.create_job()
        struct_path = service.save_upload(job_dir, filename, cif_bytes)
        chains = service.parse_chains(struct_path)
        _write_job_manifest(
            job_dir,
            accession=accession,
            structure_file=struct_path.name,
            structure_source="alphafold",
            structure_url=cif_url,
            chains=_chain_payload(chains),
            sequence=chains[0].sequence if chains else None,
        )
        return {
            "job_id": job_dir.name,
            "structure_file": struct_path.name,
            "chains": [
                {
                    "chain_id": chain.chain_id,
                    "residue_count": chain.residue_count,
                    "sequence": chain.sequence,
                    "sequence_preview": chain.sequence[:40],
                }
                for chain in chains
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/structures/saprot_sequence")
def saprot_sequence(body: SaprotSequenceRequest) -> dict:
    """
    Run Foldseek on a previously uploaded structure and return the SaProt
    combined sequence for the requested chain.
    """
    job_dir = JOBS_DIR / body.job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404, detail="Job not found.")
    try:
        seq = service.get_saprot_sequence(job_dir, body.chain_id, body.plddt_threshold)
        return {"saprot_sequence": seq}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Structure / prediction
# ---------------------------------------------------------------------------


@app.post("/api/structures/chains", response_model=ChainResponse)
async def structure_chains(file: UploadFile = File(...)) -> dict:
    try:
        assert_data_capacity(DATA_DIR)
        job_dir = service.create_job()
        content = await _read_upload(file)
        struct_path = service.save_upload(job_dir, file.filename or "input.cif", content)
        chains = service.parse_chains(struct_path)
        _write_job_manifest(
            job_dir,
            structure_file=struct_path.name,
            structure_source="upload",
            original_filename=file.filename,
            chains=_chain_payload(chains),
            sequence=chains[0].sequence if chains else None,
        )
        return {
            "job_id": job_dir.name,
            "structure_file": struct_path.name,
            "chains": [
                {
                    "chain_id": chain.chain_id,
                    "residue_count": chain.residue_count,
                    "sequence": chain.sequence,
                    "sequence_preview": chain.sequence[:40],
                }
                for chain in chains
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
async def predict(
    model_type: Annotated[str, Form()],
    fold: Annotated[str, Form()],
    donor: Annotated[str, Form()],
    sequence: Annotated[str | None, Form()] = None,
    saprot_sequence: Annotated[str | None, Form()] = None,
    chain_id: Annotated[str | None, Form()] = None,
    plddt_threshold: Annotated[float, Form()] = 70.0,
    job_id: Annotated[str | None, Form()] = None,
    resolved_entity_json: Annotated[str | None, Form()] = None,
    file: UploadFile | None = File(default=None),
) -> dict:
    usage_id = str(_usage_uuid.uuid4())
    usage_token = usage_context.set({**usage_context.get(), "job_id":usage_id})
    usage_submitted = _usage_time.monotonic()
    usage.emit("prediction_submitted", job_id=usage_id)
    try:
        assert_data_capacity(DATA_DIR)
        if job_id:
            job_dir = JOBS_DIR / job_id
            if not job_dir.exists():
                raise ValueError("Unknown job_id.")
        else:
            job_dir = service.create_job()

        structure_path = None
        for candidate in ("input.pdb", "input.cif"):
            path = job_dir / candidate
            if path.exists():
                structure_path = path
                break
        if file is not None:
            structure_path = service.save_upload(
                job_dir, file.filename or "input.cif", await _read_upload(file)
            )

        # Persist resolved entity metadata alongside the job so it can be
        # forwarded to the evidence engine later.
        resolved_entity: dict | None = None
        if resolved_entity_json:
            try:
                resolved_entity = json.loads(resolved_entity_json)
                (job_dir / "resolved_entity.json").write_text(
                    json.dumps(resolved_entity)
                )
            except Exception:
                pass

        result = await run_in_threadpool(
            GPU_GATE.run,
            lambda: service.predict(
                model_type=model_type,
                fold=fold,
                sequence=sequence,
                saprot_sequence=saprot_sequence,
                structure_path=structure_path,
                chain_id=chain_id,
                donor=donor,
                plddt_threshold=plddt_threshold,
            ),
            f"prediction:{model_type}/{fold}",
        )
        # Store sequence-only attention alongside the job for public downloads.
        attention_path = Path(result["attention_csv"])
        job_attention_path = job_dir / "attention.csv"
        if attention_path != job_attention_path:
            shutil.move(str(attention_path), str(job_attention_path))
            result["attention_csv"] = str(job_attention_path)
        result["job_id"] = job_dir.name
        # Part of the prediction's context, and needed to restore the view later.
        result["chain_id"] = chain_id
        _write_job_manifest(
            job_dir,
            sequence=sequence or (result.get("sequence") if isinstance(result, dict) else None),
            chain_id=chain_id,
            model_type=model_type,
            fold=fold,
            donor=result.get("donor", donor),
            structure_file=structure_path.name if structure_path else None,
            accession=(resolved_entity or {}).get("primary_id"),
            resolved_entity=resolved_entity,
        )
        # Saved so an evidence link can restore the viewer, attention and scores
        # without re-running inference.
        try:
            (job_dir / "prediction.json").write_text(json.dumps(result))
        except Exception:
            pass
        return result
    except QueueFullError as exc:
        usage.emit("queue_rejected", job_id=usage_id, error_code="capacity", route_name="prediction")
        usage.emit("prediction_failed", job_id=usage_id, error_code="capacity")
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "60"}) from exc
    except HTTPException:
        usage.emit("prediction_failed", job_id=usage_id, error_code="validation")
        raise
    except Exception as exc:
        # GPU slot records compute failures; this is pre-start validation only.
        if not usage_context.get().get("prediction_started"):
            usage.emit("prediction_failed", job_id=usage_id, error_code="validation")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        usage_context.reset(usage_token)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    """Re-open a previous prediction job: its chains and, if available, its
    prediction. Used to restore the sequence, structure and attention view when
    a verification is retrieved by key."""
    job_dir = JOBS_DIR / job_id
    if not job_dir.is_dir() or "/" in job_id or ".." in job_id:
        raise HTTPException(status_code=404, detail="Unknown job.")
    try:
        struct_path = service.find_structure_file(job_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Job has no structure.") from None
    try:
        chains = service.parse_chains(struct_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prediction = None
    pred_path = job_dir / "prediction.json"
    if pred_path.exists():
        try:
            prediction = json.loads(pred_path.read_text())
        except Exception:
            prediction = None

    manifest = {}
    manifest_path = job_dir / "job.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = {}

    return {
        "job_id": job_id,
        "manifest": manifest,
        "accession": manifest.get("accession"),
        "structure_source": manifest.get("structure_source"),
        "structure_file": struct_path.name,
        "chains": [
            {
                "chain_id": c.chain_id,
                "residue_count": c.residue_count,
                "sequence": c.sequence,
                "sequence_preview": c.sequence[:40],
            }
            for c in chains
        ],
        "prediction": prediction,
    }


@app.get("/api/jobs/{job_id}/download/{artifact}")
def download(job_id: str, artifact: str) -> FileResponse:
    allowed = {
        "attention.csv": JOBS_DIR / job_id / "attention.csv",
        "attention_annotated.cif": JOBS_DIR / job_id / "attention_annotated.cif",
        "input.cif": JOBS_DIR / job_id / "input.cif",
        "input.pdb": JOBS_DIR / job_id / "input.pdb",
    }
    if artifact not in allowed or not allowed[artifact].exists():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(str(allowed[artifact]), filename=artifact)


# ---------------------------------------------------------------------------
# Evidence verification
# ---------------------------------------------------------------------------


@app.get("/api/evidence/models")
def evidence_models() -> dict:
    """Models available for evidence verification, and which is the default."""
    from .evidence_service import AVAILABLE_LLM_MODELS, DEFAULT_LLM_MODEL

    return {
        "default": DEFAULT_LLM_MODEL,
        "models": [
            {"id": mid, **(meta or {})}
            for mid, meta in AVAILABLE_LLM_MODELS.items()
        ],
    }


@app.post("/api/evidence/verify")
def evidence_verify(body: VerifyRequest) -> dict:
    """
    Start or reuse an evidence verification job.

    When force_refresh=False (default) and an existing verification for
    the same protein/sequence is cached, the cached result is returned.
    """
    try:
        assert_data_capacity(DATA_DIR)
        resolved_entity = body.resolved_entity

        # If job_id supplied and no resolved_entity provided, load from disk.
        if body.job_id and not resolved_entity:
            meta_path = JOBS_DIR / body.job_id / "resolved_entity.json"
            if meta_path.exists():
                try:
                    resolved_entity = json.loads(meta_path.read_text())
                except Exception:
                    pass

        search_options = {
            "literature_search_mode": body.literature_search_mode,
            "max_literature_candidates": body.max_literature_candidates,
            "max_homologs_to_search": body.max_homologs_to_search,
            "include_cazy_family_sweep": body.include_cazy_family_sweep,
            "include_tier_b_homologs": body.include_tier_b_homologs,
            "full_text_policy": body.full_text_policy,
        }
        verification_id, reused = evidence_service.start_or_reuse(
            llm_model=body.llm_model,
            job_id=body.job_id or "",
            query=body.query,
            resolved_entity=resolved_entity,
            prediction=body.prediction,
            force_refresh=body.force_refresh,
            search_options=search_options,
        )
        if reused:
            usage.emit("cache_reused", route_name="evidence")
        return {
            "verification_id": verification_id,
            "status": "running" if not reused else "reused",
            "reused": reused,
        }
    except QueueFullError as exc:
        usage.emit("queue_rejected", route_name="evidence", error_code="capacity")
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "300"}) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/evidence/{verification_id}")
def evidence_status(verification_id: str) -> dict:
    """
    Poll for evidence verification status and summary.
    """
    result = evidence_service.get_status(verification_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Verification job not found.")
    return result


@app.get("/api/evidence/{verification_id}/download/{artifact}")
def evidence_download(verification_id: str, artifact: str) -> FileResponse:
    """
    Download a job-local evidence artifact.
    Allowed: artifacts.json, report.md, report.html, conversation_history.json,
             report_<name>.md, report_<name>.html
    """
    path = evidence_service.get_artifact_path(verification_id, artifact)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(str(path), filename=artifact)
