"""
Evidence engine bridge for the Glydentify web backend.

Launches the evidence agent (agent/) as a subprocess, tracks job progress, caches
results by accession or sequence hash, and serves artifacts.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from .safety import QueueFullError

RAG_ROOT = config.required_dir(
    "RAG_GLYDENTIFY_ROOT", "the evidence agent directory", config.REPO_ROOT / "agent"
)
# The agent needs its own Python 3.12 environment; the backend runs under
# Python 3.10 with the model's torch stack, and the two cannot be merged.
RAG_PYTHON = config.required_file(
    "RAG_GLYDENTIFY_PYTHON",
    RAG_ROOT / ".venv" / "bin" / "python",
    "the Python interpreter of the agent's virtualenv",
)
AGENT_VERSION = "v7"

# How many agent runs may execute at once. Each uses the remote LLM and local
# database/literature tools, so the useful default remains low; raising it trades
# latency under load for more pressure on the remote model and compute node.
MAX_CONCURRENT_RUNS = max(1, int(os.environ.get("EVIDENCE_MAX_CONCURRENT", "1")))
MAX_QUEUED_RUNS = max(1, int(os.environ.get("EVIDENCE_MAX_QUEUED", "20")))

# The agent owns the list of selectable models, but it runs
# on an incompatible interpreter, so we ask it rather than keeping a second copy
# here that could drift. One subprocess call at import; falls back to a
# conservative default if the agent cannot be reached, so the backend still
# starts and prediction keeps working.
DEFAULT_LLM_MODEL = "qwen3.5:27b"


def _load_available_models() -> tuple[dict, str]:
    script = (
        "import json;"
        "from src.utils.llm_factory import get_model_config;"
        "c=get_model_config();"
        "print(json.dumps({'models': c['models'], 'default': c['default']}))"
    )
    try:
        proc = subprocess.run(
            [str(RAG_PYTHON), "-c", script],
            cwd=str(RAG_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        models = payload["models"]
        default = payload["default"]
        if models and default in models:
            return models, default
    except Exception as exc:  # noqa: BLE001 - never block startup on this
        print(f"warning: could not read model list from the agent ({exc});"
              f" falling back to {DEFAULT_LLM_MODEL}")
    return {DEFAULT_LLM_MODEL: {"label": DEFAULT_LLM_MODEL}}, DEFAULT_LLM_MODEL


AVAILABLE_LLM_MODELS, DEFAULT_LLM_MODEL = _load_available_models()

# Training-set similarity is computed by the agent's tool rather than
# reimplemented here: the band thresholds and MMseqs2 invocation should have one
# definition, and this backend runs on a different interpreter. Results are
# cached per (sequence, fold) because the answer cannot change unless the
# training database is rebuilt.
_TRAINING_SIM_CACHE: dict[tuple[str, str], dict] = {}
_TRAINING_SIM_LOCK = threading.Lock()


def training_similarity(sequence: str, fold: str | None = None) -> dict:
    """Max identity of ``sequence`` to the Glydentify training set."""
    clean = re.sub(r"\s+", "", sequence or "").upper()
    if not clean:
        return {"available": False, "reason": "empty sequence"}
    key = (hashlib.sha256(clean.encode()).hexdigest(), (fold or "").lower())
    with _TRAINING_SIM_LOCK:
        hit = _TRAINING_SIM_CACHE.get(key)
    if hit is not None:
        return {**hit, "cached": True}

    script = (
        "import json,sys;"
        "from src.tools.training_similarity import training_set_similarity;"
        "seq=sys.stdin.read().strip();"
        "fold=sys.argv[1] or None;"
        "print(json.dumps(training_set_similarity(seq, fold_hint=fold)))"
    )
    try:
        proc = subprocess.run(
            [str(RAG_PYTHON), "-c", script, key[1]],
            cwd=str(RAG_ROOT),
            input=clean,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            return {
                "available": False,
                "reason": (proc.stderr or "").strip()[-300:] or "similarity check failed",
            }
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"available": False, "reason": "similarity check timed out"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": str(exc)}

    if result.get("available"):
        with _TRAINING_SIM_LOCK:
            _TRAINING_SIM_CACHE[key] = result
    return result

_ALLOWED_ARTIFACTS = frozenset(
    ["artifacts.json", "report.md", "report.html", "conversation_history.json",
     "sequence_alignment.txt", "runner.stdout.log", "runner.stderr.log"]
)
_REPORT_RE = re.compile(r"^report_[\w.\-]+\.(md|html)$")

_DONOR_PATTERNS: list[tuple[str, str]] = [
    ("UDP-GalNAc", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:GalNAc|N\s*[-\u2010-\u2015]?\s*acetyl\s*galactosamine|N\s*[-\u2010-\u2015]?\s*acetylgalactosamine)\b"),
    ("UDP-GlcNAc", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:GlcNAc|N\s*[-\u2010-\u2015]?\s*acetyl\s*glucosamine|N\s*[-\u2010-\u2015]?\s*acetylglucosamine)\b"),
    ("UDP-GalA", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:GalA|galacturonic\s+acid)\b"),
    ("UDP-GlcA", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:GlcA|glucuronic\s+acid)\b"),
    ("UDP-Gal", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:Gal|galactose)\b"),
    ("UDP-Glc", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:Glc|glucose)\b"),
    ("UDP-Xyl", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:Xyl|xylose)\b"),
    ("GDP-Man", r"\bGDP\s*[-\u2010-\u2015]?\s*(?:Man|mannose)\b"),
    ("dTDP-Rha", r"\bdTDP\s*[-\u2010-\u2015]?\s*(?:Rha|rhamnose)\b"),
    ("CMP-Neu5Ac", r"\bCMP\s*[-\u2010-\u2015]?\s*(?:Neu5Ac|sialic\s+acid)\b"),
]


def _canonicalize_donor_text(text: str) -> list[str]:
    if not text:
        return []
    hits: list[tuple[int, str]] = []
    for canonical, pattern in _DONOR_PATTERNS:
        for match in re.finditer(pattern, str(text), flags=re.IGNORECASE):
            hits.append((match.start(), canonical))
    seen: set[str] = set()
    ordered: list[str] = []
    for _, canonical in sorted(hits, key=lambda item: item[0]):
        if canonical not in seen:
            seen.add(canonical)
            ordered.append(canonical)
    if ordered:
        return ordered
    cleaned = " ".join(str(text).replace("\u2011", "-").split())
    if cleaned and cleaned.lower() not in {"n/a", "none", "unknown", "no_evidence"}:
        return [cleaned]
    return []


def _canonicalize_donor_list(values: list[Any]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values or []:
        for donor in _canonicalize_donor_text(str(value)):
            seen.setdefault(donor, None)
    return list(seen.keys())


def _raw_donor_list(values: list[Any]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values or []:
        cleaned = " ".join(str(value).split())
        if cleaned:
            seen.setdefault(cleaned, None)
    return list(seen.keys())


_ACCEPTOR_PATTERNS: list[tuple[str, str]] = [
    ("H-antigen", r"\b(?:H\s*[-\u2010-\u2015]?\s*antigen|Fuc\s*α?\s*1\s*[-\u2010-\u2015]?\s*2\s*Gal|Fucalpha1\s*[-\u2010-\u2015]?\s*2Gal|ABO\(H\))\b"),
    ("GAG / chondroitin sulfate", r"\b(?:chondroitin|CS\s+oligosaccharide|GAG|glycosaminoglycan)\b"),
    ("GAG / heparan sulfate", r"\b(?:heparan|heparin)\b"),
    ("dolichyl-phosphate-linked glycan", r"\b(?:dolichyl|dolichol|Dol\s*[-\u2010-\u2015]?\s*P|DPM|dolichyl\s*phosphate)\b"),
    ("undecaprenyl-phosphate-linked glycan", r"\b(?:Und\s*[-\u2010-\u2015]?\s*PP|UndPP|undecaprenyl|C55\s*[-\u2010-\u2015]?\s*P)\b"),
    ("poly-LacNAc / lactosamine glycan", r"\b(?:LacNAc|lacto\s*[-\u2010-\u2015]?\s*N\s*[-\u2010-\u2015]?\s*neotetraose|LNnT|poly\s*[-\u2010-\u2015]?\s*N\s*[-\u2010-\u2015]?\s*acetyl\s*[-\u2010-\u2015]?\s*lactosamine)\b"),
    ("LPS / O-antigen", r"\b(?:LPS|lipopolysaccharide|O\s*[-\u2010-\u2015]?\s*antigen)\b"),
    ("capsule / exopolysaccharide", r"\b(?:capsule|capsular|exopolysaccharide|EPS)\b"),
    ("peptidoglycan", r"\bpeptidoglycan\b"),
    ("teichoic acid", r"\bteichoic\s+acid\b"),
    ("N-glycan", r"\b(?:N\s*[-\u2010-\u2015]?\s*glycan|N\s*[-\u2010-\u2015]?\s*linked|S\s*[-\u2010-\u2015]?\s*layer)\b"),
    ("O-glycan", r"\b(?:O\s*[-\u2010-\u2015]?\s*glycan|O\s*[-\u2010-\u2015]?\s*linked)\b"),
    ("glycolipid", r"\bglycolipid\b"),
    ("xylan", r"\bxylan\b"),
    ("pectin", r"\bpectin\b"),
    ("cell-wall polysaccharide", r"\b(?:cell\s*[-\u2010-\u2015]?\s*wall|cellulose|hemicellulose|arabinogalactan)\b"),
    ("glycoprotein", r"\bglycoprotein\b"),
]


def _canonicalize_acceptor_text(text: str) -> list[str]:
    if not text:
        return []
    hits: list[tuple[int, str]] = []
    for canonical, pattern in _ACCEPTOR_PATTERNS:
        for match in re.finditer(pattern, str(text), flags=re.IGNORECASE):
            hits.append((match.start(), canonical))
    seen: set[str] = set()
    ordered: list[str] = []
    for _, canonical in sorted(hits, key=lambda item: item[0]):
        if canonical not in seen:
            seen.add(canonical)
            ordered.append(canonical)
    if ordered:
        return ordered
    cleaned = " ".join(str(text).replace("\u2011", "-").split())
    if cleaned and cleaned.lower() not in {"n/a", "none", "unknown", "no_evidence"}:
        return [cleaned]
    return []


def _canonicalize_acceptor_list(values: list[Any]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values or []:
        for acceptor in _canonicalize_acceptor_text(str(value)):
            seen.setdefault(acceptor, None)
    return list(seen.keys())


def _raw_list(values: list[Any]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values or []:
        cleaned = " ".join(str(value).split())
        if cleaned:
            seen.setdefault(cleaned, None)
    return list(seen.keys())


def _is_placeholder_value(value: Any) -> bool:
    cleaned = " ".join(str(value or "").replace("_", " ").split()).strip().lower()
    if not cleaned:
        return True
    if cleaned in {"n/a", "na", "none", "unknown", "no evidence", "no evidence found", "no evidence available"}:
        return True
    return cleaned.startswith("unknown ") or cleaned.startswith("n/a ") or cleaned.endswith(" n/a")


def _filter_values(values: list[Any]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values or []:
        cleaned = " ".join(str(value).split())
        if cleaned and not _is_placeholder_value(cleaned):
            seen.setdefault(cleaned, None)
    return list(seen.keys())


def _claims_for(claims: list[dict], kind: str, scope: str) -> list[dict]:
    out: list[dict] = []
    for claim in claims or []:
        if claim.get("kind") != kind or claim.get("scope") != scope:
            continue
        value = claim.get("value")
        if _is_placeholder_value(value):
            continue
        copied = dict(claim)
        copied["value"] = " ".join(str(value).split())
        out.append(copied)
    return out


def _claim_values(claims: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for claim in claims or []:
        value = claim.get("value")
        if value and not _is_placeholder_value(value):
            seen.setdefault(" ".join(str(value).split()), None)
    return list(seen.keys())


def _unattributed_values(values: list[str], claims: list[dict]) -> list[str]:
    claimed = set(_claim_values(claims))
    return [value for value in _filter_values(values) if value not in claimed]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_progress(output_dir: Path, **kwargs: Any) -> None:
    path = output_dir / "progress.json"
    try:
        with open(path) as f:
            current = json.load(f)
    except Exception:
        current = {}
    current.update(kwargs)
    with open(path, "w") as f:
        json.dump(current, f)


def _tail_text(path: Path, limit: int = 800) -> str:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode(errors="replace").strip()
    except Exception:
        return ""


@dataclass
class EvidenceJob:
    verification_id: str
    output_dir: Path
    cache_key: str
    reused: bool = False
    # The prediction job this verification was launched from, so a retrieved
    # result can restore the sequence and structure it was about.
    job_id: str = ""
    llm_model: str = ""
    process: Any = field(default=None, repr=False)

    def read_progress(self) -> dict:
        try:
            with open(self.output_dir / "progress.json") as f:
                return json.load(f)
        except Exception:
            return {"status": "pending"}

    def find_artifact(self, name: str) -> Path | None:
        direct = self.output_dir / name
        if direct.exists():
            return direct
        matches = list(self.output_dir.glob(name))
        return matches[0] if matches else None

    def has_summary_artifact(self) -> bool:
        return (self.output_dir / "artifacts.json").exists()


class EvidenceService:
    def __init__(
        self,
        evidence_dir: Path,
        jobs_dir: Path | None = None,
    ) -> None:
        self.evidence_dir = evidence_dir
        self.jobs_dir = jobs_dir
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, EvidenceJob] = {}
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()
        # Bounded work queue; workers start on first submission.
        self._queue: queue.Queue = queue.Queue(maxsize=MAX_QUEUED_RUNS)
        self._queued_ids: set[str] = set()
        self._queued_order: list[str] = []
        self._running_ids: set[str] = set()
        self._worker_lock = threading.Lock()
        self._worker_threads: list[threading.Thread] = []
        self._workers_started = False
        self._load_cache()

    # ------------------------------------------------------------------
    # Cache persistence
    # ------------------------------------------------------------------

    def _load_cache(self) -> None:
        cache_file = self.evidence_dir / "cache_index.json"
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    index = json.load(f)
                self._cache = index.get("cache", {})
                for vid, info in index.get("jobs", {}).items():
                    # Derived, never read from the index: an output_dir persisted
                    # as an absolute path would break cache reuse as soon as the
                    # evidence directory moved (see GLYDENTIFY_DATA_DIR).
                    job = EvidenceJob(
                        verification_id=vid,
                        output_dir=self.evidence_dir / vid,
                        cache_key=info.get("cache_key", ""),
                        reused=info.get("reused", False),
                        job_id=info.get("job_id", ""),
                        llm_model=info.get("llm_model", ""),
                    )
                    self._jobs[vid] = job
            except Exception:
                pass

    def _save_cache(self) -> None:
        cache_file = self.evidence_dir / "cache_index.json"
        index = {
            "cache": self._cache,
            "jobs": {
                vid: {
                    "cache_key": job.cache_key,
                    "reused": job.reused,
                    "job_id": job.job_id,
                    "llm_model": job.llm_model,
                }
                for vid, job in self._jobs.items()
            },
        }
        with open(cache_file, "w") as f:
            json.dump(index, f)

    def status(self) -> dict[str, Any]:
        with self._lock:
            running_ids = list(self._running_ids)
            queued_ids = [vid for vid in self._queued_order if vid in self._queued_ids]
        current: dict[str, Any] | None = None
        if running_ids:
            job = self._jobs.get(running_ids[0])
            if job:
                progress = job.read_progress()
                current = {
                    "verification_id": job.verification_id,
                    "status": progress.get("status", "running"),
                    "step": progress.get("step"),
                    "started_at": progress.get("started_at"),
                }
        return {
            "running": len(running_ids),
            "queued": len(queued_ids),
            "max_running": MAX_CONCURRENT_RUNS,
            "max_queued": MAX_QUEUED_RUNS,
            "current": current,
        }

    # ------------------------------------------------------------------
    # Cache key
    # ------------------------------------------------------------------

    @staticmethod
    def _make_cache_key(
        resolved_entity: dict | None,
        query: str,
        search_options: dict | None = None,
        llm_model: str | None = None,
    ) -> str:
        if resolved_entity:
            pid = resolved_entity.get("primary_id")
            if pid:
                identity = pid.upper()
            else:
                seq = resolved_entity.get("sequence") or ""
                clean = re.sub(r"\s+", "", seq).upper()
                identity = "seq_" + hashlib.sha256(clean.encode()).hexdigest()[:16]
        else:
            identity = "q_" + hashlib.sha256(query.encode()).hexdigest()[:16]
        opts = search_options or {}
        mode = opts.get("literature_search_mode") or "fast"
        option_bits = {
            k: v for k, v in opts.items()
            if v is not None and k in {
                "literature_search_mode",
                "max_literature_candidates",
                "max_homologs_to_search",
                "include_cazy_family_sweep",
                "include_tier_b_homologs",
                "full_text_policy",
            }
        }
        option_digest = hashlib.sha256(json.dumps(option_bits, sort_keys=True).encode()).hexdigest()[:10]
        # The model belongs in the key: reports from different models are
        # different results, and serving one for the other would misattribute
        # provenance. Keys written before models were selectable lack this
        # segment, so they simply stop matching rather than being reused wrongly.
        model_slug = re.sub(r"[^A-Za-z0-9.]+", "-", llm_model or DEFAULT_LLM_MODEL)
        return f"{identity}__{AGENT_VERSION}__lit_{mode}_{option_digest}__m_{model_slug}"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_or_reuse(
        self,
        job_id: str,
        query: str,
        resolved_entity: dict | None,
        prediction: dict | None,
        force_refresh: bool = False,
        search_options: dict | None = None,
        llm_model: str | None = None,
    ) -> tuple[str, bool]:
        """
        Start a new evidence verification job or return a cached result.

        Returns (verification_id, reused).
        """
        search_options = {k: v for k, v in (search_options or {}).items() if v is not None}
        llm_model = llm_model or DEFAULT_LLM_MODEL
        if llm_model not in AVAILABLE_LLM_MODELS:
            raise ValueError(
                f"Unknown model {llm_model!r}. Available: "
                f"{', '.join(sorted(AVAILABLE_LLM_MODELS))}"
            )
        search_options.setdefault("literature_search_mode", "fast")
        cache_key = self._make_cache_key(resolved_entity, query, search_options, llm_model)

        with self._lock:
            if not force_refresh and cache_key in self._cache:
                existing_vid = self._cache[cache_key]
                if existing_vid in self._jobs:
                    job = self._jobs[existing_vid]
                    progress = job.read_progress()
                    if progress.get("status") in {"pending", "queued", "running"}:
                        job.reused = True
                        return existing_vid, True
                    if progress.get("status") == "complete" and job.has_summary_artifact():
                        job.reused = True
                        return existing_vid, True

            verification_id = uuid.uuid4().hex
            output_dir = self.evidence_dir / verification_id
            output_dir.mkdir(parents=True, exist_ok=True)

            job = EvidenceJob(
                verification_id=verification_id,
                output_dir=output_dir,
                cache_key=cache_key,
                reused=False,
                job_id=job_id,
                llm_model=llm_model,
            )
            self._jobs[verification_id] = job
            self._cache[cache_key] = verification_id
            self._save_cache()

        input_query = self._build_input_query(query, resolved_entity)
        initial_state: dict[str, Any] = {
            "input_query": input_query,
            "llm_model": llm_model,
            **search_options,
        }
        preds = self._extract_predictions(prediction)
        if preds:
            initial_state["glydentify_predictions"] = preds

        # Copy web-prediction attention CIF into the evidence dir so the runner
        # can embed it in the report without re-running inference.
        if job_id and self.jobs_dir:
            src_cif = self.jobs_dir / job_id / "attention_annotated.cif"
            if src_cif.exists():
                dst_cif = output_dir / "web_attention_annotated.cif"
                shutil.copy(src_cif, dst_cif)
                initial_state["web_annotated_cif"] = str(dst_cif)

        input_path = output_dir / "input.json"
        with open(input_path, "w") as f:
            json.dump(initial_state, f)

        self._enqueue(job, input_path, output_dir)
        return verification_id, False

    # Verification ids are handed out as durable keys, so only ever accept the
    # shape we generate. The id is used to build a filesystem path below.
    _VID_RE = re.compile(r"^[0-9a-f]{32}$")

    def _adopt_from_disk(self, verification_id: str) -> "EvidenceJob | None":
        """Recover a job whose results are on disk but absent from the index.

        The cache index can be deleted or lost while the result directories
        remain. Since a verification id is advertised as a key to come back to,
        it should resolve against the filesystem rather than only against an
        index file that may not have survived.
        """
        if not self._VID_RE.match(verification_id):
            return None
        output_dir = self.evidence_dir / verification_id
        if not (output_dir / "artifacts.json").exists():
            return None
        job = EvidenceJob(
            verification_id=verification_id,
            output_dir=output_dir,
            cache_key="",
            reused=False,
        )
        with self._lock:
            self._jobs.setdefault(verification_id, job)
        return job

    def get_status(self, verification_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(verification_id)
        if not job:
            job = self._adopt_from_disk(verification_id)
        if not job:
            return None

        progress = job.read_progress()
        status = progress.get("status", "pending")
        summary = None
        artifacts_info: dict[str, str] = {}

        if status == "complete":
            af_path = job.find_artifact("artifacts.json")
            if not af_path:
                return {
                    "verification_id": verification_id,
                    "status": "error",
                    "current_step": "missing_artifacts",
                    "reused": job.reused,
                    "last_verified": progress.get("finished_at"),
                    "summary": None,
                    "artifacts": {},
                    "error": (
                        "Evidence runner reported completion but artifacts.json was not found. "
                        "The agent may have written output to a different directory."
                    ),
                }
            try:
                with open(af_path) as f:
                    artifacts_data = json.load(f)
                summary = self._extract_summary(artifacts_data)
            except Exception as exc:
                return {
                    "verification_id": verification_id,
                    "status": "error",
                    "current_step": "corrupt_artifacts",
                    "reused": job.reused,
                    "last_verified": progress.get("finished_at"),
                    "summary": None,
                    "artifacts": {},
                    "error": f"artifacts.json could not be parsed: {exc}",
                }

            for name in list(_ALLOWED_ARTIFACTS):
                p = job.find_artifact(name)
                if p:
                    artifacts_info[name] = f"/api/evidence/{verification_id}/download/{p.name}"

            for pattern in ["report_*.md", "report_*.html"]:
                for p in job.output_dir.glob(pattern):
                    if p.name not in artifacts_info:
                        artifacts_info[p.name] = (
                            f"/api/evidence/{verification_id}/download/{p.name}"
                        )

        return {
            "verification_id": verification_id,
            "status": status,
            "current_step": progress.get("step"),
            "reused": job.reused,
            "last_verified": progress.get("finished_at"),
            "summary": summary,
            "artifacts": artifacts_info,
            "error": progress.get("error"),
            # Where this result came from. A cached report can be minutes or
            # months old and may have been produced by a different model or a
            # shallower literature search, so the viewer needs to be told rather
            # than assuming it reflects the current configuration.
            "provenance": self._provenance(job, progress, summary),
            # Present only while the run is waiting for a worker, so the UI can
            # say "3rd in line" instead of showing an apparently stalled job.
            # Lets a retrieved verification restore the sequence and structure
            # it was run against, rather than loading a report with empty inputs.
            "job_id": job.job_id or None,
            "queue_position": self.queue_position(verification_id),
            "max_concurrent_runs": MAX_CONCURRENT_RUNS,
        }

    @staticmethod
    def _provenance(job: "EvidenceJob", progress: dict, summary: dict | None) -> dict:
        scope = (summary or {}).get("search_scope") or {}
        return {
            "agent_version": AGENT_VERSION,
            "llm_model": (summary or {}).get("llm_model"),
            "literature_search_mode": scope.get("literature_mode"),
            "generated_at": progress.get("finished_at"),
            "started_at": progress.get("started_at"),
            "served_from_cache": bool(job.reused),
            "cache_key": job.cache_key,
        }

    def get_artifact_path(self, verification_id: str, artifact_name: str) -> Path | None:
        with self._lock:
            job = self._jobs.get(verification_id)
        if not job:
            return None

        if artifact_name not in _ALLOWED_ARTIFACTS and not _REPORT_RE.match(artifact_name):
            return None

        return job.find_artifact(artifact_name)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_input_query(query: str, resolved_entity: dict | None) -> str:
        if resolved_entity:
            pid = resolved_entity.get("primary_id")
            if pid:
                return pid
            # Sequence-only: use canonical sequence so the runner always gets
            # a non-empty input even if the frontend query string is empty.
            seq = resolved_entity.get("sequence") or ""
            if seq:
                return seq
        return query

    @staticmethod
    def _extract_predictions(prediction: dict | None) -> list[dict] | None:
        if not prediction:
            return None
        row: dict[str, Any] = {}
        probabilities = prediction.get("probabilities", []) or []
        for p in probabilities:
            row[p["donor"]] = p["probability"]

        top_prediction = None
        if probabilities:
            top_prediction = max(
                probabilities,
                key=lambda p: float(p.get("probability") or 0),
            )
        selected_donor = prediction.get("donor")
        selected_score = prediction.get("selected_probability")

        if top_prediction:
            row["predicted_donor"] = top_prediction.get("donor")
            row["score"] = top_prediction.get("probability")
        elif selected_donor:
            row["predicted_donor"] = selected_donor
            if selected_score is not None:
                row["score"] = selected_score

        if selected_donor:
            row["selected_attention_donor"] = selected_donor
        if selected_score is not None:
            row["selected_attention_score"] = selected_score
        return [row] if row else None

    @staticmethod
    def _extract_summary(artifacts: dict) -> dict:
        lit = artifacts.get("literature_evidence") or {}
        taxonomy = artifacts.get("taxonomy_evidence") or {}
        predicted_fold = artifacts.get("predicted_fold")
        # Runs record the fold they used; for those that did not, the curated
        # family-to-fold map comes first and Foldseek only when it gives none.
        inferred_fold = taxonomy.get("Inferred_Fold")
        display_fold = artifacts.get("display_fold") or inferred_fold or predicted_fold
        fold_source = artifacts.get("fold_source")
        if not fold_source and display_fold:
            fold_source = "family_mapping" if inferred_fold else "foldseek"

        direct_raw = lit.get("direct_donor_raw") or _raw_donor_list(lit.get("direct_donors", []))
        homolog_raw = lit.get("homolog_donor_raw") or _raw_donor_list(lit.get("homolog_donors", []))
        direct_chips = lit.get("direct_donor_chips") or _canonicalize_donor_list(lit.get("direct_donors", []))
        homolog_chips = lit.get("homolog_donor_chips") or _canonicalize_donor_list(lit.get("homolog_donors", []))
        direct_acceptor_raw = lit.get("direct_acceptor_raw") or _raw_list(lit.get("direct_acceptors", []))
        homolog_acceptor_raw = lit.get("homolog_acceptor_raw") or _raw_list(lit.get("homolog_acceptors", []))
        direct_acceptor_chips = lit.get("direct_acceptor_chips") or _canonicalize_acceptor_list(lit.get("direct_acceptors", []))
        homolog_acceptor_chips = lit.get("homolog_acceptor_chips") or _canonicalize_acceptor_list(lit.get("homolog_acceptors", []))
        inferred_acceptor_chips = lit.get("inferred_acceptor_chips") or lit.get("inferred_acceptors", []) or []

        donor_claims = lit.get("donor_claims", []) or []
        acceptor_claims = lit.get("acceptor_claims", []) or []
        direct_donor_claims = _claims_for(donor_claims, "donor", "direct")
        homolog_donor_claims = _claims_for(donor_claims, "donor", "homolog")
        direct_acceptor_claims = _claims_for(acceptor_claims, "acceptor", "direct")
        homolog_acceptor_claims = _claims_for(acceptor_claims, "acceptor", "homolog")

        direct_acceptor_chips = _filter_values(direct_acceptor_chips)
        homolog_acceptor_chips = _filter_values(homolog_acceptor_chips)
        inferred_acceptor_chips = _filter_values(inferred_acceptor_chips)

        return {
            "predicted_donor": artifacts.get("predicted_donor"),
            "predicted_donor_score": artifacts.get("predicted_donor_score"),
            "selected_attention_donor": artifacts.get("selected_attention_donor"),
            "selected_attention_score": artifacts.get("selected_attention_score"),
            "donor_scores": artifacts.get("donor_scores"),
            "cazy_family": artifacts.get("cazy_family"),
            "predicted_fold": predicted_fold,
            "display_fold": display_fold,
            "fold_source": fold_source,
            "family_confidence": artifacts.get("family_confidence"),
            "evidence_level": lit.get("evidence_level"),
            "unresolved_extractions_count": lit.get("unresolved_extractions_count", 0),
            "legacy_attribution": artifacts.get("evidence_validation_version", 0) < 2,
            "direct_donors": direct_chips,
            "homolog_donors": homolog_chips,
            "direct_donor_chips": direct_chips,
            "homolog_donor_chips": homolog_chips,
            "direct_donor_raw": direct_raw,
            "homolog_donor_raw": homolog_raw,
            "direct_donor_claims": direct_donor_claims,
            "homolog_donor_claims": homolog_donor_claims,
            "unattributed_direct_donors": _unattributed_values(direct_chips, direct_donor_claims),
            "unattributed_homolog_donors": _unattributed_values(homolog_chips, homolog_donor_claims),
            "acceptor_evidence_level": lit.get("acceptor_evidence_level") or "Unknown",
            "acceptor_basis": lit.get("acceptor_basis") or "no acceptor evidence found",
            "direct_acceptors": direct_acceptor_chips,
            "homolog_acceptors": homolog_acceptor_chips,
            "inferred_acceptors": inferred_acceptor_chips,
            "direct_acceptor_chips": direct_acceptor_chips,
            "homolog_acceptor_chips": homolog_acceptor_chips,
            "inferred_acceptor_chips": inferred_acceptor_chips,
            "direct_acceptor_raw": direct_acceptor_raw,
            "homolog_acceptor_raw": homolog_acceptor_raw,
            "direct_acceptor_claims": direct_acceptor_claims,
            "homolog_acceptor_claims": homolog_acceptor_claims,
            "unattributed_direct_acceptors": _unattributed_values(direct_acceptor_chips, direct_acceptor_claims),
            "unattributed_homolog_acceptors": _unattributed_values(homolog_acceptor_chips, homolog_acceptor_claims),
            # Class-level acceptor statements, kept separate from the specific
            # acceptors above so the UI does not present them as duplicates.
            "direct_acceptor_class_chips": _filter_values(lit.get("direct_acceptor_class_chips", []) or []),
            "homolog_acceptor_class_chips": _filter_values(lit.get("homolog_acceptor_class_chips", []) or []),
            "direct_papers": lit.get("direct_papers", []),
            "homolog_papers": lit.get("homolog_papers", []),
            "direct_papers_total": lit.get("direct_papers_total"),
            "homolog_papers_total": lit.get("homolog_papers_total"),
            "papers_shown_limit": lit.get("papers_shown_limit"),
            "tier_a_hits": artifacts.get("tier_a_hits", []),
            # Tier B was previously fetched and then dropped here, so the UI
            # could not show it even though the agent had it.
            "tier_b_hits": artifacts.get("tier_b_hits", []),
            # How much was actually searched, so the report can distinguish
            # "no homolog exists" from "none within the retrieved set".
            "search_scope": artifacts.get("search_scope"),
            "homolog_literature": ((artifacts.get("search_scope") or {}).get("homolog_literature")),
            "llm_model": artifacts.get("llm_model"),
            # The inputs the report was about. Every verification has these, so
            # a link can restore the sequence and accession even when the
            # originating prediction job is unknown.
            "primary_id": artifacts.get("primary_id"),
            "input_query": artifacts.get("input_query"),
            "organism": artifacts.get("organism"),
            "canonical_sequence": artifacts.get("canonical_sequence"),
            "training_similarity": artifacts.get("training_similarity"),
            "sequence_audit": artifacts.get("sequence_audit"),
        }

    def _launch_subprocess(
        self, job: EvidenceJob, input_path: Path, output_dir: Path
    ) -> None:
        runner_path = RAG_ROOT / "runner.py"
        env = dict(os.environ)
        stdout_path = output_dir / "runner.stdout.log"
        stderr_path = output_dir / "runner.stderr.log"

        def _run() -> None:
            try:
                with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
                    proc = subprocess.Popen(
                        [
                            str(RAG_PYTHON),
                            str(runner_path),
                            "--input",
                            str(input_path),
                            "--output-dir",
                            str(output_dir),
                        ],
                        cwd=str(RAG_ROOT),
                        stdout=stdout,
                        stderr=stderr,
                        text=True,
                        env=env,
                    )
                    job.process = proc
                    returncode = proc.wait()

                if returncode != 0:
                    err_snippet = _tail_text(stderr_path) or _tail_text(stdout_path)
                    _write_progress(
                        output_dir,
                        status="error",
                        error=err_snippet or "runner.py exited non-zero",
                    )
                    return

                if not (output_dir / "artifacts.json").exists():
                    detail = _tail_text(stderr_path) or _tail_text(stdout_path)
                    _write_progress(
                        output_dir,
                        status="error",
                        step="missing_artifacts",
                        error=(
                            "Evidence runner finished but did not produce artifacts.json. "
                            "The agent may have stopped for ambiguous input or before report generation."
                            + (f" Runner output: {detail}" if detail else "")
                        ),
                    )
            except Exception as exc:
                _write_progress(output_dir, status="error", error=str(exc))

        return _run

    # ------------------------------------------------------------------
    # Work queue
    # ------------------------------------------------------------------
    # Agent runs are heavyweight: each one uses the remote LLM and local
    # evidence tools. Spawning one thread per request let an unbounded number
    # run at once, so runs are queued and drained by fixed workers instead.

    def _ensure_workers(self) -> None:
        with self._worker_lock:
            if self._workers_started:
                return
            for i in range(MAX_CONCURRENT_RUNS):
                t = threading.Thread(
                    target=self._worker_loop, name=f"evidence-worker-{i}", daemon=True
                )
                t.start()
                self._worker_threads.append(t)
            self._workers_started = True

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:  # shutdown sentinel
                self._queue.task_done()
                return
            verification_id, runnable, output_dir = item
            try:
                with self._lock:
                    self._queued_ids.discard(verification_id)
                    self._running_ids.add(verification_id)
                _write_progress(output_dir, status="running", step="starting")
                runnable()
            except Exception as exc:  # noqa: BLE001 - a worker must not die
                _write_progress(output_dir, status="error", error=str(exc))
            finally:
                with self._lock:
                    self._running_ids.discard(verification_id)
                self._queue.task_done()

    def _enqueue(self, job: "EvidenceJob", input_path: Path, output_dir: Path) -> None:
        from .usage import emitter as usage, context as usage_context
        import uuid as _usage_uuid
        import time as _usage_time
        usage_fields = {k:v for k,v in usage_context.get().items()
                        if k in ("request_id", "client_ip", "ip_source")}
        usage_id = str(_usage_uuid.uuid4())
        submitted = _usage_time.monotonic()
        original_run = self._launch_subprocess(job, input_path, output_dir)
        usage.emit("evidence_submitted", job_id=usage_id, **usage_fields)
        def runnable():
            started = _usage_time.monotonic()
            usage.emit("evidence_started", job_id=usage_id,
                       queue_wait_ms=(started-submitted)*1000, **usage_fields)
            try:
                original_run()
                # A subprocess can return normally while recording failure.
                progress = job.read_progress()
                ok = progress.get("status") == "complete" and job.has_summary_artifact()
                usage.emit("evidence_completed" if ok else "evidence_failed", job_id=usage_id,
                           error_code=None if ok else "compute",
                           duration_ms=(_usage_time.monotonic()-started)*1000, **usage_fields)
            except BaseException:
                usage.emit("evidence_failed", job_id=usage_id, error_code="compute",
                           duration_ms=(_usage_time.monotonic()-started)*1000, **usage_fields)
                raise
        self._ensure_workers()
        with self._lock:
            self._queued_order.append(job.verification_id)
            self._queued_ids.add(job.verification_id)
            position = len(self._queued_ids)
        # Only advertise a queue when the job will actually wait, so a single
        # run does not look stalled behind something.
        if position > MAX_CONCURRENT_RUNS or len(self._running_ids) >= MAX_CONCURRENT_RUNS:
            _write_progress(output_dir, status="queued", step="queued")
        try:
            self._queue.put_nowait((job.verification_id, runnable, output_dir))
        except queue.Full as exc:
            usage.emit("evidence_failed", job_id=usage_id, error_code="capacity", **usage_fields)
            with self._lock:
                self._queued_ids.discard(job.verification_id)
            _write_progress(output_dir, status="error", step="queue_full", error="Evidence queue is full.")
            raise QueueFullError("Evidence queue is full; try again later.") from exc

    def queue_position(self, verification_id: str) -> int | None:
        """1-based position among waiting jobs, or None if not waiting."""
        with self._lock:
            if verification_id not in self._queued_ids:
                return None
            waiting = [v for v in self._queued_order if v in self._queued_ids]
        try:
            return waiting.index(verification_id) + 1
        except ValueError:
            return None
