from __future__ import annotations

import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import torch
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.PDB.mmcifio import MMCIFIO
from Bio.SeqUtils import seq1
from esm.utils import encoding
from transformers import AutoTokenizer

from . import config

ROOT = config.required_dir("GLYDENTIFY_MODEL_ROOT", "your Glydentify model repo checkout")
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src import model as glydentify_model  # noqa: E402
from src.utils import get_struc_seq  # noqa: E402

GTDonorPredictor = glydentify_model.GTDonorPredictor


MODEL_TYPES = {"esm2", "esmc", "saprot"}
FOLDS = {"gta", "gtb"}
MAX_RESIDUES = {"esm2": 2034, "esmc": 2034, "saprot": 2048}
FOLDSEEK = config.optional_path("FOLDSEEK_BIN", ROOT / "bin" / "foldseek")
CHECKPOINT_ROOT = config.optional_path("GLYDENTIFY_CHECKPOINTS", ROOT / "checkpoints")
# Donor embeddings depend on the donor molecules and the software embedding them,
# not on a checkpoint's trained weights, so they are computed once and reused by
# every later load -- and by every checkpoint with the same donors.
DONOR_CACHE_DIR = config.optional_path(
    "GLYDENTIFY_DONOR_CACHE_DIR", config.data_dir() / "cache" / "donor_embeddings"
)


@contextmanager
def _single_process_unimol_features() -> Iterator[None]:
    """Avoid Uni-Mol pool cleanup hangs while constructing prediction models."""
    original = glydentify_model.UniMolV2Feature

    def feature_factory(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("multi_process", False)
        return original(*args, **kwargs)

    glydentify_model.UniMolV2Feature = feature_factory
    try:
        yield
    finally:
        glydentify_model.UniMolV2Feature = original


class _CachedUniMol:
    """Stands in for UniMol when the donor embeddings are already cached.

    With UniMol frozen, GTDonorPredictor builds the 570M-parameter encoder only
    to embed its donors once, then deletes it. This provides the two things the
    constructor reads from it in between, so a cache hit never builds it.
    """

    def __init__(self, embed_dim: int) -> None:
        self.args = SimpleNamespace(encoder_embed_dim=embed_dim)

    def parameters(self) -> Iterator[Any]:
        return iter(())


def _checkpoint_params(checkpoint: Path) -> dict[str, Any]:
    """The constructor arguments GTDonorPredictor.from_pretrained will use."""
    saved = torch.load(checkpoint / "state_dict.pth", map_location="cpu", mmap=True)
    return saved["params"]


def _donor_cache_key(params: dict[str, Any], device: str) -> str:
    """Identify the donor embeddings a checkpoint's constructor would compute.

    Conformers are generated with a fixed seed, so the result is determined by
    the donors, the UniMol size, and the software and hardware computing it.
    """
    label2id = params["label2id"]
    identity = {
        "smiles": [params["donor_smiles"][d] for d in sorted(label2id, key=label2id.get)],
        "unimol_size": params["unimol_size"],
        "unimol_tools": importlib.metadata.version("unimol_tools"),
        "rdkit": importlib.metadata.version("rdkit"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def _read_donor_cache(path: Path, device: str) -> tuple[Any, list[Any]] | None:
    if not path.exists():
        return None
    try:
        cached = torch.load(path, map_location=device)
        return cached["cls"], list(cached["atomic"])
    except Exception as exc:  # a damaged entry is recomputed and replaced
        print(f"Ignoring unreadable donor embedding cache {path}: {exc}")
        return None


def _write_donor_cache(path: Path, cls_embs: Any, atomic_embs: list[Any]) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cls": cls_embs.cpu(), "atomic": [a.cpu() for a in atomic_embs]}, tmp)
        os.replace(tmp, path)
    except Exception as exc:  # the model still loads; the next load retries
        tmp.unlink(missing_ok=True)
        print(f"Could not cache donor embeddings at {path}: {exc}")


@contextmanager
def _cached_donor_embeddings(checkpoint: Path, device: str) -> Iterator[None]:
    """Build a checkpoint's donor embeddings from the cache, filling it on a miss."""
    params = _checkpoint_params(checkpoint)
    if params.get("train_unimol"):
        # A trained UniMol embeds the donors on every forward pass instead.
        yield
        return

    path = DONOR_CACHE_DIR / f"{_donor_cache_key(params, device)}.pt"
    cached = _read_donor_cache(path, device)
    original_unimol = glydentify_model.UniMolV2Model
    original_precompute = GTDonorPredictor._precompute_donor_embeddings

    if cached is not None:
        cls_embs, atomic_embs = cached
        glydentify_model.UniMolV2Model = lambda *_, **__: _CachedUniMol(cls_embs.shape[-1])
        GTDonorPredictor._precompute_donor_embeddings = lambda self: (cls_embs, atomic_embs)
    else:
        def precompute_and_cache(self: Any) -> tuple[Any, list[Any]]:
            cls_embs, atomic_embs = original_precompute(self)
            _write_donor_cache(path, cls_embs, atomic_embs)
            return cls_embs, atomic_embs

        GTDonorPredictor._precompute_donor_embeddings = precompute_and_cache
    try:
        yield
    finally:
        glydentify_model.UniMolV2Model = original_unimol
        GTDonorPredictor._precompute_donor_embeddings = original_precompute


@dataclass(frozen=True)
class ChainSummary:
    chain_id: str
    residue_count: int
    sequence: str


@dataclass
class LoadedModel:
    model: GTDonorPredictor
    tokenizer: Any
    device: str


class GlydentifyService:
    def __init__(self, jobs_dir: Path, device: str | None = None):
        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._models: dict[tuple[str, str], LoadedModel] = {}
        self._last_used: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()
        self._activity_lock = threading.Lock()
        self._activity: dict[str, Any] | None = None
        # Checkpoints are cached so repeat predictions stay fast, but a cached
        # model pins GPU memory for as long as the process lives. On a shared
        # machine that means an idle web server can hold gigabytes indefinitely
        # after the work is done, so models are dropped once unused for a while.
        # 0 disables eviction and keeps the old always-warm behaviour.
        self._idle_timeout = float(os.environ.get("GLYDENTIFY_MODEL_IDLE_TIMEOUT", "900"))
        self._evictor: threading.Thread | None = None
        if self._idle_timeout > 0:
            self._evictor = threading.Thread(
                target=self._evict_loop, name="model-evictor", daemon=True
            )
            self._evictor.start()

    def _set_activity(self, kind: str, phase: str, **details: Any) -> None:
        activity_lock = getattr(self, "_activity_lock", None)
        if activity_lock is None:
            self._activity_lock = threading.Lock()
            self._activity = None
            activity_lock = self._activity_lock
        with activity_lock:
            started_at = self._activity.get("started_at") if self._activity else time.time()
            self._activity = {
                "kind": kind,
                "phase": phase,
                "started_at": started_at,
                **details,
            }

    def _clear_activity(self) -> None:
        activity_lock = getattr(self, "_activity_lock", None)
        if activity_lock is None:
            return
        with activity_lock:
            self._activity = None

    def status(self) -> dict[str, Any] | None:
        activity_lock = getattr(self, "_activity_lock", None)
        if activity_lock is None:
            return None
        with activity_lock:
            if not self._activity:
                return None
            status = dict(self._activity)
        status["elapsed_seconds"] = int(time.time() - float(status["started_at"]))
        return status

    def _evict_loop(self) -> None:
        interval = max(30.0, min(self._idle_timeout / 4, 300.0))
        while True:
            time.sleep(interval)
            try:
                self.evict_idle_models()
            except Exception:  # noqa: BLE001 - a reclaim failure must not kill the thread
                pass

    def evict_idle_models(self) -> list[str]:
        """Drop models unused for longer than the idle timeout, and hand the
        memory back to the driver. Returns the keys evicted."""
        if self._idle_timeout <= 0:
            return []
        now = time.monotonic()
        evicted: list[str] = []
        with self._lock:
            stale = [
                key for key, last in self._last_used.items()
                if now - last > self._idle_timeout and key in self._models
            ]
            for key in stale:
                self._models.pop(key, None)
                self._last_used.pop(key, None)
                evicted.append(f"{key[0]}/{key[1]}")
        if evicted:
            # Freeing the Python references is not enough: torch keeps the blocks
            # in its caching allocator until it is told to release them.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"Released idle model(s) after {self._idle_timeout:.0f}s: {', '.join(evicted)}")
        return evicted

    def checkpoint_path(self, model_type: str, fold: str) -> Path:
        self._validate_model_request(model_type, fold)
        path = CHECKPOINT_ROOT / f"{model_type}_unimol" / fold
        if not (path / "state_dict.pth").exists():
            raise ValueError(f"Missing checkpoint: {path}")
        return path

    def list_donors(self, model_type: str, fold: str) -> list[str]:
        # The labels ship beside the weights, so listing them needs neither the
        # model nor the GPU. They are the label2id the model is built with.
        label2id = json.loads((self.checkpoint_path(model_type, fold) / "label2id.json").read_text())
        return sorted(label2id, key=label2id.get)

    def create_job(self) -> Path:
        job_dir = self.jobs_dir / uuid.uuid4().hex
        job_dir.mkdir(parents=True)
        return job_dir

    def save_upload(self, job_dir: Path, filename: str, content: bytes) -> Path:
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdb", ".cif", ".mmcif"}:
            raise ValueError("Upload must be a PDB, CIF, or mmCIF file.")
        path = job_dir / f"input{'.cif' if suffix == '.mmcif' else suffix}"
        path.write_bytes(content)
        return path

    def find_structure_file(self, job_dir: Path) -> Path:
        for name in ("input.cif", "input.pdb"):
            p = job_dir / name
            if p.exists():
                return p
        raise FileNotFoundError(f"No structure file found in job {job_dir.name}")

    def get_saprot_sequence(self, job_dir: Path, chain_id: str, plddt_threshold: float = 70.0) -> str:
        struct_path = self.find_structure_file(job_dir)
        parsed = get_struc_seq(str(FOLDSEEK), str(struct_path), [chain_id], plddt_threshold=plddt_threshold)
        if chain_id not in parsed:
            raise ValueError(f"Chain {chain_id} was not found by Foldseek.")
        _, _, combined = parsed[chain_id]
        return combined

    def parse_chains(self, struct_path: Path) -> list[ChainSummary]:
        structure = self._parse_structure(struct_path)
        model = structure[0]
        chains: list[ChainSummary] = []
        for chain in model.get_chains():
            residues = [res for res in chain.get_residues() if "CA" in res]
            sequence = "".join(seq1(res.get_resname(), custom_map={"MSE": "M"}, undef_code="X") for res in residues)
            if residues:
                chains.append(ChainSummary(chain.id, len(residues), sequence))
        chains.sort(key=lambda c: (-c.residue_count, c.chain_id))
        return chains

    def predict(
        self,
        *,
        model_type: str,
        fold: str,
        sequence: str | None,
        saprot_sequence: str | None,
        structure_path: Path | None,
        chain_id: str | None,
        donor: str,
        plddt_threshold: float = 70.0,
    ) -> dict[str, Any]:
        self._set_activity("prediction", "resolving input", model_type=model_type, fold=fold)
        try:
            self._validate_model_request(model_type, fold)
            input_seq, structure_sequence = self._resolve_input_sequence(
                model_type=model_type,
                sequence=sequence,
                saprot_sequence=saprot_sequence,
                structure_path=structure_path,
                chain_id=chain_id,
                plddt_threshold=plddt_threshold,
            )
            residue_length = self._model_residue_length(model_type, input_seq)
            self._set_activity(
                "prediction",
                "validating input",
                model_type=model_type,
                fold=fold,
                residue_count=residue_length,
            )
            max_residues = MAX_RESIDUES[model_type]
            if residue_length > max_residues:
                raise ValueError(
                    f"{model_type.upper()} accepts at most {max_residues} residues; "
                    f"received {residue_length}."
                )
            loaded = self._load_model(model_type, fold, activity_kind="prediction", residue_count=residue_length)

            # "auto" (or empty) means "whichever donor the model actually predicts".
            # The forward pass below computes attention for every donor, so choosing
            # after the fact costs nothing and avoids painting the structure for an
            # arbitrary first-in-the-list donor the model gives no weight to.
            auto_donor = not donor or donor.strip().lower() == "auto"
            if not auto_donor and donor not in loaded.model.label2id:
                raise ValueError(f"Unknown donor for selected checkpoint: {donor}")

            self._set_activity(
                "prediction",
                "tokenizing sequence",
                model_type=model_type,
                fold=fold,
                residue_count=residue_length,
            )
            toks = self._tokenize(model_type, loaded, input_seq)
            token_key = "sequence_tokens" if model_type == "esmc" else "input_ids"
            if toks[token_key].shape[-1] != residue_length + 2:
                raise ValueError("Tokenized sequence length does not match the input.")
            toks = {k: v.to(loaded.device) for k, v in toks.items()}

            self._set_activity(
                "prediction",
                "running model forward",
                model_type=model_type,
                fold=fold,
                residue_count=residue_length,
            )
            with torch.no_grad():
                logits, aw_seq, aw_mol = loaded.model(**toks, trim_attn=True)

            self._set_activity(
                "prediction",
                "writing outputs",
                model_type=model_type,
                fold=fold,
                residue_count=residue_length,
            )
            probs = torch.sigmoid(logits).detach().cpu().numpy()[0]
            donors = [loaded.model.id2label[i] for i in range(len(probs))]
            if auto_donor:
                donor = donors[int(np.argmax(probs))]
            donor_idx = loaded.model.label2id[donor]
            residue_attention = np.asarray(aw_seq[0][donor_idx], dtype=float)
            if len(residue_attention) != residue_length:
                raise ValueError("Model attention length does not match the input.")
            normalized = self._normalize(residue_attention)

            annotated_path = None
            if structure_path is not None and chain_id:
                annotated_path = structure_path.parent / "attention_annotated.cif"
                self._write_attention_structure(
                    structure_path=structure_path,
                    out_path=annotated_path,
                    chain_id=chain_id,
                    attention=normalized,
                )

            struct_meta: list[dict[str, Any]] = []
            if structure_path is not None and chain_id:
                struct_meta = self._get_chain_residue_meta(structure_path, chain_id)

            attention_rows: list[dict[str, Any]] = []
            for i, (raw, norm) in enumerate(zip(residue_attention, normalized)):
                row: dict[str, Any] = {
                    "position": i + 1,
                    "raw_attention": float(raw),
                    "normalized_attention": float(norm),
                }
                if i < len(struct_meta):
                    row.update(struct_meta[i])
                attention_rows.append(row)
            csv_path = structure_path.parent / "attention.csv" if structure_path else self.jobs_dir / f"{uuid.uuid4().hex}_attention.csv"
            self._write_attention_csv(csv_path, attention_rows)

            return {
                "model_type": model_type,
                "fold": fold,
                "donor": donor,
                # Lets the UI say the donor was chosen for you rather than picked.
                "donor_source": "auto" if auto_donor else "requested",
                "selected_probability": float(probs[donor_idx]),
                "predicted_donors": [donors[i] for i, prob in enumerate(probs) if prob >= 0.5],
                "probabilities": [
                    {"donor": label, "probability": float(prob), "predicted": bool(prob >= 0.5)}
                    for label, prob in sorted(zip(donors, probs), key=lambda x: x[1], reverse=True)
                ],
                "attention": attention_rows,
                "attention_csv": str(csv_path),
                "annotated_structure": str(annotated_path) if annotated_path else None,
                "sequence_length": self._model_residue_length(model_type, input_seq),
                "structure_sequence_length": len(structure_sequence) if structure_sequence else None,
                "sequence_match": self._sequence_match(sequence, structure_sequence) if sequence and structure_sequence else None,
            }
        finally:
            self._clear_activity()

    def _load_model(
        self,
        model_type: str,
        fold: str,
        activity_kind: str = "prediction",
        residue_count: int | None = None,
    ) -> LoadedModel:
        key = (model_type, fold)
        with self._lock:
            if key in self._models:
                self._last_used[key] = time.monotonic()
                return self._models[key]
            checkpoint = self.checkpoint_path(model_type, fold)
            details: dict[str, Any] = {"model_type": model_type, "fold": fold}
            if residue_count is not None:
                details["residue_count"] = residue_count
            self._set_activity(activity_kind, "loading model and donor embeddings", **details)
            with _single_process_unimol_features(), _cached_donor_embeddings(checkpoint, self.device):
                model = GTDonorPredictor.from_pretrained(
                    model_type, str(checkpoint), device=self.device
                )
            self._set_activity(activity_kind, "moving model to device", device=self.device, **details)
            model.to(self.device)
            model.eval()
            self._set_activity(activity_kind, "loading tokenizer", **details)
            if model_type == "esmc":
                tokenizer = model.seq_encoder.tokenizer
            else:
                tokenizer = AutoTokenizer.from_pretrained(model.checkpoint_name)
            loaded = LoadedModel(model=model, tokenizer=tokenizer, device=self.device)
            self._models[key] = loaded
            self._last_used[key] = time.monotonic()
            return loaded

    def _resolve_input_sequence(
        self,
        *,
        model_type: str,
        sequence: str | None,
        saprot_sequence: str | None,
        structure_path: Path | None,
        chain_id: str | None,
        plddt_threshold: float,
    ) -> tuple[str, str | None]:
        clean_sequence = self._clean_sequence(sequence) if sequence else None
        structure_sequence = None

        if structure_path is not None and chain_id:
            parsed = get_struc_seq(str(FOLDSEEK), str(structure_path), [chain_id], plddt_threshold=plddt_threshold)
            if chain_id not in parsed:
                raise ValueError(f"Chain {chain_id} was not found by Foldseek.")
            structure_sequence, _, combined = parsed[chain_id]
            if model_type == "saprot":
                return combined, structure_sequence

        if model_type == "saprot":
            if saprot_sequence:
                return self._clean_saprot_sequence(saprot_sequence), structure_sequence
            raise ValueError("SaProt-UniMol requires an uploaded structure plus chain or a SaProt sequence.")

        if not clean_sequence:
            raise ValueError("ESM2-UniMol and ESMC-UniMol require an amino-acid sequence.")
        return clean_sequence, structure_sequence

    def _tokenize(self, model_type: str, loaded: LoadedModel, seq: str) -> dict[str, torch.Tensor]:
        if model_type == "esmc":
            toks = encoding.tokenize_sequence(seq, loaded.tokenizer, add_special_tokens=True)
            return {"sequence_tokens": torch.tensor(toks).unsqueeze(0)}
        if model_type == "saprot":
            max_length = len(seq) // 2 + 2
        else:
            max_length = len(seq) + 2
        return loaded.tokenizer(
            [seq],
            return_tensors="pt",
            padding=False,
            truncation=False,
            max_length=max_length,
        )

    def _write_attention_structure(self, structure_path: Path, out_path: Path, chain_id: str, attention: np.ndarray) -> None:
        structure = self._parse_structure(structure_path)
        model = structure[0]
        if chain_id not in [chain.id for chain in model.get_chains()]:
            raise ValueError(f"Chain {chain_id} not found in structure.")
        residues = [res for res in model[chain_id].get_residues() if "CA" in res]
        for idx, residue in enumerate(residues):
            score = float(attention[idx]) if idx < len(attention) else 0.0
            for atom in residue:
                atom.set_bfactor(score)
        io = MMCIFIO()
        io.set_structure(structure)
        io.save(str(out_path))

    def _parse_structure(self, struct_path: Path):
        suffix = struct_path.suffix.lower()
        if suffix in {".cif", ".mmcif"}:
            return MMCIFParser(QUIET=True).get_structure(struct_path.stem, str(struct_path))
        if suffix == ".pdb":
            return PDBParser(QUIET=True).get_structure(struct_path.stem, str(struct_path))
        raise ValueError("Structure must end in .pdb, .cif, or .mmcif")

    def _get_chain_residue_meta(self, structure_path: Path, chain_id: str) -> list[dict[str, Any]]:
        structure = self._parse_structure(structure_path)
        model_obj = structure[0]
        if chain_id not in {ch.id for ch in model_obj.get_chains()}:
            return []
        residues = [res for res in model_obj[chain_id].get_residues() if "CA" in res]
        meta: list[dict[str, Any]] = []
        for res in residues:
            _hetflag, resseq, icode = res.get_id()
            meta.append({
                "chain_id": chain_id,
                "residue_number": resseq,
                "insertion_code": icode.strip() or None,
                "residue_name": seq1(res.get_resname(), custom_map={"MSE": "M"}, undef_code="X"),
            })
        return meta

    def _write_attention_csv(self, path: Path, rows: list[dict[str, Any]]) -> None:
        base_fields = ["position", "raw_attention", "normalized_attention"]
        extra_fields = ["chain_id", "residue_number", "insertion_code", "residue_name"]
        has_extras = bool(rows and any(f in rows[0] for f in extra_fields))
        fieldnames = base_fields + (extra_fields if has_extras else [])
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def _validate_model_request(self, model_type: str, fold: str) -> None:
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {sorted(MODEL_TYPES)}")
        if fold not in FOLDS:
            raise ValueError(f"fold must be one of {sorted(FOLDS)}")

    def _clean_sequence(self, sequence: str | None) -> str:
        seq = re.sub(r"\s+", "", sequence or "").upper()
        if not seq:
            raise ValueError("Sequence is empty.")
        if not re.fullmatch(r"[A-Z*]+", seq):
            raise ValueError("Sequence contains unsupported characters.")
        return seq.replace("*", "")

    def _clean_saprot_sequence(self, sequence: str) -> str:
        seq = re.sub(r"\s+", "", sequence)
        if len(seq) % 2 != 0:
            raise ValueError("SaProt sequence length must be even.")
        return seq

    def _model_residue_length(self, model_type: str, seq: str) -> int:
        return len(seq) // 2 if model_type == "saprot" else len(seq)

    def _normalize(self, values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values
        lo = values.min()
        hi = values.max()
        return (values - lo) / (hi - lo + 1e-8)

    def _sequence_match(self, provided: str | None, structure_sequence: str | None) -> bool | None:
        if not provided or not structure_sequence:
            return None
        return self._clean_sequence(provided) == self._clean_sequence(structure_sequence)
