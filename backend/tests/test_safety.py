from __future__ import annotations

import queue
import threading

import pytest

from app import glydentify_service, safety
from app.evidence_service import EvidenceService
from app.glydentify_service import GlydentifyService


def test_gpu_gate_rejects_when_waiting_queue_is_full():
    gate = safety.GpuGate(max_waiting=0)
    entered = threading.Event()
    release = threading.Event()

    def occupy():
        with gate.slot():
            entered.set()
            release.wait(timeout=2)

    worker = threading.Thread(target=occupy)
    worker.start()
    assert entered.wait(timeout=2)
    try:
        with pytest.raises(safety.QueueFullError):
            with gate.slot():
                pass
    finally:
        release.set()
        worker.join(timeout=2)


def test_evidence_runner_does_not_take_prediction_gpu_lease(tmp_path):
    """Remote LLM work must not block the local prediction GPU gate."""
    gate = safety.GpuGate(max_waiting=0)
    service = object.__new__(EvidenceService)
    service._queue = queue.Queue()
    service._lock = threading.Lock()
    service._queued_ids = set()
    service._queued_order = []
    service._running_ids = set()
    runner_entered = threading.Event()
    runner_release = threading.Event()
    prediction_entered = threading.Event()

    def evidence_runner():
        runner_entered.set()
        runner_release.wait(timeout=2)

    worker = threading.Thread(target=service._worker_loop, daemon=True)
    worker.start()
    service._queue.put(("evidence-id", evidence_runner, tmp_path))
    assert runner_entered.wait(timeout=2)

    def prediction_runner():
        with gate.slot(operation="prediction"):
            prediction_entered.set()

    prediction = threading.Thread(target=prediction_runner)
    prediction.start()
    assert prediction_entered.wait(timeout=1)

    runner_release.set()
    service._queue.put(None)
    worker.join(timeout=2)
    prediction.join(timeout=2)
    assert not worker.is_alive()
    assert not prediction.is_alive()
    assert gate.status() == {"running": 0, "waiting": 0, "max_waiting": 0}


def test_evidence_service_keeps_its_own_bounded_queue():
    service = EvidenceService.__new__(EvidenceService)
    assert "gpu_gate" not in EvidenceService.__init__.__code__.co_varnames
    assert not hasattr(service, "_gpu_gate")


def test_unimol_model_loading_disables_multiprocessing(monkeypatch):
    calls = []

    class FakeFeature:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

    monkeypatch.setattr(
        glydentify_service.glydentify_model,
        "UniMolV2Feature",
        FakeFeature,
        raising=False,
    )

    with glydentify_service._single_process_unimol_features():
        glydentify_service.glydentify_model.UniMolV2Feature("donors")

    assert calls == [(("donors",), {"multi_process": False})]
    assert glydentify_service.glydentify_model.UniMolV2Feature is FakeFeature


def test_donor_list_is_read_without_loading_the_model(tmp_path, monkeypatch):
    checkpoint = tmp_path / "esm2_unimol" / "gta"
    checkpoint.mkdir(parents=True)
    (checkpoint / "state_dict.pth").touch()
    (checkpoint / "label2id.json").write_text('{"UDP-Glucose": 1, "GDP-Mannose": 0, "UDP-Xylose": 2}')
    monkeypatch.setattr(glydentify_service, "CHECKPOINT_ROOT", tmp_path)
    service = object.__new__(GlydentifyService)
    service._load_model = lambda *_, **__: pytest.fail("model should not load")

    assert service.list_donors("esm2", "gta") == ["GDP-Mannose", "UDP-Glucose", "UDP-Xylose"]


def test_donor_endpoint_does_not_queue_for_the_gpu(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    monkeypatch.setattr(main.service, "list_donors", lambda *_: ["GDP-Mannose"], raising=False)
    # A busy GPU with no waiting room rejects anything that asks for a slot.
    monkeypatch.setattr(main.GPU_GATE, "max_waiting", 0)
    main.GPU_GATE._gpu.acquire()
    try:
        res = TestClient(main.app).get("/api/donors", params={"model_type": "esm2", "fold": "gta"})
    finally:
        main.GPU_GATE._gpu.release()

    assert res.status_code == 200
    assert res.json() == {"donors": ["GDP-Mannose"]}


def test_cached_donor_embeddings_skip_building_unimol(tmp_path, monkeypatch):
    from types import SimpleNamespace

    events = []
    store = {}
    cls_embs = SimpleNamespace(shape=(9, 1536))

    class FakeUniMol:
        def __init__(self, model_size):
            events.append("build unimol")
            self.args = SimpleNamespace(encoder_embed_dim=1536)

        def parameters(self):
            return iter(())

    class FakePredictor:
        # Mirrors what GTDonorPredictor's constructor does with a frozen UniMol.
        def __init__(self):
            unimol = glydentify_service.glydentify_model.UniMolV2Model(model_size="570m")
            self.d_mol = unimol.args.encoder_embed_dim
            for p in unimol.parameters():
                p.requires_grad = False
            self.donor_embs = self._precompute_donor_embeddings()

        def _precompute_donor_embeddings(self):
            events.append("embed donors")
            return cls_embs, ["atomic"]

    monkeypatch.setattr(glydentify_service.glydentify_model, "UniMolV2Model", FakeUniMol, raising=False)
    monkeypatch.setattr(glydentify_service, "GTDonorPredictor", FakePredictor)
    monkeypatch.setattr(glydentify_service, "DONOR_CACHE_DIR", tmp_path)
    monkeypatch.setattr(glydentify_service, "_checkpoint_params", lambda _: {"train_unimol": False})
    monkeypatch.setattr(glydentify_service, "_donor_cache_key", lambda *_: "key")
    monkeypatch.setattr(glydentify_service, "_read_donor_cache", lambda path, _: store.get(path))
    monkeypatch.setattr(
        glydentify_service, "_write_donor_cache", lambda path, c, a: store.__setitem__(path, (c, a))
    )
    original_precompute = FakePredictor._precompute_donor_embeddings

    with glydentify_service._cached_donor_embeddings(tmp_path, "cuda:0"):
        first = FakePredictor()
    assert events == ["build unimol", "embed donors"]
    assert store == {tmp_path / "key.pt": (cls_embs, ["atomic"])}

    events.clear()
    with glydentify_service._cached_donor_embeddings(tmp_path, "cuda:0"):
        second = FakePredictor()
    assert events == []
    assert second.donor_embs == first.donor_embs
    assert second.d_mol == 1536

    assert glydentify_service.glydentify_model.UniMolV2Model is FakeUniMol
    assert FakePredictor._precompute_donor_embeddings is original_precompute


def test_data_capacity_enforces_retained_data_ceiling(tmp_path, monkeypatch):
    (tmp_path / "job.bin").write_bytes(b"1234")
    monkeypatch.setattr(safety, "MAX_DATA_BYTES", 4)
    monkeypatch.setattr(safety, "MIN_FREE_BYTES", 0)
    safety._capacity_cache.clear()
    with pytest.raises(Exception) as exc:
        safety.assert_data_capacity(tmp_path)
    assert getattr(exc.value, "status_code", None) == 507


def test_upload_limit_is_ten_mib_by_default():
    assert safety.MAX_UPLOAD_BYTES == 10 * 1024 * 1024


@pytest.mark.parametrize(
    ("model_type", "sequence"),
    [("esm2", "A" * 2035), ("esmc", "A" * 2035), ("saprot", "Aa" * 2049)],
)
@pytest.mark.parametrize("fold", ["gta", "gtb"])
def test_overlong_sequence_is_rejected_before_model_load(model_type, sequence, fold):
    service = object.__new__(GlydentifyService)
    service._validate_model_request = lambda *_: None
    service._resolve_input_sequence = lambda **_: (sequence, None)
    service._load_model = lambda *_, **__: pytest.fail("model should not load")

    with pytest.raises(ValueError, match="at most"):
        service.predict(
            model_type=model_type,
            fold=fold,
            sequence=sequence,
            saprot_sequence=None,
            structure_path=None,
            chain_id=None,
            donor="auto",
        )
