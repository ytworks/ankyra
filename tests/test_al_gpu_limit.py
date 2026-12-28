"""能動学習の失敗率超過で、投入済みの GPU の結果だけを確定する。"""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ankyra import cli, doctor
from ankyra.engines import unidock2
from ankyra.engines.base import DockOutcome, DockRequest
from ankyra.errors import ExitCode
from ankyra.parallel import gpu
from ankyra.schemas import AlResult


@pytest.mark.parametrize("oom", [False, True])
def test_al_stops_after_draining_gpus_and_resumes_only_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, oom: bool
) -> None:
    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\n" + "".join(f"C{i},CCO\n" for i in range(10)))
    receptor = tmp_path / "test.dms"
    receptor.write_bytes(b"dms")
    out = tmp_path / "out"
    args = [
        "al",
        "--sf-name",
        "unidock2",
        "--pdb",
        str(receptor),
        "--libpath",
        str(library),
        "--boxfile",
        str(Path(__file__).parent / "fixtures" / "box.csv"),
        "--resultpath",
        str(out),
        "--seed",
        "11",
        "--sample-num",
        "8",
        "--max-iter",
        "1",
        "--max-score-cutoff",
        "-10",  # 模擬スコアを学習対象から外す。
        "--gpus",
        "0,1",
        "--batch-size",
        "2",
        "--max-failure-rate",
        "0",
        "--no-cache",
        "--json",
    ]
    devices = [gpu.GpuInfo(i, "Test", 96 * 1024) for i in range(2)]
    monkeypatch.setattr(gpu, "discover_gpus", lambda: devices)
    monkeypatch.setattr(unidock2, "unidock2_binary", lambda: "fake")
    monkeypatch.setattr(unidock2, "_engine_version", lambda _: "test")
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {})
    monkeypatch.setattr(doctor, "collect_gpus", lambda: ([], None, None, None))

    # GPU 0 の失敗が確定した後で GPU 1 が返る順序を、待ち時間に頼らず再現する。
    second_started = threading.Event()
    stopped = threading.Event()
    requests: list[DockRequest] = []
    original = unidock2.MultiGpuUniDock2Engine.dock

    def observe(
        engine: unidock2.MultiGpuUniDock2Engine,
        request: DockRequest,
        *,
        on_progress: Callable[[DockOutcome], None],
    ) -> list[DockOutcome]:
        requests.append(request)

        def record(outcome: DockOutcome) -> None:
            on_progress(outcome)
            if request.stop_requested and request.stop_requested():
                stopped.set()

        return original(engine, request, on_progress=record)

    batches: dict[int, list[str]] = {0: [], 1: []}
    resumed = False

    def dock(
        batch: list[tuple[str, Path]], *, gpu_device_id: int, **kwargs: Any
    ) -> list[DockOutcome]:
        ids = [cid for cid, _ in batch]
        batches[gpu_device_id].extend(ids)
        if not resumed:
            if gpu_device_id == 0:
                assert second_started.wait(timeout=5)
                return [DockOutcome(ids[0], error="failed"), DockOutcome(ids[1], -1.0)]
            second_started.set()
            assert stopped.wait(timeout=5)
            if oom:
                return [DockOutcome(cid, error="CUDA out of memory") for cid in ids]
        return [DockOutcome(cid, -1.0) for cid in ids]

    monkeypatch.setattr(unidock2.MultiGpuUniDock2Engine, "dock", observe)
    monkeypatch.setattr(unidock2, "dock_batch", dock)

    def run(*extra: str) -> AlResult:
        stdout = io.StringIO()
        code = cli.main([*args, *extra], stdout=stdout)
        assert code == ExitCode.PARTIAL  # 再開後も確定済みの失敗は残る。
        return AlResult.model_validate_json(stdout.getvalue())

    def progress_ids() -> list[str]:
        rows = (out / "docking_progress.jsonl").read_text().splitlines()
        return [json.loads(row)["id"] for row in rows]

    first = run()
    assert len(requests) == 1
    assert len(batches[0]) == len(batches[1]) == 2
    settings = first.engine_settings
    assert settings is not None
    assert settings["gpus"] == [0, 1] and settings["initial_batch_size"] == 2
    assert settings["initial_batch_sizes"] == {"0": 2, "1": 2}
    assert first.failure_rate_exceeded and first.stopped_cycle == 1
    assert first.n_cycles == 0 and first.cycles == []
    assert json.loads((out / "al_state.json").read_text())["cycle"] == 0
    assert first.n_failed == 1 and first.failed[0].id == batches[0][0]
    # OOM の再分割は未投入のまま残る。通常の結果なら GPU 1 の分も確定する。
    completed = batches[0] + ([] if oom else batches[1])
    assert sorted(progress_ids()) == sorted(completed)
    assert first.n_docked == len(completed) and first.n_scored == len(completed) - 1
    assert first.n_unprocessed == 8 - len(completed)
    assert first.n_undocked == 10 - len(completed)

    deferred = batches[1] if oom else []
    resumed = True
    batches = {0: [], 1: []}
    second = run("--resume")
    assert len(requests) == 2
    assert second.resumed_from_cycle == 0 and second.n_cycles == 1
    assert not second.failure_rate_exceeded and second.stopped_cycle is None
    assert second.n_unprocessed == 0 and second.n_undocked == 2
    assert second.n_scored == 7 and second.n_failed == 1
    retried = batches[0] + batches[1]
    assert set(deferred) <= set(retried)
    assert len(retried) == first.n_unprocessed
    assert len(set(completed + retried)) == 8
    assert sorted(progress_ids()) == sorted(completed + retried)
