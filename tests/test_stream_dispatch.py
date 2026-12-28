"""失敗率の監視中も CPU と GPU の空いた枠を使い、投入済みの結果だけを残す。"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from ankyra.engines import unidock2, vina
from ankyra.engines.base import DockOutcome, DockRequest
from ankyra.engines.unidock2 import MultiGpuUniDock2Engine
from ankyra.parallel import cpu, gpu


def _request(
    work: Path,
    inputs: Iterator[tuple[str, Path, int | None]],
    stop: Callable[[], bool] | None = None,
) -> DockRequest:
    cid, path, size = next(inputs)
    return DockRequest(
        compounds=[(cid, path)],
        receptor=work / "receptor",
        center=(0, 0, 0),
        size=(20, 20, 20),
        workdir=work,
        seed=42,
        heavy_atoms_by_id={} if size is None else {cid: size},
        remaining_compounds=inputs,
        stop_requested=stop,
    )


def test_vina_refills_one_pool_before_slowest_input_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # テスト中の待ち合わせに Event を使うため、ワーカだけをスレッドに置き換える。
    pools: list[int] = []
    release = threading.Event()
    completed: list[str] = []

    def pool(max_workers: int, **kwargs: Any) -> ThreadPoolExecutor:
        pools.append(max_workers)
        return ThreadPoolExecutor(max_workers=max_workers)

    def inputs() -> Iterator[tuple[str, Path, int | None]]:
        for i in range(10):
            assert i - len(completed) < 2
            yield str(i), tmp_path / f"{i}.pdbqt", None

    def dock(cid: str, path: Path, **kwargs: Any) -> DockOutcome:
        if cid == "0":
            assert release.wait(timeout=5), "遅い先頭の処理が終わるまで補充されていない"
        if cid == "2":
            release.set()
        return DockOutcome(cid, score=-1.0)

    monkeypatch.setattr(cpu, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(vina, "vina_binary", lambda: "mock")
    monkeypatch.setattr(vina, "dock_one", dock)
    engine = vina.VinaEngine(workers=2)
    outcomes = engine.dock(
        _request(tmp_path, inputs(), lambda: False),
        on_progress=lambda result: completed.append(result.compound_id),
    )
    assert pools == [2] and engine.describe()["workers"] == 2
    assert completed[0] == "1"
    assert [item.compound_id for item in outcomes] == [str(i) for i in range(10)]


@pytest.fixture
def devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gpu,
        "discover_gpus",
        lambda: [gpu.GpuInfo(0, "Test", 96 * 1024), gpu.GpuInfo(1, "Test", 96 * 1024)],
    )
    monkeypatch.setattr(unidock2, "unidock2_binary", lambda: "mock")
    monkeypatch.setattr(unidock2, "_engine_version", lambda _: "0.6.3")


@pytest.mark.parametrize(("restored", "expected"), [(False, [16, 24, 36]), (True, [48, 28])])
def test_gpu_uses_current_suggestion_across_the_entire_input(
    tmp_path: Path,
    devices: None,
    monkeypatch: pytest.MonkeyPatch,
    restored: bool,
    expected: list[int],
) -> None:
    cache = tmp_path / "batch_tuning.json"
    if restored:
        cache.write_text(json.dumps({"Test|98304|balance|small|0.6.3": 48}))
    batches: list[int] = []
    recorded: list[DockOutcome] = []

    def inputs() -> Iterator[tuple[str, Path, int | None]]:
        for i in range(76):
            assert i - len(recorded) < expected[len(batches)]
            yield str(i), tmp_path / f"{i}.sdf", 12

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        batches.append(len(batch))
        return [DockOutcome(cid, score=-1.0) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[0], cache_dir=tmp_path, use_cache=restored)
    outcomes = engine.dock(_request(tmp_path, inputs(), lambda: False), on_progress=recorded.append)
    assert len(recorded) == len(outcomes) == 76
    assert batches == expected
    assert cache.exists() == restored


@pytest.mark.parametrize("sizes", [(12, 55), (12, 24, 42, 55)])
def test_mixed_stream_grows_each_bucket_independently(
    tmp_path: Path,
    devices: None,
    monkeypatch: pytest.MonkeyPatch,
    sizes: tuple[int, ...],
) -> None:
    batches: dict[int, list[int]] = {size: [] for size in sizes}
    atoms = sizes * 76

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        (size,) = {atoms[int(cid)] for cid, _ in batch}
        batches[size].append(len(batch))
        return [DockOutcome(cid, -1.0) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[0], use_cache=False)
    inputs = ((str(i), tmp_path / f"{i}.sdf", size) for i, size in enumerate(atoms))
    outcomes = engine.dock(_request(tmp_path, inputs))
    assert batches == {size: [16, 24, 36] for size in sizes}
    assert [item.compound_id for item in outcomes] == [str(i) for i in range(len(atoms))]


@pytest.mark.parametrize("extra", [None, 8])
def test_mixed_stream_uses_each_restored_size_and_keeps_the_tail(
    tmp_path: Path,
    devices: None,
    monkeypatch: pytest.MonkeyPatch,
    extra: int | None,
) -> None:
    cache = {"Test|98304|balance|small|0.6.3": 48}
    if extra is not None:
        cache["Test|98304|balance|extra|0.6.3"] = extra
    (tmp_path / "batch_tuning.json").write_text(json.dumps(cache))
    batches: dict[int, list[int]] = {12: [], 55: []}
    atoms = (12, 55) * 120

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        (size,) = {atoms[int(cid)] for cid, _ in batch}
        batches[size].append(len(batch))
        return [DockOutcome(cid, -1.0) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[0], cache_dir=tmp_path)
    inputs = ((str(i), tmp_path / f"{i}.sdf", size) for i, size in enumerate(atoms))
    outcomes = engine.dock(_request(tmp_path, inputs))
    assert batches[12] == [48, 72]
    assert batches[55][:2] == ([8, 12] if extra else [16, 24])
    assert sum(batches[55]) == 120
    assert [item.compound_id for item in outcomes] == [str(i) for i in range(len(atoms))]


def test_skewed_stream_bounds_pending_including_previous_lookahead(
    tmp_path: Path,
    devices: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    atoms = [12] + [55] * 14 + [24] + [55] * 48
    read = 0
    batches: list[tuple[int, int, int]] = []

    def inputs() -> Iterator[tuple[str, Path, int | None]]:
        nonlocal read
        for i, size in enumerate(atoms):
            read += 1
            yield str(i), tmp_path / f"{i}.sdf", size

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        (size,) = {atoms[int(cid)] for cid, _ in batch}
        batches.append((size, len(batch), read))
        return [DockOutcome(cid, -1.0) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[0], batch_size=4, use_cache=False)
    outcomes = engine.dock(_request(tmp_path, inputs()))
    # 16 件から 1 件と 4 件を投入済み。3 回目の先読みは空いた 5 件分だけ。
    assert batches[:3] == [(12, 1, 16), (55, 4, 16), (24, 1, 21)]
    assert [item.compound_id for item in outcomes] == [str(i) for i in range(len(atoms))]


def test_gpu_stream_partitions_sizes_without_blocking_other_devices(
    tmp_path: Path,
    devices: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completed: list[DockOutcome] = []
    release = threading.Event()
    batches: dict[int, list[list[str]]] = {0: [], 1: []}

    def inputs() -> Iterator[tuple[str, Path, int | None]]:
        for i in range(40):
            # 他方の GPU の 4 件と、交互の入力から 4 件を集めるまでの最大 7 件。
            assert i - len(completed) < 11
            yield str(i), tmp_path / f"{i}.sdf", 12 if i % 2 == 0 else 55

    def dock(
        batch: list[tuple[str, Path]], *, gpu_device_id: int, **kwargs: Any
    ) -> list[DockOutcome]:
        assert len({int(cid) % 2 for cid, _ in batch}) == 1
        batches[gpu_device_id].append([cid for cid, _ in batch])
        if gpu_device_id == 0:
            assert release.wait(timeout=5), "空いた GPU に次のバッチが投入されていない"
        elif len(batches[1]) == 2:
            release.set()
        return [DockOutcome(cid, score=-1.0) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[0, 1], batch_size=4, use_cache=False)
    outcomes = engine.dock(
        _request(tmp_path, inputs(), lambda: False), on_progress=completed.append
    )
    assert engine.used_gpus == [0, 1]
    assert batches[0][0] == ["0", "2", "4", "6"]
    assert batches[1][0] == ["1", "3", "5", "7"]
    assert len(completed) == 40
    assert [item.compound_id for item in outcomes] == [str(i) for i in range(40)]


def test_gpu_rechecks_stop_before_submitting_a_prefetched_batch(
    tmp_path: Path,
    devices: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped = False
    called: list[str] = []

    def inputs() -> Iterator[tuple[str, Path, int | None]]:
        nonlocal stopped
        for i in range(4):
            stopped = i == 3
            yield str(i), tmp_path / f"{i}.sdf", 12
        pytest.fail("停止後の入力を前処理した")

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        called.extend(cid for cid, _ in batch)
        return [DockOutcome(cid, score=-1.0) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[0], batch_size=2, use_cache=False)
    outcomes = engine.dock(_request(tmp_path, inputs(), lambda: stopped))
    assert [item.compound_id for item in outcomes] == called == ["0", "1"]


@pytest.mark.parametrize("stride", [1, 2])
def test_gpu_stops_refill_and_oom_retries_after_limit(
    tmp_path: Path,
    devices: None,
    monkeypatch: pytest.MonkeyPatch,
    stride: int,
) -> None:
    recorded: list[DockOutcome] = []
    batches: list[int] = []

    def inputs() -> Iterator[tuple[str, Path, int | None]]:
        for i in range(3 * stride + 1):
            yield str(i), tmp_path / f"{i}.sdf", 12 if i % stride == 0 else 55
        pytest.fail("停止後の入力を前処理した")

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        batches.append(len(batch))
        error = "CUDA out of memory" if len(batch) == 4 else "failed"
        return [DockOutcome(cid, error=error) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[0], batch_size=4, use_cache=False)
    outcomes = engine.dock(
        _request(tmp_path, inputs(), lambda: bool(recorded)), on_progress=recorded.append
    )
    assert batches == [4, 2]
    assert outcomes == recorded and [item.compound_id for item in outcomes] == ["0", str(stride)]


@pytest.mark.parametrize("count", [1, 20])
def test_no_gpu_recorded_if_initial_prefetch_triggers_stop(
    tmp_path: Path,
    devices: None,
    monkeypatch: pytest.MonkeyPatch,
    count: int,
) -> None:
    stopped = False

    def inputs() -> Iterator[tuple[str, Path, int | None]]:
        nonlocal stopped
        for i in range(count):
            yield str(i), tmp_path / f"{i}.sdf", 12 if i % 2 == 0 else 55
        stopped = True
        # 次の化合物が前処理で落ちた場合、後続を生成せず終了する。

    monkeypatch.setattr(unidock2, "dock_batch", lambda *a, **kw: pytest.fail("停止後に投入した"))
    engine = MultiGpuUniDock2Engine(gpus=[0], cache_dir=tmp_path)
    outcomes = engine.dock(_request(tmp_path, inputs(), lambda: stopped))
    assert outcomes == []
    assert engine.used_gpus == []
    assert not (tmp_path / "batch_tuning.json").exists()
