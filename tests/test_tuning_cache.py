"""GPU の一時的な投入制限と、次回に引き継ぐ実測値を区別する。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from ankyra.engines import unidock2
from ankyra.engines.base import DockOutcome, DockRequest
from ankyra.errors import EnvironmentNotReady, ErrorCode
from ankyra.parallel import gpu
from ankyra.parallel.gpu import BatchTuner, run_batches

MEMORY = 96 * 1024


def tuner(cache: Path, **kwargs: Any) -> BatchTuner:
    return BatchTuner(cache_path=cache, gpu_memory_mib=MEMORY, **kwargs)


@pytest.fixture
def learned(tmp_path: Path) -> Path:
    cache = tmp_path / "batch_tuning.json"
    cache.write_text(json.dumps({tuner(cache).key: 64}), encoding="utf-8")
    return cache


def compounds(count: int) -> list[tuple[str, Path]]:
    return [(str(i), Path(f"{i}.sdf")) for i in range(count)]


@pytest.mark.parametrize(
    ("options", "fixed", "error", "expected"),
    [
        ({"gpu_free_mib": 0}, None, None, 1),
        ({"max_batch_size": 2}, None, None, 2),
        ({"max_batch_size": 2}, None, "invalid receptor", 2),
        ({}, 2, None, 2),
    ],
)
def test_temporary_limits_do_not_replace_learned_size(
    tmp_path: Path,
    learned: Path,
    options: dict[str, int],
    fixed: int | None,
    error: str | None,
    expected: int,
) -> None:
    seen: list[int] = []

    def dock(batch: list[tuple[str, Path]], workdir: Path, device: int) -> list[DockOutcome]:
        seen.append(len(batch))
        return [DockOutcome(cid, -1 if error is None else None, error=error) for cid, _ in batch]

    run_batches(
        compounds(4),
        dock=dock,
        workdir=tmp_path,
        gpus=[0],
        tuner=tuner(learned, **options),
        batch_size=fixed,
    )
    assert seen == [expected] * (4 // expected)
    assert tuner(learned).suggest() == 64


@pytest.mark.parametrize("busy_gpu", [False, True])
def test_oom_reduction_takes_priority_over_transient_limit_for_same_key(
    tmp_path: Path, learned: Path, busy_gpu: bool
) -> None:
    """同型 GPU の一方だけが空き VRAM 不足で 1 件でも、実際の OOM は 64 → 32 件。"""

    def factory(device: int, bucket: str) -> BatchTuner:
        return tuner(learned, bucket=bucket, gpu_free_mib=0 if device == 1 else None)

    def dock(batch: list[tuple[str, Path]], workdir: Path, device: int) -> list[DockOutcome]:
        if len(batch) > 32:
            return [DockOutcome(cid, error="CUDA out of memory") for cid, _ in batch]
        return [DockOutcome(cid, -1) for cid, _ in batch]

    count = 65 if busy_gpu else 64
    results = run_batches(
        compounds(count),
        dock=dock,
        workdir=tmp_path,
        gpus=[0, 1] if busy_gpu else [0],
        tuner_factory=factory,
    )
    assert len(results) == count and all(item.ok for item in results)
    assert tuner(learned).suggest() == 32


@pytest.mark.parametrize("after_growth", [False, True])
def test_stale_growth_does_not_undo_another_writers_oom(learned: Path, after_growth: bool) -> None:
    first, second = tuner(learned), tuner(learned)
    assert first.grow() == 96
    if after_growth:
        assert second.grow() == 96
        assert second.grow() == 144
    expected = 72 if after_growth else 32
    assert second.shrink() == expected
    second.save()
    first.save()
    assert tuner(learned).suggest() == expected


@pytest.mark.parametrize("use_cache", [True, False])
def test_growth_respects_cache_switch(learned: Path, use_cache: bool) -> None:
    active = tuner(learned, use_cache=use_cache, initial=8)
    assert active.suggest() == (64 if use_cache else 8)
    active.grow()
    active.save()
    assert tuner(learned).suggest() == (96 if use_cache else 64)


@pytest.mark.parametrize(
    ("options", "limit"), [({"max_batch_size": 2}, 2), ({"gpu_free_mib": 0}, 1)]
)
def test_warn_when_explicit_batch_exceeds_limit(
    tmp_path: Path,
    options: dict[str, int],
    limit: int,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logging.getLogger("ankyra"), "propagate", True)
    active = tuner(tmp_path / "cache.json", use_cache=False, **options)
    with caplog.at_level(logging.WARNING, logger="ankyra.parallel.gpu"):
        active.apply_batch_size(8)
    assert active.suggest() == limit
    assert any(
        record.levelno == logging.WARNING
        and "8" in record.getMessage()
        and str(limit) in record.getMessage()
        for record in caplog.records
    )


def test_direct_gpu_request_must_exist_even_without_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu, "discover_gpus", lambda: [gpu.GpuInfo(0, "GPU", MEMORY)])
    monkeypatch.setattr(unidock2, "unidock2_binary", lambda: "fake-unidock2")
    monkeypatch.setattr(unidock2, "_engine_version", lambda _: "test")
    dock = Mock(return_value=[DockOutcome("0", -1)])
    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = unidock2.MultiGpuUniDock2Engine(gpus=[7], use_cache=False)
    request = DockRequest(compounds(1), tmp_path / "r", (0, 0, 0), (10, 10, 10), tmp_path)
    with pytest.raises(EnvironmentNotReady) as caught:
        engine.dock(request)
    assert caught.value.code == ErrorCode.NO_GPU
    dock.assert_not_called()


def test_no_observation_writes_nothing_and_oom_beats_later_growth(learned: Path) -> None:
    limited = tuner(learned, vram_fraction=0.001)
    assert limited.suggest() < 64
    before = learned.read_bytes()
    limited.save()
    assert learned.read_bytes() == before
    assert not learned.with_suffix(".json.lock").exists()
    active = tuner(learned)
    assert active.shrink() == 32
    assert active.grow() == 48
    active.save()
    assert tuner(learned).suggest() == 32


def test_same_key_keeps_largest_successful_growth(tmp_path: Path) -> None:
    cache = tmp_path / "batch_tuning.json"

    def factory(device: int, bucket: str) -> BatchTuner:
        return tuner(cache, bucket=bucket, initial=4 if device == 0 else 8)

    def dock(batch: list[tuple[str, Path]], workdir: Path, device: int) -> list[DockOutcome]:
        return [DockOutcome(cid, -1) for cid, _ in batch]

    run_batches(compounds(12), dock=dock, workdir=tmp_path, gpus=[0, 1], tuner_factory=factory)
    assert tuner(cache).suggest() == 12
