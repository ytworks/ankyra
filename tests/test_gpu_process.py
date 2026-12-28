"""実 GPU を使わず、Uni-Dock2 とその子プロセスの中断を検証する。"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ankyra.engines.base import DockOutcome
from ankyra.parallel.gpu import run_batches
from ankyra.parallel.gpu_process import run_gpu_command

# 親が TERM で終了した後も、孫は TERM を無視して残る。グループ全体を
# KILL しなければ、ワーカの終了を待つところでタイムアウトになる。
_FAKE_COMMAND = """
import os
import signal
import sys
import time
from pathlib import Path

leader = os.getpid()
if os.fork() == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(sys.argv[1]).write_text(f"{leader} {os.getpid()}")
time.sleep(30)
"""


def _run_workers(directory: Path) -> None:
    cancelled = threading.Event()

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        workdir.mkdir(parents=True, exist_ok=True)
        run_gpu_command(
            [sys.executable, "-c", _FAKE_COMMAND, str(directory / f"pids{gpu}")],
            cwd=workdir,
            env=dict(os.environ),
            timeout=25,
            cancelled=cancelled,
        )
        return []

    try:
        run_batches(
            [("A", Path("a")), ("B", Path("b"))],
            dock=dock,
            workdir=directory,
            gpus=[0, 1],
            batch_size=1,
            cancelled=cancelled,
        )
    except KeyboardInterrupt:
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        return
    raise AssertionError("親に中断が届かなかった")


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # CI コンテナでは PID 1 に引き取られた孫の回収が遅れる場合がある。
    status = Path(f"/proc/{pid}/stat")
    try:
        return not status.exists() or status.read_text().split(") ")[1][0] != "Z"
    except FileNotFoundError:
        return False


def _assert_stopped(path: Path) -> None:
    pids = [int(item) for item in path.read_text().split()]
    assert len(pids) == 2
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and any(_running(pid) for pid in pids):
        time.sleep(0.05)
    assert [pid for pid in pids if _running(pid)] == []


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interrupt_stops_both_process_groups(tmp_path: Path, signum: signal.Signals) -> None:
    # pytest 自体へのシグナルを避けるため、被検査側を独立したプロセスにする。
    with subprocess.Popen([sys.executable, __file__, str(tmp_path)]) as driver:
        try:
            deadline = time.monotonic() + 10
            while len(list(tmp_path.glob("pids*"))) < 2:
                assert driver.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            driver.send_signal(signum)
            assert driver.wait(timeout=6) == 0
        finally:
            if driver.poll() is None:
                driver.kill()
    assert not list(tmp_path.glob("gpu*"))
    for gpu in (0, 1):
        _assert_stopped(tmp_path / f"pids{gpu}")


def test_timeout_kills_descendants(tmp_path: Path) -> None:
    path = tmp_path / "pids"
    with pytest.raises(subprocess.TimeoutExpired):
        run_gpu_command(
            [sys.executable, "-c", _FAKE_COMMAND, str(path)],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout=1.0,
            cancelled=None,
        )
    _assert_stopped(path)


if __name__ == "__main__":
    _run_workers(Path(sys.argv[1]))
