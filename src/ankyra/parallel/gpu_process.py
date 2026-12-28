"""Uni-Dock2 の外部コマンドを子孫ごと回収する。Linux のプロセスグループを使う。"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path


def _terminate_group(process: subprocess.Popen[str]) -> None:
    """親だけ先に終了しても、残った ud2 に強制終了のシグナルを届ける。"""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run_gpu_command(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    cancelled: threading.Event | None,
) -> subprocess.CompletedProcess[str]:
    """ワーカが起動したコマンドを自分で待ち、タイムアウトと親からの中断に応じる。"""
    if cancelled is not None and cancelled.is_set():
        raise InterruptedError("GPU ワーカを停止した")
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        cwd=cwd,
        env=env,
        start_new_session=True,
    ) as process:
        deadline = time.monotonic() + timeout
        try:
            while True:
                if cancelled is not None and cancelled.is_set():
                    raise InterruptedError("GPU ワーカを停止した")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    stdout, stderr = process.communicate(timeout=min(remaining, 0.2))
                    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
                except subprocess.TimeoutExpired:
                    # communicate は再度呼んでも途中まで読んだ出力を失わない。
                    continue
        except BaseException:
            _terminate_group(process)
            raise
