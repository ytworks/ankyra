"""同じディレクトリの一時ファイルを os.replace で原子的に差し替える。"""

from __future__ import annotations

import os
import secrets
import shutil
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO


@contextmanager
def _atomic_fd(path: str | Path) -> Iterator[int]:
    """新規作成時は OS の umask をそのまま適用し、既存ファイルの権限は保つ。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = stat.S_IMODE(target.stat().st_mode)
    except FileNotFoundError:
        mode = None
    temp = target.with_name(f".ankyra-{secrets.token_hex(16)}.tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644 if mode is None else 0o600)
    try:
        try:
            yield fd
            if mode is not None:
                os.fchmod(fd, mode)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


@contextmanager
def atomic_write(
    path: str | Path, *, encoding: str = "utf-8", newline: str = ""
) -> Iterator[IO[str]]:
    """テキストを原子的に書く。例外が出れば既存のファイルを残す。"""
    with (
        _atomic_fd(path) as fd,
        os.fdopen(fd, "w", encoding=encoding, newline=newline, closefd=False) as handle,
    ):
        yield handle


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """バイト列を原子的に書く。"""
    with _atomic_fd(path) as fd, os.fdopen(fd, "wb", closefd=False) as handle:
        handle.write(data)


def atomic_copy(source: str | Path, target: str | Path) -> None:
    """キャッシュやポーズを並行して書いても、途中の内容を公開しない。"""
    with (
        Path(source).open("rb") as src,
        _atomic_fd(target) as fd,
        os.fdopen(fd, "wb", closefd=False) as dst,
    ):
        shutil.copyfileobj(src, dst)


__all__ = ["atomic_copy", "atomic_write", "atomic_write_bytes"]
