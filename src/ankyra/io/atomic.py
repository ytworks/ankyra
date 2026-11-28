"""途中で落ちても出力が壊れない書き込み（PLAN.md 6.2）。

一時ファイルに書いてから ``os.replace`` で差し替える。``os.replace`` は同一
ファイルシステム内では原子的なので、読み手が中途半端な内容を見ることがない。
一時ファイルは必ず**出力先と同じディレクトリ**に作る（別のファイルシステムに
作ると ``os.replace`` が原子的でなくなる）。

**権限に注意が要る。** ``tempfile`` が作るファイルは 0600（所有者だけが読める）
なので、そのまま差し替えると出力が他の利用者から読めなくなる。Docker で ``/work``
をマウントして結果を受け取る使い方では困るため、差し替える前に権限を直す:

- 出力先が既にあれば、その権限を引き継ぐ（上書きで権限が変わらないようにする）
- 無ければ ``0644`` から umask を引いた値にする（通常のファイル作成と同じ）
"""

from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Final

#: 出力先が存在しないときに使う権限の素。umask を引いて使う。
_DEFAULT_FILE_MODE: Final[int] = 0o644


def _current_umask() -> int:
    """現在の umask を読む。

    ``os.umask`` は設定しか出来ないので、一度設定して元に戻す。
    この関数はファイルを作る直前にしか呼ばないが、戻すまでの間に別スレッドが
    ファイルを作ると影響を受ける。実害を避けるため、取得した値はすぐ使い捨てにする。
    """
    current = os.umask(0o022)
    os.umask(current)
    return current


def _mode_for(target: Path) -> int:
    """差し替え後のファイルに付ける権限。"""
    try:
        return stat.S_IMODE(target.stat().st_mode)
    except OSError:
        return _DEFAULT_FILE_MODE & ~_current_umask()


@contextmanager
def atomic_write(
    path: str | Path, *, encoding: str = "utf-8", newline: str = ""
) -> Iterator[IO[str]]:
    """テキストを原子的に書く。

    ``with atomic_write(path) as handle: handle.write(...)`` の形で使う。
    例外が出たら差し替えを行わず、既存のファイルはそのまま残る。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = _mode_for(target)
    descriptor, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding=encoding, newline=newline) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, mode)
        os.replace(temp_path, target)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """バイト列を原子的に書く（pickle などに使う）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = _mode_for(target)
    descriptor, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, mode)
        os.replace(temp_path, target)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


__all__ = ["atomic_write", "atomic_write_bytes"]
