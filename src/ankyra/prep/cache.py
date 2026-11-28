"""前処理の結果のキャッシュ。

同じ受容体を何度も使うので、変換結果を使い回す（指示書5.2 の「同じ受容体を何度も
使うので、`prepare_protein` で一度 DMS にしてキャッシュする」）。

鍵は**入力の内容そのもの**（SHA256）と、変換に効く設定から作る。
ファイル名や更新時刻では鍵にしない。同じ内容なら別のパスに置かれていても使い回せ、
内容が1バイトでも違えば別物として扱われる。

置き場所は ``~/.cache/ankyra/`` を既定とし、``ANKYRA_CACHE_DIR`` で変えられる
（指示書7.2 が投入件数のキャッシュに ``~/.cache/dockauto/`` を使うのと同じ考え方）。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from ankyra import ENV_PREFIX, PROGRAM_NAME
from ankyra.errors import EnvironmentNotReady, ErrorCode
from ankyra.io.atomic import atomic_write
from ankyra.logging_setup import get_logger

log = get_logger("prep.cache")

#: キャッシュの置き場所を変える環境変数（``ANKYRA_CACHE_DIR``）。
CACHE_DIR_VAR: Final[str] = f"{ENV_PREFIX}_CACHE_DIR"

#: ハッシュを取るときの読み込み単位。巨大な受容体でもメモリを食わない。
_CHUNK_BYTES: Final[int] = 1024 * 1024

#: 鍵の16進表記の長さ。衝突の心配が無く、パスが長くなりすぎない長さにする。
_KEY_LENGTH: Final[int] = 32


def cache_root() -> Path:
    """キャッシュの根のディレクトリ。"""
    override = os.environ.get(CACHE_DIR_VAR, "").strip()
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    if base:
        return Path(base).expanduser() / PROGRAM_NAME
    return Path.home() / ".cache" / PROGRAM_NAME


def ensure_directory(path: Path) -> Path:
    """キャッシュのディレクトリを作る。作れない理由を終了コード4で説明する。

    書き込めない場所を指していることは実際に起きる（Docker の ``/work`` が別の
    利用者のものだった場合など）。素の ``PermissionError`` を上げると「予期しない
    エラー」になって次に何をすればいいか分からないので、ここで言い換える。
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise EnvironmentNotReady(
            ErrorCode.CACHE_DIR_NOT_WRITABLE,
            f"キャッシュのディレクトリを作れない: {path}（{error.strerror or error}）",
            f"{CACHE_DIR_VAR} に書き込めるディレクトリを指すこと。"
            f"既定は ~/.cache/{PROGRAM_NAME} で、Docker では /work が"
            f"別の利用者のものである場合がある",
        ) from error
    return path


def file_sha256(path: str | Path) -> str:
    """ファイルの内容の SHA256。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(*, inputs: list[str | Path], settings: dict[str, Any]) -> str:
    """キャッシュの鍵を作る。

    入力ファイルの**内容**と、変換結果に効く設定だけから作る。
    設定はキーを並べ替えて JSON にするので、辞書の順序に影響されない。
    """
    digest = hashlib.sha256()
    for path in inputs:
        digest.update(file_sha256(path).encode("ascii"))
        digest.update(b"\x00")
    digest.update(
        json.dumps(settings, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    )
    return digest.hexdigest()[:_KEY_LENGTH]


@dataclass(frozen=True)
class CacheEntry:
    """キャッシュの1件。"""

    key: str
    directory: Path

    def path(self, name: str) -> Path:
        """この件の中のファイルのパス。"""
        return self.directory / name

    def has(self, name: str) -> bool:
        """そのファイルが既にあるか。"""
        return self.path(name).is_file()


class PrepCache:
    """前処理の結果を置く場所。

    1件が1ディレクトリで、その中に変換結果（PDBQT、DMS など）と
    ``meta.json``（何から作ったかの記録）を置く。
    """

    def __init__(self, root: str | Path | None = None, *, kind: str = "prep") -> None:
        self.root = (Path(root) if root is not None else cache_root()) / kind

    def entry(self, *, inputs: list[str | Path], settings: dict[str, Any]) -> CacheEntry:
        """鍵を計算して、その置き場所を返す。ディレクトリはまだ作らない。"""
        key = cache_key(inputs=inputs, settings=settings)
        return CacheEntry(key=key, directory=self.root / key)

    def prepare_directory(self, entry: CacheEntry, *, meta: dict[str, Any]) -> Path:
        """キャッシュの置き場所を作り、何から作ったかを記録する。"""
        ensure_directory(entry.directory)
        with atomic_write(entry.path("meta.json")) as handle:
            handle.write(
                json.dumps({"key": entry.key, **meta}, ensure_ascii=False, sort_keys=True, indent=2)
                + "\n"
            )
        return entry.directory

    def store(self, entry: CacheEntry, name: str, source: str | Path) -> Path:
        """作ったファイルをキャッシュに入れる。

        一時ファイルに写してから差し替えるので、途中で落ちても壊れたファイルが残らない。
        """
        ensure_directory(entry.directory)
        target = entry.path(name)
        temporary = entry.path(f".{name}.incoming")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
        return target

    def clear(self) -> int:
        """キャッシュを全部消す。消した件数を返す。"""
        if not self.root.is_dir():
            return 0
        removed = 0
        for child in self.root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
                removed += 1
        log.info("キャッシュを %d 件消した", removed, extra={"removed": removed})
        return removed

    def size_bytes(self) -> int:
        """キャッシュが使っている容量。"""
        if not self.root.is_dir():
            return 0
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())


__all__ = [
    "CACHE_DIR_VAR",
    "CacheEntry",
    "PrepCache",
    "cache_key",
    "cache_root",
    "ensure_directory",
    "file_sha256",
]
