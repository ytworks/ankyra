"""実行マニフェスト（PLAN.md 6.2）。

実行ごとに ``run_manifest.json`` を出す。内容は、解決後の設定全体、各エンジンの版、
入力ファイルのハッシュ、乱数シード、ホスト情報、GPU情報、開始終了時刻。

後から「この結果はどの入力・どの版・どのシードで出たのか」を機械が確かめられるようにする。
"""

from __future__ import annotations

import hashlib
import os
import platform
import socket
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, Field

from ankyra import PROGRAM_NAME, __version__
from ankyra.config import dumps_json
from ankyra.io.atomic import atomic_write

#: マニフェストのファイル名。
MANIFEST_FILENAME: Final[str] = "run_manifest.json"
FAILED_MANIFEST_FILENAME: Final[str] = "run_manifest.failed.json"

# 出力先が確定した実行だけを CLI が記録できるようにする。引数検証や dry-run は対象外。
RunStarted = Callable[[Path, dict[str, Any]], None]

#: ハッシュを取るときの読み込み単位。巨大な化合物リストでもメモリを食わない。
_CHUNK_BYTES: Final[int] = 1024 * 1024


class InputFile(BaseModel):
    """入力ファイル1件の記録。"""

    path: str = Field(description="与えられたパス")
    resolved_path: str = Field(description="解決した絶対パス")
    size_bytes: int = Field(description="バイト数")
    sha256: str = Field(description="内容の SHA256")


class RunManifest(BaseModel):
    """1回の実行の記録。"""

    program: str = Field(default=PROGRAM_NAME)
    program_version: str = Field(default=__version__)
    command: list[str] = Field(description="実行されたコマンドライン")
    started_at: str = Field(description="開始時刻（ISO 8601、UTC）")
    finished_at: str | None = Field(default=None, description="終了時刻（ISO 8601、UTC）")
    exit_code: int | None = Field(default=None, description="終了コード")
    seed: int | None = Field(default=None, description="乱数シード")
    settings: dict[str, Any] = Field(default_factory=dict, description="解決後の設定全体")
    engines: dict[str, str | None] = Field(
        default_factory=dict, description="使った外部エンジンの版"
    )
    inputs: list[InputFile] = Field(default_factory=list, description="入力ファイルのハッシュ")
    host: dict[str, Any] = Field(default_factory=dict, description="ホスト情報")
    gpus: list[dict[str, Any]] = Field(default_factory=list, description="GPU 情報")

    def to_json(self) -> str:
        return dumps_json(self.model_dump(mode="json"))


def utc_now() -> str:
    """ISO 8601 の UTC 時刻。マニフェストの時刻はこれで統一する。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_digest(path: str | Path) -> InputFile:
    """入力ファイルの大きさと SHA256 を取る。

    ``hashlib.file_digest`` は Python 3.11 以降にしか無いので、
    3.10 でも動くように自分で読み進める。
    """
    file_path = Path(path)
    digest = hashlib.sha256()
    size = 0
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return InputFile(
        path=str(path),
        resolved_path=str(file_path.resolve()),
        size_bytes=size,
        sha256=digest.hexdigest(),
    )


def host_info() -> dict[str, Any]:
    """ホスト情報。どの機械で走ったかを後から分かるようにする。"""
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_count_logical": os.cpu_count(),
        "cwd": str(Path.cwd()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def start_manifest(
    *,
    command: list[str],
    started_at: str | None = None,
    settings: dict[str, Any],
    seed: int | None = None,
    inputs: list[str | Path] | None = None,
    engines: dict[str, str | None] | None = None,
    gpus: list[dict[str, Any]] | None = None,
) -> RunManifest:
    """実行開始時のマニフェストを組み立てる。"""
    return RunManifest(
        command=command,
        started_at=started_at or utc_now(),
        seed=seed,
        settings=settings,
        engines=engines or {},
        inputs=[file_digest(path) for path in (inputs or []) if Path(path).is_file()],
        host=host_info(),
        gpus=gpus or [],
    )


def write_manifest(directory: str | Path, manifest: RunManifest, *, failed: bool = False) -> Path:
    """マニフェストを出力先に書く。原子的に書くので途中で落ちても壊れない。"""
    path = Path(directory) / (FAILED_MANIFEST_FILENAME if failed else MANIFEST_FILENAME)
    with atomic_write(path) as handle:
        handle.write(manifest.to_json() + "\n")
    return path


__all__ = [
    "FAILED_MANIFEST_FILENAME",
    "MANIFEST_FILENAME",
    "InputFile",
    "RunManifest",
    "RunStarted",
    "file_digest",
    "host_info",
    "start_manifest",
    "utc_now",
    "write_manifest",
]
