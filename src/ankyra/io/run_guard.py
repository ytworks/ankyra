"""dock と al の書き込みを出力先ごとに排他し、初回の環境エラーを扱う。"""

from __future__ import annotations

import fcntl
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from ankyra.errors import EnvironmentNotReady, ErrorCode, UsageError
from ankyra.io.results import check_progress_paths, reset_progress
from ankyra.logging_setup import get_logger
from ankyra.prep.cache import file_sha256

log = get_logger("io.run_guard")


def _unchanged(path: Path, created: os.stat_result) -> bool:
    """差し替え・追記・その後の切り詰めも含め、変更のあったものを保護する。"""
    current = path.lstat()
    return (
        stat.S_ISREG(current.st_mode)
        and os.path.samestat(created, current)
        and created.st_size == current.st_size
        and created.st_mtime_ns == current.st_mtime_ns
        and created.st_ctime_ns == current.st_ctime_ns
    )


@dataclass
class ProgressSession:
    """この新規実行が作成した空の進捗と、AL の初期状態だけを追跡する。"""

    progress: Path
    checkpoint: Path | None
    force: bool
    _created: os.stat_result | None = field(init=False, default=None)
    _initial: os.stat_result | None = field(init=False, default=None)
    _initial_digest: str | None = field(init=False, default=None)

    def reset(self) -> None:
        """受容体の前処理中に作られた履歴も明示指定なしには置換しない。"""
        if self.checkpoint is not None:
            check_progress_paths(self.checkpoint, resume=False, force=self.force)
        self._created = reset_progress(self.progress, force=self.force)

    def track_initial_state(self, cycle: int) -> None:
        """選択開始前の状態を保存した直後に呼ぶ。"""
        if self._created is not None and self.checkpoint is not None and cycle == 0:
            try:
                initial = self.checkpoint.lstat()
                if stat.S_ISREG(initial.st_mode):
                    # 同一時刻に同じバイト数で上書きされた場合も検出する。
                    self._initial_digest = file_sha256(self.checkpoint)
                    self._initial = initial
            except OSError as error:
                log.warning("初期状態を確認できないため自動削除を無効にする: %s", error)

    def _discard_unused(self) -> None:
        if self._created is None or self._created.st_size != 0:
            return
        try:
            if not _unchanged(self.progress, self._created):
                return
            if self.checkpoint is not None:
                if (
                    self._initial is None
                    or not _unchanged(self.checkpoint, self._initial)
                    or file_sha256(self.checkpoint) != self._initial_digest
                ):
                    return
                self.checkpoint.unlink()
            self.progress.unlink()
        except OSError as error:
            # 後片付けの失敗で本来のエラー（終了コード4）を隠さない。
            log.warning("初期進捗を片付けられなかった: %s", error)


@contextmanager
def progress_session(
    progress: Path,
    *,
    resume: bool,
    force: bool,
    checkpoint: Path | None = None,
    output_stack: ExitStack | None = None,
) -> Iterator[ProgressSession]:
    """本実行の前処理・履歴修復から、終了時の後片付けまでロックを保つ。

    履歴は原子的な置換で inode が変わるため、出力先のディレクトリをロックする。
    dry-run は呼び出し側で先に返し、空の出力先もロックファイルも作らない。
    """
    directory = progress.parent
    if resume and checkpoint is not None and not directory.exists():
        raise UsageError(
            ErrorCode.RESUME_STATE_MISSING,
            f"再開するための状態ファイルが無い: {checkpoint}",
            "前回の出力先を指定するか、--resume を外して最初から実行すること",
        )

    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        raise EnvironmentNotReady(
            ErrorCode.WORKDIR_NOT_WRITABLE,
            f"出力先を開けない: {directory}（{error}）",
            "読み書きできるディレクトリを --resultpath に指定すること",
        ) from error
    # CLI はコマンドから戻った後にもマニフェストを書く。API 直接呼び出しは
    # ここを出た時点で、CLI は成功時・失敗時とも記録を書き終えた時点で解放する。
    with ExitStack() as local:
        (output_stack if output_stack is not None else local).callback(os.close, fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise UsageError(
                ErrorCode.CONFLICTING_ARGUMENTS,
                f"別の実行が出力先を使用している: {directory}",
                "先の実行の終了を待つか、別の --resultpath を指定すること",
            ) from error
        except OSError as error:
            raise EnvironmentNotReady(
                ErrorCode.WORKDIR_NOT_WRITABLE,
                f"出力先をロックできない: {directory}（{error}）",
                "ファイルロックの使える場所を --resultpath に指定すること",
            ) from error
        # ロック待ち前の検査からここまでに、別の実行が完了している場合がある。
        paths = (progress,) if checkpoint is None else (checkpoint, progress)
        check_progress_paths(*paths, resume=resume, force=force)
        session = ProgressSession(progress, checkpoint, force)
        try:
            yield session
        except EnvironmentNotReady:
            if not resume and not force:
                session._discard_unused()
            raise
