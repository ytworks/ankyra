"""終了コードと、機械が読めるエラー出力。

規約（PLAN.md 6.2）:

- 標準出力は機械が読むもの、標準エラー出力は人間が読むもの。
- エラーは標準エラー出力に **1行の JSON** で出す。`code` / `message` / `hint` を必ず持ち、
  化合物に紐づくエラーなら `ligand_id` も持つ。
- `hint` には「次に取るべき操作」を1文で書く。空文字は許さない。
"""

from __future__ import annotations

import json
import sys
from enum import IntEnum
from typing import IO, Any, Final

UNIDOCK2_INSTALL_HINT: Final = (
    "SHA-256 照合済みのパッケージを使う GPU イメージをリポジトリ直下でビルドして使うこと"
    "（docker build -f docker/Dockerfile --target gpu -t ankyra:gpu .）"
)


class ExitCode(IntEnum):
    """終了コード。値を変えてはいけない（AIエージェントが分岐に使う）。"""

    OK = 0
    """全件成功。"""

    FAILURE = 1
    """想定外の失敗。"""

    USAGE = 2
    """引数の誤り。"""

    PARTIAL = 3
    """一部の化合物が失敗した。残りは成功し、結果は出力済み。"""

    ENVIRONMENT = 4
    """実行環境の不足（エンジンが無い、GPU が無い など）。"""


# --------------------------------------------------------------------------
# エラーコードの語彙。文字列リテラルを散らさず、ここに集める。
# AIエージェントがこの値で分岐するので、既存の値を変えない（追加はよい）。
# --------------------------------------------------------------------------
class ErrorCode:
    """`code` フィールドに入る安定した識別子。"""

    # 引数・設定
    INVALID_ARGUMENT: Final = "invalid_argument"
    CONFLICTING_ARGUMENTS: Final = "conflicting_arguments"
    MISSING_ARGUMENT: Final = "missing_argument"
    UNKNOWN_ENGINE: Final = "unknown_engine"
    RETIRED_ENGINE: Final = "retired_engine"
    INVALID_CONFIG_FILE: Final = "invalid_config_file"

    # 入力ファイル
    INPUT_NOT_FOUND: Final = "input_not_found"
    INVALID_LIBRARY_CSV: Final = "invalid_library_csv"
    INVALID_BOX_FILE: Final = "invalid_box_file"
    INVALID_RECEPTOR: Final = "invalid_receptor"
    INVALID_REFERENCE_SDF: Final = "invalid_reference_sdf"

    # 実行環境
    ENGINE_NOT_FOUND: Final = "engine_not_found"
    DEPENDENCY_NOT_FOUND: Final = "dependency_not_found"
    NO_GPU: Final = "no_gpu"
    WORKDIR_NOT_WRITABLE: Final = "workdir_not_writable"
    CACHE_DIR_NOT_WRITABLE: Final = "cache_dir_not_writable"

    # 実行
    LIGAND_PREPARATION_FAILED: Final = "ligand_preparation_failed"
    RECEPTOR_PREPARATION_FAILED: Final = "receptor_preparation_failed"
    ENGINE_FAILED: Final = "engine_failed"
    NO_COMMON_CORE: Final = "no_common_core"
    OUT_OF_MEMORY: Final = "out_of_memory"
    FAILURE_RATE_EXCEEDED: Final = "failure_rate_exceeded"

    # 再開
    RESUME_STATE_MISSING: Final = "resume_state_missing"
    RESUME_CONFIG_MISMATCH: Final = "resume_config_mismatch"

    UNEXPECTED: Final = "unexpected"


class AnkyraError(Exception):
    """機械が読める形に落とせる例外。

    `hint` は必須である。「次に何をすればよいか」を書けないエラーは、
    AIエージェントにとって使えないため、空文字を禁止する。
    """

    exit_code: ExitCode = ExitCode.FAILURE

    def __init__(
        self,
        code: str,
        message: str,
        hint: str,
        *,
        ligand_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if not hint.strip():
            raise ValueError(f"hint は必須（code={code!r}）: 次に取るべき操作を1文で書くこと")
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.ligand_id = ligand_id
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        """標準エラー出力に出す1行 JSON の中身。"""
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
        }
        if self.ligand_id is not None:
            payload["ligand_id"] = self.ligand_id
        if self.details:
            payload["details"] = self.details
        return payload


class UsageError(AnkyraError):
    """引数の誤り。終了コード 2。"""

    exit_code = ExitCode.USAGE


class EnvironmentNotReady(AnkyraError):
    """実行環境の不足。終了コード 4。

    組み込みの `EnvironmentError`（= `OSError`）と衝突しない名前にしている。
    """

    exit_code = ExitCode.ENVIRONMENT


class PartialFailure(AnkyraError):
    """一部の化合物が失敗した。終了コード 3。結果は既に出力済みであること。"""

    exit_code = ExitCode.PARTIAL


class InputError(AnkyraError):
    """入力ファイルの内容がおかしい。終了コード 2（利用者が直せるもの）。"""

    exit_code = ExitCode.USAGE


def emit_error(error: AnkyraError, stream: IO[str] | None = None) -> None:
    """エラーを標準エラー出力に1行の JSON で書く。

    `ensure_ascii=False` にして日本語のメッセージをそのまま読めるようにし、
    改行を1個だけ付ける（1行1件であることを守る）。
    """
    target = stream if stream is not None else sys.stderr
    target.write(json.dumps(error.to_payload(), ensure_ascii=False, sort_keys=True) + "\n")
    target.flush()


def exit_code_for(error: BaseException) -> ExitCode:
    """例外から終了コードを決める。"""
    if isinstance(error, AnkyraError):
        return error.exit_code
    return ExitCode.FAILURE


__all__ = [
    "AnkyraError",
    "EnvironmentNotReady",
    "ErrorCode",
    "ExitCode",
    "InputError",
    "PartialFailure",
    "UsageError",
    "emit_error",
    "exit_code_for",
]
