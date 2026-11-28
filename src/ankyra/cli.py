"""コマンドライン引数の定義と振り分け。**処理の中身はここに書かない。**

守る規約（PLAN.md 6.2）:

- 標準出力は機械が読むもの、標準エラー出力は人間が読むもの。
- ``--json`` を付けたら標準出力は1個の JSON オブジェクトだけ。前後に装飾を出さない。
- 終了コードを固定する。argparse のエラーも1行 JSON にして終了コード2を返す。
- 対話的な入力を求めない。進捗バー、色付き出力、確認プロンプトは入れない。
- 省略形の引数を受け付けない（``allow_abbrev=False``）。機械が使うので曖昧さを残さない。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import IO, Any

from ankyra import PROGRAM_NAME, __version__
from ankyra.config import dumps_json, get_schema
from ankyra.errors import AnkyraError, ErrorCode, ExitCode, UsageError, emit_error
from ankyra.logging_setup import configure_logging, get_logger
from ankyra.threads import OMP_THREADS_VAR, configure_thread_limits


class _Parser(argparse.ArgumentParser):
    """引数の誤りも1行 JSON で出すための argparse。"""

    def error(self, message: str) -> Any:
        emit_error(
            UsageError(
                ErrorCode.INVALID_ARGUMENT,
                message,
                f"`{PROGRAM_NAME} {self.prog.split(' ', 1)[-1]} --help` で引数を確認すること"
                if " " in self.prog
                else f"`{PROGRAM_NAME} --help` で使い方を確認すること",
            )
        )
        raise SystemExit(ExitCode.USAGE)


def _common_options() -> _Parser:
    """すべてのコマンドに付く引数。

    既定値はすべて ``None`` にする。``--config`` との合成で
    「指定されていない」と「既定値を明示指定した」を区別するため（config.merge_sources）。
    """
    parent = _Parser(add_help=False)
    parent.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=None,
        help="標準出力を1個の JSON オブジェクトだけにする",
    )
    parent.add_argument(
        "--config",
        dest="config",
        metavar="FILE",
        default=None,
        help="設定ファイル（YAML / JSON）。コマンドライン引数がこれを上書きする",
    )
    parent.add_argument(
        "--log-format",
        "--log_format",
        dest="log_format",
        choices=("text", "json"),
        default=None,
        help="標準エラー出力に出すログの形式（json は1行1件の JSON Lines）",
    )
    parent.add_argument(
        "--seed",
        dest="seed",
        type=int,
        default=None,
        help="乱数シード",
    )
    return parent


def build_parser() -> argparse.ArgumentParser:
    """引数の定義。"""
    parser = _Parser(
        prog=PROGRAM_NAME,
        description="AIエージェントが直接操作することを前提にしたドッキング自動化ツール",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{PROGRAM_NAME} {__version__}",
    )
    common = _common_options()
    subcommands = parser.add_subparsers(dest="command", metavar="COMMAND")

    doctor = subcommands.add_parser(
        "doctor",
        parents=[common],
        allow_abbrev=False,
        help="実行環境の検査",
        description="エンジン、補助ツール、GPU、作業ディレクトリを検査して結果を返す",
    )
    doctor.add_argument(
        "--workdir",
        dest="workdir",
        metavar="DIR",
        default=None,
        help="書き込み可否を確かめるディレクトリ（既定は現在のディレクトリ）",
    )
    doctor.set_defaults(handler=_handle_doctor)

    schema = subcommands.add_parser(
        "schema",
        parents=[common],
        allow_abbrev=False,
        help="設定と出力の JSON Schema を出力",
        description="設定と出力の JSON Schema を出力する。名前を省略すると全部出す",
    )
    schema.add_argument(
        "name",
        nargs="?",
        default=None,
        metavar="NAME",
        help="スキーマの名前。省略すると全部",
    )
    schema.set_defaults(handler=_handle_schema)

    return parser


# --------------------------------------------------------------------------
# 各コマンドの入口。実処理は各モジュールに置き、ここでは呼ぶだけにする。
# --------------------------------------------------------------------------
def _handle_doctor(args: argparse.Namespace, stdout: IO[str]) -> ExitCode:
    from ankyra.doctor import run_doctor

    report = run_doctor(workdir=args.workdir)
    usable = any(report.capabilities.values())

    if args.json_output:
        stdout.write(dumps_json(report.to_dict()) + "\n")
    else:
        _write_doctor_text(report, stdout)

    if not report.ok or not usable:
        return ExitCode.ENVIRONMENT
    return ExitCode.OK


def _write_doctor_text(report: Any, stdout: IO[str]) -> None:
    """人間が読む形。色は付けない。進捗も出さない。"""
    stdout.write(f"{report.program} {report.version}\n")
    stdout.write(
        "  使えるエンジン: "
        + (", ".join(name for name, ok in report.capabilities.items() if ok) or "（無し）")
        + "\n"
    )
    if report.gpus:
        stdout.write(
            f"  GPU: {len(report.gpus)} 枚 / ドライバ {report.driver_version}"
            f"{f' / CUDA {report.cuda_version}' if report.cuda_version else ''}\n"
        )
        for gpu in report.gpus:
            stdout.write(
                f"    [{gpu.index}] {gpu.name} "
                f"{gpu.memory_used_mib}/{gpu.memory_total_mib} MiB 使用中\n"
            )
    else:
        stdout.write("  GPU: 検出なし\n")
    stdout.write("\n")
    for check in report.checks:
        mark = {"ok": "OK  ", "missing": "なし", "error": "異常"}[check.status]
        version = f" {check.version}" if check.version else ""
        stdout.write(f"  [{mark}] {check.name}{version} — {check.detail}\n")
        if check.hint:
            stdout.write(f"          → {check.hint}\n")


def _handle_schema(args: argparse.Namespace, stdout: IO[str]) -> ExitCode:
    # スキーマ自体が機械向けの出力なので、--json の有無によらず JSON で出す。
    stdout.write(dumps_json(get_schema(args.name)) + "\n")
    return ExitCode.OK


# --------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None, *, stdout: IO[str] | None = None) -> int:
    """入口。終了コードを返す（console_scripts が ``sys.exit`` に渡す）。"""
    out = stdout if stdout is not None else sys.stdout
    parser = build_parser()
    args = parser.parse_args(argv)

    # ログを先に立てる。進捗・警告は標準エラー出力へ、--json のときは警告以上に絞る。
    # 共通引数はサブコマンド側に付けているので、サブコマンド無しで呼ばれると
    # これらの属性は存在しない。getattr で受ける。
    configure_logging(
        log_format=getattr(args, "log_format", None) or "text",
        quiet=bool(getattr(args, "json_output", False)),
    )
    # LightGBM が OpenMP の既定（全コア）で桁違いに遅くなるのを避ける。
    # モデルのパラメータは触らない（ankyra.threads の docstring に実測値がある）。
    # LightGBM を import する前に設定する必要があるので、ここで行う。
    configured_threads = configure_thread_limits()
    if configured_threads is not None:
        get_logger().debug(
            "%s を %d に設定した",
            OMP_THREADS_VAR,
            configured_threads,
            extra={"omp_num_threads": configured_threads},
        )

    handler: Callable[[argparse.Namespace, IO[str]], ExitCode] | None = getattr(
        args, "handler", None
    )
    if handler is None:
        parser.print_help(sys.stderr)
        return int(ExitCode.USAGE)

    try:
        return int(handler(args, out))
    except AnkyraError as error:
        emit_error(error)
        return int(error.exit_code)
    except KeyboardInterrupt:
        emit_error(
            AnkyraError(
                ErrorCode.UNEXPECTED,
                "中断された",
                "必要なら --resume で再開すること",
            )
        )
        return int(ExitCode.FAILURE)
    except Exception as error:
        emit_error(
            AnkyraError(
                ErrorCode.UNEXPECTED,
                f"{type(error).__name__}: {error}",
                f"`{PROGRAM_NAME} doctor --json` で実行環境を確認すること",
            )
        )
        return int(ExitCode.FAILURE)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
