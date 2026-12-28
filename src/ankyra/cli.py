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
import logging
import sys
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import IO, Any, Final

from ankyra import PROGRAM_NAME, __version__
from ankyra.al.arguments import add_al_arguments
from ankyra.config import DEFAULT_ENGINE, dumps_json, get_schema, load_config_file
from ankyra.errors import AnkyraError, ErrorCode, ExitCode, UsageError, emit_error
from ankyra.logging_setup import configure_logging, get_logger
from ankyra.manifest import RunStarted, utc_now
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
        help="乱数シード（**0 は避けること**: Vina は seed 0 で自動シードを使うため再現しない）",
    )
    return parent


def _add_failure_arguments(parser: argparse.ArgumentParser) -> None:
    from ankyra.prep.commands import DEFAULT_FAILURE_RATE_MIN_SAMPLES

    parser.add_argument(
        "--max-failure-rate",
        "--max_failure_rate",
        type=float,
        default=None,
        help="失敗割合がこの値を超えたら新規投入を止める（既定 1.0、0 は最初の失敗で停止）",
    )
    parser.add_argument(
        "--failure-rate-min-samples",
        "--failure_rate_min_samples",
        type=int,
        default=DEFAULT_FAILURE_RATE_MIN_SAMPLES,
        help=f"今回の確定件数がこの値に達したら失敗率を判定する（1以上、既定 {DEFAULT_FAILURE_RATE_MIN_SAMPLES}）",
    )


def _add_engine_arguments(parser: argparse.ArgumentParser) -> None:
    """dock と al で同じオプションを登録する。"""
    parser.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="出力先のこのコマンドの進捗を初期化して新規実行する（--resume と併用不可）",
    )
    parser.add_argument(
        "--num-modes",
        "--num_modes",
        dest="num_modes",
        type=int,
        default=None,
        help="出力するポーズ数（既定は Vina 9、Uni-Dock2 10）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="同時に走らせるプロセス数（既定は物理コア数）",
    )
    parser.add_argument(
        "--cpu-per-worker",
        "--cpu_per_worker",
        dest="cpu_per_worker",
        type=int,
        default=None,
        help="1プロセスが使うスレッド数（既定 1）",
    )
    parser.add_argument(
        "--template-sdf",
        "--template_sdf",
        dest="template_sdf",
        default=None,
        metavar="FILE",
        help="テンプレートドッキングの参照化合物（Uni-Dock2 のみ）",
    )
    parser.add_argument(
        "--no-cache",
        "--no_cache",
        dest="no_cache",
        action="store_true",
        default=None,
        help="受容体と GPU バッチ調整のキャッシュを使わない",
    )
    parser.add_argument(
        "--cache-dir",
        "--cache_dir",
        dest="cache_dir",
        default=None,
        metavar="DIR",
        help="キャッシュの置き場所",
    )
    parser.add_argument(
        "--core-atom-mapping",
        "--core_atom_mapping",
        dest="core_atom_mapping",
        default=None,
        metavar="FILE",
        help="共通骨格の原子対応を手で指定する JSON（既定は自動）",
    )
    parser.add_argument(
        "--min-core-atoms",
        "--min_core_atoms",
        dest="min_core_atoms",
        type=int,
        default=None,
        help="共通骨格とみなす最小の重原子数（既定は参照化合物の重原子数の半分）",
    )
    parser.add_argument(
        "--gpus",
        dest="gpus",
        default=None,
        help="使う GPU（all / 0,1 のような番号 / 枚数の数値。既定 all、Uni-Dock2 のみ）",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        default=None,
        help="1回に投入する化合物の件数。auto（既定）か整数（Uni-Dock2 のみ）",
    )
    parser.add_argument(
        "--max-batch-size",
        "--max_batch_size",
        dest="max_batch_size",
        type=int,
        default=None,
        help="投入件数の上限（Uni-Dock2 のみ）",
    )
    parser.add_argument(
        "--vram-fraction",
        "--vram_fraction",
        dest="vram_fraction",
        type=float,
        default=None,
        help="投入件数の目安に使う GPU メモリの割合（既定 0.9、Uni-Dock2 のみ）",
    )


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

    prep = subcommands.add_parser(
        "prep",
        allow_abbrev=False,
        help="受容体と化合物の前処理",
        description="受容体と化合物を、エンジンが受け取る形式に変換する",
    )
    prep_kinds = prep.add_subparsers(dest="prep_kind", metavar="KIND")

    prep_receptor = prep_kinds.add_parser(
        "receptor",
        parents=[common],
        allow_abbrev=False,
        help="受容体を PDBQT / DMS にしてキャッシュする",
    )
    prep_receptor.add_argument("--pdb", metavar="FILE", help="受容体の PDB")
    prep_receptor.add_argument(
        "--format",
        dest="fmt",
        choices=("pdbqt", "dms"),
        default="pdbqt",
        help="pdbqt は Vina 用、dms は Uni-Dock2 用（既定: pdbqt）",
    )
    prep_receptor.add_argument(
        "--cache-dir",
        "--cache_dir",
        dest="cache_dir",
        metavar="DIR",
        default=None,
        help="キャッシュの置き場所（既定は ~/.cache/ankyra）",
    )
    prep_receptor.add_argument(
        "--no-cache",
        "--no_cache",
        dest="no_cache",
        action="store_true",
        default=None,
        help="キャッシュを使わない",
    )
    prep_receptor.add_argument(
        "--force",
        dest="force",
        action="store_true",
        default=None,
        help="キャッシュを無視して作り直す",
    )
    prep_receptor.add_argument(
        "--timeout",
        dest="timeout_s",
        type=float,
        default=None,
        help="外部コマンドを待つ上限（秒、既定 3600）",
    )
    prep_receptor.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        default=None,
        help="実行せず、予定と見積りを出す",
    )
    prep_receptor.set_defaults(
        handler=_handle_prep_receptor, required_values=("pdb",), manifest_dir_attr="outdir"
    )

    prep_ligands = prep_kinds.add_parser(
        "ligands",
        parents=[common],
        allow_abbrev=False,
        help="化合物リストを前処理し、エラー化合物を除いて書き出す",
    )
    prep_ligands.add_argument("--libpath", metavar="FILE", help="化合物リストCSV")
    prep_ligands.add_argument(
        "--format",
        dest="fmt",
        choices=("pdbqt", "sdf"),
        default="pdbqt",
        help="pdbqt は Vina 用（1化合物1ファイル）、sdf は Uni-Dock2 用（1ファイル）",
    )
    prep_ligands.add_argument("--idcol", dest="idcol", default="ID", help="ID 列の列名（既定: ID）")
    prep_ligands.add_argument(
        "--outdir", dest="outdir", metavar="DIR", default=None, help="出力先（既定: ./prepared）"
    )
    _add_failure_arguments(prep_ligands)
    prep_ligands.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        default=None,
        help="実行せず、予定と見積りを出す",
    )
    prep_ligands.set_defaults(
        handler=_handle_prep_ligands, required_values=("libpath",), manifest_dir_attr="outdir"
    )
    prep.set_defaults(handler=_handle_prep_without_kind)

    dock = subcommands.add_parser(
        "dock",
        parents=[common],
        allow_abbrev=False,
        help="ドッキングを実行する",
        description="受容体と化合物リストを受け取り、指定したエンジンでドッキングする",
    )
    dock.add_argument(
        "--engine",
        "--sf-name",
        "--sf_name",
        dest="engine",
        default=DEFAULT_ENGINE,
        help="vina か unidock2（unidock は unidock2 の別名）",
    )
    dock.add_argument("--pdb", metavar="FILE", help="受容体の PDB")
    dock.add_argument("--libpath", metavar="FILE", help="化合物リストCSV")
    dock.add_argument(
        "--center",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="ボックス中心（3値）",
    )
    dock.add_argument(
        "--size",
        nargs=3,
        type=float,
        default=None,
        metavar=("DX", "DY", "DZ"),
        help="ボックスの各辺の長さ（3値）。既定値は無い",
    )
    dock.add_argument("--boxfile", default=None, metavar="FILE", help="ボックスファイル（CSV）")
    dock.add_argument("--idcol", default="ID", help="ID 列の列名（既定: ID）")
    dock.add_argument(
        "--resultpath",
        dest="resultpath",
        default=None,
        metavar="DIR",
        help="出力先ディレクトリ（既定: .）",
    )
    dock.add_argument(
        "--exhaustiveness",
        type=int,
        default=None,
        help="探索の強さ（既定は Vina 8、Uni-Dock2 512）。--num-modes と --cpu-per-worker とは独立",
    )
    dock.add_argument(
        "--is-dump",
        "--is_dump",
        dest="dump_poses",
        action="store_true",
        default=None,
        help="ポーズファイルを保存する",
    )
    _add_failure_arguments(dock)
    dock.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=None,
        help="完了済みの化合物を再計算しない",
    )
    dock.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        default=None,
        help="実行せず、予定と見積りを出す",
    )
    _add_engine_arguments(dock)
    dock.set_defaults(
        handler=_handle_dock, required_values=("pdb", "libpath"), manifest_dir_attr="resultpath"
    )

    al = subcommands.add_parser(
        "al",
        parents=[common],
        allow_abbrev=False,
        help="能動学習",
        description=(
            "ドッキング計算と予測モデルを交互に回し、計算する化合物を順次選ぶ。"
            "引数名は既存実装の activeLearning() のものをそのまま使う"
        ),
    )
    add_al_arguments(al)
    _add_engine_arguments(al)
    _add_failure_arguments(al)
    al.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        default=None,
        help="実行せず、解決後の設定と対象件数を出す",
    )
    al.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=None,
        help="前回の実行が書いた状態ファイルから続ける（完了したサイクルをやり直さない）",
    )
    al.set_defaults(
        handler=_handle_al, required_values=("libpath", "pdb"), manifest_dir_attr="resultpath"
    )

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


def _batch_size(value: str | None) -> int | None:
    """``--batch-size`` の ``auto`` と整数を解釈する。``auto`` は自動調整なので None。"""
    if value is None or value.strip().lower() == "auto":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--batch-size が読めない: {value!r}",
            "auto か正の整数を指定すること",
        ) from exc
    if parsed < 1:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--batch-size に 1 以上を指定すること（{parsed} が与えられた）",
            "auto か正の整数を指定すること",
        )
    return parsed


def _handle_al(args: argparse.Namespace, stdout: IO[str]) -> ExitCode:
    from ankyra.al.arguments import resolve_al_values
    from ankyra.al.commands import run_al

    values = resolve_al_values(args)
    result = run_al(
        **values,
        seed=args.seed,
        **_engine_arguments(args),
        max_failure_rate=(args.max_failure_rate if args.max_failure_rate is not None else 1.0),
        failure_rate_min_samples=args.failure_rate_min_samples,
        log_format=getattr(args, "log_format", None) or "text",
        quiet=bool(getattr(args, "json_output", False)),
        on_start=_remember_run(args),
        dry_run=bool(args.dry_run),
        resume=bool(args.resume),
    )
    _write_result(result, args, stdout)
    return result.exit_code


def _engine_arguments(args: argparse.Namespace) -> dict[str, Any]:
    return dict(
        _output_stack=args.output_stack,
        force=bool(args.force),
        num_modes=args.num_modes,
        workers=args.workers,
        cpu_per_worker=args.cpu_per_worker,
        use_cache=not bool(args.no_cache),
        cache_dir=args.cache_dir,
        template_sdf=args.template_sdf,
        core_atom_mapping=args.core_atom_mapping,
        min_core_atoms=args.min_core_atoms,
        gpus=args.gpus,
        batch_size=_batch_size(args.batch_size),
        max_batch_size=args.max_batch_size,
        vram_fraction=args.vram_fraction,
    )


def _handle_dock(args: argparse.Namespace, stdout: IO[str]) -> ExitCode:
    from ankyra.engines.commands import run_dock

    result = run_dock(
        engine=args.engine,
        **_engine_arguments(args),
        pdb=args.pdb,
        libpath=args.libpath,
        center=args.center,
        size=args.size,
        boxfile=args.boxfile,
        resultpath=args.resultpath or ".",
        idcol=args.idcol,
        exhaustiveness=args.exhaustiveness,
        seed=args.seed,
        dump_poses=bool(args.dump_poses),
        max_failure_rate=(args.max_failure_rate if args.max_failure_rate is not None else 1.0),
        failure_rate_min_samples=args.failure_rate_min_samples,
        resume=bool(args.resume),
        on_start=_remember_run(args),
        dry_run=bool(args.dry_run),
    )
    _write_result(result, args, stdout)
    return result.exit_code


def _handle_prep_without_kind(args: argparse.Namespace, stdout: IO[str]) -> ExitCode:
    raise UsageError(
        ErrorCode.MISSING_ARGUMENT,
        "prep には receptor か ligands を指定する",
        f"`{PROGRAM_NAME} prep receptor --help` か `{PROGRAM_NAME} prep ligands --help` を見ること",
    )


def _handle_prep_receptor(args: argparse.Namespace, stdout: IO[str]) -> ExitCode:
    from ankyra.prep.commands import run_prep_receptor
    from ankyra.prep.receptor import DEFAULT_TIMEOUT_S

    result = run_prep_receptor(
        pdb=args.pdb,
        fmt=args.fmt,
        use_cache=not bool(args.no_cache),
        cache_dir=args.cache_dir,
        force=bool(args.force),
        timeout_s=args.timeout_s if args.timeout_s is not None else DEFAULT_TIMEOUT_S,
        on_start=_remember_run(args),
        dry_run=bool(args.dry_run),
    )
    _write_result(result, args, stdout)
    return result.exit_code


def _handle_prep_ligands(args: argparse.Namespace, stdout: IO[str]) -> ExitCode:
    from ankyra.prep.commands import run_prep_ligands

    result = run_prep_ligands(
        libpath=args.libpath,
        outdir=args.outdir or "prepared",
        fmt=args.fmt,
        idcol=args.idcol,
        seed=args.seed,
        max_failure_rate=(args.max_failure_rate if args.max_failure_rate is not None else 1.0),
        failure_rate_min_samples=args.failure_rate_min_samples,
        on_start=_remember_run(args),
        dry_run=bool(args.dry_run),
    )
    _write_result(result, args, stdout)
    return result.exit_code


def _remember_run(args: argparse.Namespace) -> RunStarted:
    """処理中に例外が起きた場合にも、実際に選ばれた出力先と設定を使う。"""

    def remember(directory: Path, settings: dict[str, Any]) -> None:
        args.resolved_output_dir = str(directory)
        args.resolved_settings = settings

    return remember


def _write_result(result: Any, args: argparse.Namespace, stdout: IO[str]) -> None:
    """結果を標準出力に書く。--json なら1個の JSON だけ。

    あわせて、コマンドが**実際に使った出力先**を引数の名前空間に控える。
    実行の記録（`run_manifest.json`）をどこに書くかはこれで決める
    （引数の値を見ると、既定値を使った場合に違う場所へ書いてしまう）。
    """
    args.resolved_output_dir = getattr(result, "output_dir", None)
    args.resolved_settings = getattr(result, "resolved_settings", None) or getattr(
        args, "resolved_settings", {}
    )
    engine_settings = result.payload.get("engine_settings") or {}
    args.used_gpu_ids = engine_settings.get("gpus", [])
    if getattr(args, "json_output", False):
        stdout.write(dumps_json(result.payload) + "\n")
        return
    payload = result.payload
    if payload.get("dry_run"):
        if payload.get("receptor_check") == "pending_conversion":
            stdout.write("暫定値（受容体の変換結果は本実行で再照合）\n")
        if "n_resumed" in payload:
            stdout.write(f"再開済み {payload['n_resumed']} 件\n")
        stdout.write(f"対象 {payload['n_targets']} 件\n")
        seconds = payload["estimated_seconds"]
        stdout.write(f"見積り {seconds} 秒\n" if seconds is not None else "見積り 不明\n")
        for command in payload["planned_commands"]:
            stdout.write("  実行予定: " + " ".join(command) + "\n")
        return
    for key in ("n_input", "n_prepared", "n_failed"):
        if key in payload:
            stdout.write(f"{key}: {payload[key]}\n")
    if payload.get("failed_by_reason"):
        stdout.write(f"失敗の理由: {payload['failed_by_reason']}\n")
    if "receptor" in payload:
        receptor = payload["receptor"]
        stdout.write(f"{receptor['format']}: {receptor['path']}（{receptor['tool']}）\n")
    if "n_cycles" in payload:
        stdout.write(f"サイクル数: {payload['n_cycles']}\n")
        if payload.get("stopped_cycle") is not None:
            stdout.write(
                f"失敗率の上限を超え、サイクル{payload['stopped_cycle']}を中断しました"
                f"（このサイクルの未処理 {payload['n_unprocessed']} 件）。"
                "--resume で再開できます。\n"
            )
        for cycle in payload.get("cycles", []):
            stdout.write(
                f"  サイクル{cycle['cycle']}: 計算 {cycle['n_docked_now']} 件 "
                f"学習 {cycle['n_trained_on']} 件 "
                f"相関 {cycle['train']['coeficient']}\n"
            )
    for key in ("n_docked", "n_resumed"):
        if key in payload:
            stdout.write(f"{key}: {payload[key]}\n")
    if "summary" in payload:
        summary = payload["summary"]
        stdout.write(f"最良スコア: {summary.get('best_score')}\n")
    if "output" in payload:
        output = payload["output"]
        stdout.write(
            "出力: "
            + str(output.get("results_csv") or output.get("sdf") or output.get("directory"))
            + "\n"
        )


def _handle_schema(args: argparse.Namespace, stdout: IO[str]) -> ExitCode:
    # スキーマ自体が機械向けの出力なので、--json の有無によらず JSON で出す。
    stdout.write(dumps_json(get_schema(args.name)) + "\n")
    return ExitCode.OK


# --------------------------------------------------------------------------
#: 設定ファイルで指定できない項目。実行のたびに決めるものや、ファイルに
#: 書いても意味がないもの。**これをファイルに書いたらエラーにする。**
NON_CONFIGURABLE: Final = frozenset(
    {
        "handler",
        "required_values",
        "manifest_dir_attr",
        "resolved_output_dir",
        "output_stack",
        "config",
        "resolved_settings",
        "used_gpu_ids",
        "prep_kind",
        "command",
    }
)


def configurable_keys(args: argparse.Namespace) -> set[str]:
    """このサブコマンドが設定ファイルから受け取れるキー。"""
    return {key for key in vars(args) if key not in NON_CONFIGURABLE}


def _walk_actions(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """サブコマンドを含めて、すべての引数の定義を集める。"""
    collected: list[argparse.Action] = []
    for action in parser._actions:
        collected.append(action)
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                collected.extend(_walk_actions(sub))
    return collected


def _selected_actions(args: argparse.Namespace) -> list[argparse.Action]:
    """いま選ばれているサブコマンドの引数定義だけを返す。

    `args` は `command` にサブコマンド名を持つ（`prep` のように入れ子なら
    さらに下の名前を持つ）。その parser まで降りてから引数を集める。
    """
    parser: argparse.ArgumentParser = build_parser()
    collected: list[argparse.Action] = list(parser._actions)
    namespace = vars(args)
    for level in ("command", "prep_kind"):
        name = namespace.get(level)
        if not isinstance(name, str):
            continue
        subparsers = [
            action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
        ]
        if not subparsers or name not in subparsers[0].choices:
            break
        parser = subparsers[0].choices[name]
        collected.extend(parser._actions)
    return collected


def explicit_cli_keys(argv: Sequence[str] | None) -> set[str]:
    """**コマンドラインで実際に渡された**項目の名前を返す。

    「指定されていない」を既定値が ``None`` かどうかで判定してはいけない。
    ``--engine`` のように既定値を持つ引数では、ファイルに書いた値が
    黙って既定値に負ける（`engine: unidock2` と書いても `vina` で走っていた）。

    そこで既定値を一切入れない parser でもう一度解析し、**現れた項目だけ**を
    「明示された」とみなす。argparse の ``SUPPRESS`` は、渡されなかった引数を
    名前空間に入れない。
    """
    probe = build_parser()
    for action in _walk_actions(probe):
        action.default = argparse.SUPPRESS
    try:
        parsed = probe.parse_args(list(argv) if argv is not None else None)
    except SystemExit:  # pragma: no cover - 本番の解析が先に失敗する
        return set()
    return set(vars(parsed))


def _coerce(value: Any, action: argparse.Action, key: str, path: str) -> Any:
    """設定ファイルの値を、その引数の型に合わせて検証する。

    検証しないと `exhaustiveness: bad` が終了0で通り、あとで分かりにくい形で
    失敗する（整数のはずの場所に文字列が入ったまま計算に進む）。
    """

    def fail(detail: str) -> UsageError:
        return UsageError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"設定ファイルの {key} が正しくない（{path}）: {detail}",
            f"{key} は {action.help or 'この引数の説明を参照'}",
        )

    if value is None:
        # null は省略扱い。必須項目は合成後に require_values で検査する。
        return action.default
    if key in ("gpus", "batch_size") and type(value) is int:
        # YAML の枚数・バッチ件数も CLI と同じ構文で解釈する。
        return str(value)
    if isinstance(action, argparse._StoreTrueAction | argparse._StoreFalseAction):
        if not isinstance(value, bool):
            raise fail(f"真偽値が必要だが {value!r} だった")
        return value

    converter = action.type if callable(action.type) else None

    def one(item: Any) -> Any:
        if converter is None or converter is str:
            if not isinstance(item, str):
                raise fail(f"文字列が必要だが {item!r} だった")
            return item
        if isinstance(item, bool):
            raise fail(f"{item!r} は数や文字列として読めない")
        try:
            converted_item = converter(item)
        except (TypeError, ValueError, OverflowError) as error:
            raise fail(f"{item!r} を変換できない（{error}）") from error
        # **値が変わる変換は黙って受けない。** `exhaustiveness: 1.9` が
        # 警告も無く 1 になっていた（指定した値で計算されていない）
        if isinstance(item, float) and converter is int and converted_item != item:
            raise fail(f"{item!r} は整数でない（{converted_item} に切り捨てられる）")
        return converted_item

    if action.nargs in (None, "?"):
        converted = one(value)
    else:
        if not isinstance(value, list):
            raise fail(f"一覧が必要だが {value!r} だった")
        converted = [one(item) for item in value]
        if isinstance(action.nargs, int) and len(converted) != action.nargs:
            raise fail(f"{action.nargs} 個必要だが {len(converted)} 個だった")

    if action.choices:
        values = converted if isinstance(converted, list) else [converted]
        for item in values:
            if item not in action.choices:
                raise fail(
                    f"{item!r} は使えない（使えるのは {', '.join(map(str, action.choices))}）"
                )
    return converted


def apply_config_file(args: argparse.Namespace, *, argv: Sequence[str] | None = None) -> list[str]:
    """``--config`` の内容を引数に合成する（docs/cli.md §2）。

    優先順位は **既定値 → ファイル → コマンドラインで明示した値**。
    「明示した値」は :func:`explicit_cli_keys` で判定する（既定値の有無に
    依存しない）。値は各引数の型・選択肢・個数で検証する。

    知らないキーは**黙って無視せずエラーにする**（§2.1）。Uni-Dock2 が未知の
    YAML キーを無言で捨てて箱が既定値で走る、という落とし穴を踏んだので、
    同じことを本ツールでは起こさない。
    """
    path = getattr(args, "config", None)
    if not path:
        return []
    file_values = load_config_file(path)
    allowed = configurable_keys(args)
    unknown = sorted(set(file_values) - allowed)
    if unknown:
        raise UsageError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"設定ファイルに知らない項目がある: {', '.join(unknown)}",
            f"このコマンドで使える項目: {', '.join(sorted(allowed))}",
        )

    explicit = explicit_cli_keys(argv)
    # **選んだサブコマンド自身の引数定義で検証する。** 全サブコマンドを
    # まとめて集めると、同じ `dest` を持つ引数が互いを上書きする
    # （`prep ligands` の `--format`（pdbqt/sdf）が `prep receptor` の
    #   `--format`（pdbqt/dms）を潰し、`fmt: dms` が終了2、`fmt: sdf` が通っていた）。
    actions = {action.dest: action for action in _selected_actions(args)}
    applied: list[str] = []
    for key, value in file_values.items():
        if key in explicit:
            continue  # コマンドラインで明示された値が勝つ
        action = actions.get(key)
        setattr(args, key, _coerce(value, action, key, str(path)) if action else value)
        applied.append(key)
    return sorted(applied)


def require_values(args: argparse.Namespace) -> None:
    """必須項目が揃っているかを**合成の後に**確かめる。

    argparse の ``required=True`` で見ていたため、必須項目を設定ファイルだけに
    書くと引数解析の時点で止まっていた（設定ファイルを読む前なので当然そうなる）。
    """
    missing = [
        name for name in getattr(args, "required_values", ()) if getattr(args, name, None) is None
    ]
    if missing:
        flags = ", ".join(f"--{name.replace('_', '-')}" for name in missing)
        raise UsageError(
            ErrorCode.MISSING_ARGUMENT,
            f"必須の項目が指定されていない: {flags}",
            f"コマンドラインで {flags} を渡すか、--config のファイルに書くこと",
        )


#: 入力ファイルとして記録する引数。内容のハッシュをマニフェストに残す。
MANIFEST_INPUT_ATTRS: Final = (
    "pdb",
    "libpath",
    "boxfile",
    "initial_libpath",
    "restart_path",
    "template_sdf",
    "core_atom_mapping",
)


def write_run_manifest(
    args: argparse.Namespace,
    *,
    directory: str | None,
    started_at: str,
    exit_code: int,
    argv: Sequence[str] | None,
    failed: bool = False,
) -> None:
    """``run_manifest.json`` を出力先に書く（docs/cli.md §5.4 の約束）。

    **計算コマンドから必ず書く。** `start_manifest` と `write_manifest` は
    用意してあったのに誰も呼んでおらず、約束していた「入力ハッシュ・版・設定・
    シードを結果から追跡できる」が成り立っていなかった。

    ``directory`` は**コマンドが実際に使った出力先**である（`CommandResult`
    が返す）。引数の値を見ると、既定値を使った場合に違う場所へ書いてしまう
    （`prep ligands` は `./prepared` に出しているのに記録はカレントに書かれ、
    直前の `dock` の記録を上書きしていた）。

    書けなくても計算の結果は正しいので、**書けないことで実行を失敗させない**
    （出力先が読み取り専用の場合など）。警告だけ出す。
    """
    if directory is None or getattr(args, "dry_run", False):
        return

    from ankyra.manifest import start_manifest, write_manifest

    settings = {
        key: value for key, value in sorted(vars(args).items()) if key not in NON_CONFIGURABLE
    }
    inputs = [
        getattr(args, name)
        for name in MANIFEST_INPUT_ATTRS
        if isinstance(getattr(args, name, None), str)
    ]
    settings.update(getattr(args, "resolved_settings", {}))
    gpu_ids = getattr(args, "used_gpu_ids", [])
    gpus: list[dict[str, Any]] = []
    if gpu_ids:
        from ankyra.doctor import collect_gpus

        detected = {gpu.index: gpu.model_dump() for gpu in collect_gpus()[0]}
        gpus = [detected.get(index, {"index": index}) for index in gpu_ids]
    manifest = start_manifest(
        started_at=started_at,
        gpus=gpus,
        command=[PROGRAM_NAME, *(list(argv) if argv is not None else sys.argv[1:])],
        settings=settings,
        seed=getattr(args, "seed", None),
        inputs=list(inputs),
        engines=_engine_versions(args),
    )
    manifest = manifest.model_copy(update={"finished_at": utc_now(), "exit_code": int(exit_code)})
    try:
        path = write_manifest(directory, manifest, failed=failed)
    except OSError as error:
        get_logger().warning(
            "実行の記録を書けなかった: %s（%s）",
            directory,
            error.strerror or error,
        )
        return
    get_logger().debug("実行の記録を書いた: %s", path, extra={"path": str(path)})


def _engine_versions(args: argparse.Namespace) -> dict[str, str | None]:
    """使ったエンジンの版だけを調べる。使っていないエンジンは見ない。"""
    # **解決後のエンジンを使う。** 生の argparse 値は省略時 None なので、
    # 既定の Vina で走った実行の記録が `engines: {}` になっていた。
    name = getattr(args, "engine", None) or getattr(args, "sf_name", None)
    if name is None:
        # どちらの引数も持つコマンドでなければ記録しない
        if not hasattr(args, "engine") and not hasattr(args, "sf_name"):
            return {}
        name = DEFAULT_ENGINE
    from ankyra.config import normalize_engine

    try:
        resolved = normalize_engine(str(name))
    except AnkyraError:
        return {}
    from ankyra.doctor import check_unidock2, check_vina

    if resolved == "vina":
        return {resolved: check_vina().version}
    # unidock2 は `unidock2` と `ud2` の2つを返す。版は同じなので先頭を使う
    return {resolved: check_unidock2()[0].version}


def main(argv: Sequence[str] | None = None, *, stdout: IO[str] | None = None) -> int:
    """入口。終了コードを返す（console_scripts が ``sys.exit`` に渡す）。"""
    out = stdout if stdout is not None else sys.stdout
    parser = build_parser()
    args = parser.parse_args(argv)

    # LightGBM が OpenMP の既定（全コア）で桁違いに遅くなるのを避ける。
    # モデルのパラメータは触らない（ankyra.threads の docstring に実測値がある）。
    # LightGBM を import する前に設定する必要があるので、ここで行う。
    configured_threads = configure_thread_limits()

    handler: Callable[[argparse.Namespace, IO[str]], ExitCode] | None = getattr(
        args, "handler", None
    )
    if handler is None:
        parser.print_help(sys.stderr)
        return int(ExitCode.USAGE)

    started_at = utc_now()
    args.output_stack = ExitStack()
    try:
        # 設定ファイルを**入力の検証より前に**合成する（docs/cli.md §2）。
        # 既定値 → ファイル → 明示したコマンドライン引数、の順。
        applied = apply_config_file(args, argv=argv)
        configure_logging(
            log_format=getattr(args, "log_format", None) or "text",
            level=logging.DEBUG if getattr(args, "debug", False) else logging.INFO,
            quiet=bool(getattr(args, "json_output", False)),
        )
        if applied:
            get_logger().debug(
                "設定ファイルから %d 項目を使った: %s",
                len(applied),
                ", ".join(applied),
                extra={"config": str(args.config), "applied": applied},
            )
        if configured_threads is not None:
            get_logger().debug(
                "%s を %d に設定した",
                OMP_THREADS_VAR,
                configured_threads,
                extra={"omp_num_threads": configured_threads},
            )
        require_values(args)
        from ankyra.config import validate_seed

        validate_seed(getattr(args, "seed", None))
        code = int(handler(args, out))
        write_run_manifest(
            args,
            directory=getattr(args, "resolved_output_dir", None),
            started_at=started_at,
            exit_code=code,
            argv=argv,
        )
        return code
    except AnkyraError as error:
        emit_error(error)
        # 再開の照合失敗や不正な入力では既存の出力先に触れない。
        if error.exit_code != ExitCode.USAGE:
            write_run_manifest(
                args,
                directory=getattr(args, "resolved_output_dir", None),
                started_at=started_at,
                exit_code=int(error.exit_code),
                argv=argv,
                failed=True,
            )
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
    finally:
        args.output_stack.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
