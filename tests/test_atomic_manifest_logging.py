"""壊れない書き込み、実行マニフェスト、ログ形式の単体テスト（PLAN.md 6.2、段階1）。"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from ankyra.io.atomic import atomic_write, atomic_write_bytes
from ankyra.logging_setup import configure_logging, get_logger
from ankyra.manifest import (
    MANIFEST_FILENAME,
    file_digest,
    start_manifest,
    write_manifest,
)

# --------------------------------------------------------------------------
# 原子的な書き込み
# --------------------------------------------------------------------------


def test_atomic_write_creates_file(tmp_path: Path) -> None:
    path = tmp_path / "out" / "a.txt"
    with atomic_write(path) as handle:
        handle.write("hello")
    assert path.read_text(encoding="utf-8") == "hello"


def test_atomic_write_replaces_existing(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("old", encoding="utf-8")
    with atomic_write(path) as handle:
        handle.write("new")
    assert path.read_text(encoding="utf-8") == "new"


def test_failure_leaves_original_intact_and_no_temp_file(tmp_path: Path) -> None:
    """途中で落ちても出力が壊れないこと。一時ファイルも残さないこと。"""
    path = tmp_path / "a.txt"
    path.write_text("original", encoding="utf-8")
    with pytest.raises(RuntimeError), atomic_write(path) as handle:
        handle.write("partial")
        raise RuntimeError("途中で失敗")
    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [path], "一時ファイルが残っていない"


def test_temp_file_is_in_the_same_directory(tmp_path: Path) -> None:
    """別のファイルシステムに作ると os.replace が原子的でなくなる。"""
    path = tmp_path / "a.txt"
    seen: list[Path] = []
    with atomic_write(path) as handle:
        handle.write("x")
        seen = [entry.parent for entry in tmp_path.iterdir()]
    assert seen == [tmp_path]


def test_atomic_write_bytes(tmp_path: Path) -> None:
    path = tmp_path / "a.bin"
    atomic_write_bytes(path, b"\x00\x01\x02")
    assert path.read_bytes() == b"\x00\x01\x02"


def test_output_is_readable_by_others(tmp_path: Path) -> None:
    """tempfile は 0600 で作るので、そのままだと出力が他の利用者から読めない。

    Docker で /work をマウントして結果を受け取る使い方で困るため、
    差し替える前に通常のファイル権限に直している。
    """
    import stat

    text_path = tmp_path / "a.txt"
    with atomic_write(text_path) as handle:
        handle.write("x")
    bytes_path = tmp_path / "a.bin"
    atomic_write_bytes(bytes_path, b"x")

    for path in (text_path, bytes_path):
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode & stat.S_IRGRP or mode & stat.S_IROTH, f"{path} が 0{mode:o} で作られた"


def test_existing_permissions_are_preserved(tmp_path: Path) -> None:
    """上書きで権限が変わらないこと。"""
    import stat

    path = tmp_path / "a.txt"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o640)
    with atomic_write(path) as handle:
        handle.write("new")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


# --------------------------------------------------------------------------
# 実行マニフェスト
# --------------------------------------------------------------------------
def test_file_digest(tmp_path: Path) -> None:
    path = tmp_path / "in.csv"
    path.write_bytes(b"abc")
    record = file_digest(path)
    assert record.size_bytes == 3
    # sha256("abc")
    assert record.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert record.resolved_path == str(path.resolve())


def test_manifest_records_what_is_needed_to_reproduce(tmp_path: Path) -> None:
    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\nC1,CCO\n", encoding="utf-8")

    manifest = start_manifest(
        command=["ankyra", "dock", "--engine", "vina"],
        settings={"engine": "vina", "resultpath": str(tmp_path)},
        seed=1234,
        inputs=[library],
        engines={"vina": "1.2.7", "unidock2": None},
        gpus=[{"index": 0, "name": "test gpu"}],
    )
    manifest.exit_code = 0
    path = write_manifest(tmp_path, manifest)

    assert path.name == MANIFEST_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["seed"] == 1234
    assert payload["engines"]["vina"] == "1.2.7"
    assert payload["settings"]["engine"] == "vina"
    assert payload["inputs"][0]["sha256"]
    assert payload["started_at"].endswith("+00:00"), "時刻は UTC で記録する"
    assert payload["host"]["hostname"]
    assert payload["gpus"][0]["name"] == "test gpu"
    assert payload["program_version"]


def test_manifest_skips_missing_input_files(tmp_path: Path) -> None:
    manifest = start_manifest(command=["ankyra"], settings={}, inputs=[tmp_path / "absent.csv"])
    assert manifest.inputs == []


def test_manifest_is_written_atomically(tmp_path: Path) -> None:
    manifest = start_manifest(command=["ankyra"], settings={})
    write_manifest(tmp_path, manifest)
    write_manifest(tmp_path, manifest)
    assert [p.name for p in tmp_path.iterdir()] == [MANIFEST_FILENAME]


# --------------------------------------------------------------------------
# ログ
# --------------------------------------------------------------------------
def test_text_logs_go_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    """進捗・ログ・警告は標準エラー出力へ。標準出力は結果だけ。"""
    configure_logging(log_format="text")
    get_logger().info("進行中")
    captured = capsys.readouterr()
    assert "進行中" in captured.err
    assert captured.out == ""


def test_json_lines_format(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(log_format="json")
    get_logger("engine").warning("配位子が失敗した", extra={"ligand_id": "C7"})
    lines = [ln for ln in capsys.readouterr().err.strip().splitlines() if ln.strip()]
    assert len(lines) == 1, "1行1件"
    record = json.loads(lines[0])
    assert record["level"] == "WARNING"
    assert record["message"] == "配位子が失敗した"
    assert record["ligand_id"] == "C7", "extra の追加情報が JSON のキーになる"
    assert record["logger"] == "ankyra.engine"
    assert record["time"]


def test_quiet_suppresses_info_but_keeps_warnings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--json のときは進捗表示を出さない。警告は出す。"""
    configure_logging(log_format="text", quiet=True)
    logger = get_logger()
    logger.info("これは出さない")
    logger.warning("これは出す")
    err = capsys.readouterr().err
    assert "これは出さない" not in err
    assert "これは出す" in err


def test_logfile_is_written(tmp_path: Path) -> None:
    logfile = tmp_path / "activelearning.log"
    configure_logging(log_format="json", logfile=logfile)
    get_logger().info("サイクル 1 開始")
    for handler in get_logger().handlers:
        handler.flush()
    assert "サイクル 1 開始" in logfile.read_text(encoding="utf-8")


def test_repeated_configuration_does_not_duplicate_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(log_format="text")
    configure_logging(log_format="text")
    get_logger().warning("1回だけ")
    assert capsys.readouterr().err.count("1回だけ") == 1


def test_logger_does_not_propagate_to_root(capsys: pytest.CaptureFixture[str]) -> None:
    """他のライブラリのログ設定に巻き込まれない。"""
    configure_logging(log_format="text")
    assert get_logger().propagate is False


@pytest.fixture(autouse=True)
def _reset_logging() -> object:
    """テストごとにロガーを元に戻す。"""
    yield None
    logger = get_logger()
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)
