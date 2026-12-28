"""受容体の前処理の単体テスト（PLAN.md 段階2）。

実際のバイナリが無い環境では自動で飛ばす（指示書9章）。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ankyra.errors import EnvironmentNotReady, ErrorCode, InputError
from ankyra.prep.cache import PrepCache
from ankyra.prep.receptor import DEFAULT_TIMEOUT_S, prepare_receptor

FIXTURES = Path(__file__).parent / "fixtures"
RECEPTOR = FIXTURES / "receptor.pdb"

has_meeko = shutil.which("mk_prepare_receptor.py") is not None
has_obabel = shutil.which("obabel") is not None
has_unidock2 = shutil.which("unidock2") is not None


def test_timeout_default_is_at_least_one_hour() -> None:
    """判断14: 外部コマンドのタイムアウトは1時間以上。短いと正常な計算を殺す。"""
    assert DEFAULT_TIMEOUT_S >= 3600.0


def test_missing_input(tmp_path: Path) -> None:
    with pytest.raises(InputError) as caught:
        prepare_receptor(tmp_path / "absent.pdb", fmt="pdbqt")
    assert caught.value.code == ErrorCode.INPUT_NOT_FOUND


def test_fixture_exists() -> None:
    assert RECEPTOR.is_file()
    assert RECEPTOR.stat().st_size < 100_000, "試験データは数十キロバイトに収める"


# --------------------------------------------------------------------------
# 既に目的の形式なら素通し
# --------------------------------------------------------------------------
def test_passthrough_pdbqt(tmp_path: Path) -> None:
    path = tmp_path / "already.pdbqt"
    path.write_text("ATOM\n", encoding="utf-8")
    result = prepare_receptor(path, fmt="pdbqt")
    assert result.tool == "passthrough"
    assert result.path == path.resolve()
    assert result.from_cache is False


def test_passthrough_dms(tmp_path: Path) -> None:
    """DMS は「準備済み」として扱われる（docs/engines.md §2.7）。"""
    path = tmp_path / "already.dms"
    path.write_text("dms\n", encoding="utf-8")
    assert prepare_receptor(path, fmt="dms").tool == "passthrough"


def test_passthrough_is_case_insensitive(tmp_path: Path) -> None:
    path = tmp_path / "already.PDBQT"
    path.write_text("ATOM\n", encoding="utf-8")
    assert prepare_receptor(path, fmt="pdbqt").tool == "passthrough"


# --------------------------------------------------------------------------
# 道具が無いとき
# --------------------------------------------------------------------------
def test_no_pdbqt_tool_is_an_environment_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(EnvironmentNotReady) as caught:
        prepare_receptor(RECEPTOR, fmt="pdbqt", cache=PrepCache(tmp_path / "c"))
    assert caught.value.code == ErrorCode.DEPENDENCY_NOT_FOUND
    assert "meeko" in caught.value.hint


def test_no_unidock2_is_an_environment_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(EnvironmentNotReady) as caught:
        prepare_receptor(RECEPTOR, fmt="dms", cache=PrepCache(tmp_path / "c"))
    assert caught.value.code == ErrorCode.ENGINE_NOT_FOUND
    assert caught.value.exit_code == 4


def test_receptor_cache_distinguishes_tool_and_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """実行ファイルのパスが同じでも、変換ツール名か版が変われば再生成する。"""
    from ankyra.prep import receptor

    cache = PrepCache(tmp_path / "cache")
    conversions = 0

    def run_tool(command: list[str], *, cwd: Path, **_: object) -> str:
        nonlocal conversions
        conversions += 1
        assert command[0] == "/bin/converter"
        (cwd / "receptor.pdbqt").write_text(str(conversions), encoding="utf-8")
        return ""

    def convert(tool: str, version: str) -> Path:
        monkeypatch.setattr(receptor, "receptor_tool", lambda fmt: (tool, "/bin/converter"))
        monkeypatch.setattr(receptor, "_tool_version", lambda name, path: version)
        first = prepare_receptor(RECEPTOR, fmt="pdbqt", cache=cache)
        assert not first.from_cache
        assert first.tool == tool
        second = prepare_receptor(RECEPTOR, fmt="pdbqt", cache=cache)
        assert second.from_cache
        assert second.path == first.path
        return first.path

    monkeypatch.setattr(receptor, "_run_tool", run_tool)
    paths = [convert("meeko", "1"), convert("meeko", "2"), convert("openbabel", "2")]
    assert conversions == 3
    assert [path.read_text(encoding="utf-8") for path in paths] == ["1", "2", "3"]


# --------------------------------------------------------------------------
# 実際の変換（道具がある環境でのみ）
# --------------------------------------------------------------------------
@pytest.mark.skipif(not (has_meeko or has_obabel), reason="PDBQT 化の道具が無い")
def test_pdbqt_conversion_and_cache(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path / "cache")

    first = prepare_receptor(RECEPTOR, fmt="pdbqt", cache=cache)
    assert first.format == "pdbqt"
    assert first.from_cache is False
    assert first.tool in {"meeko", "openbabel"}
    assert first.path.is_file()
    assert first.path.stat().st_size > 0

    second = prepare_receptor(RECEPTOR, fmt="pdbqt", cache=cache)
    assert second.from_cache is True, "2回目はキャッシュから返る"
    assert second.tool == "cache"
    assert second.path == first.path


@pytest.mark.skipif(not (has_meeko or has_obabel), reason="PDBQT 化の道具が無い")
def test_pdbqt_content_looks_like_pdbqt(tmp_path: Path) -> None:
    result = prepare_receptor(RECEPTOR, fmt="pdbqt", cache=PrepCache(tmp_path / "cache"))
    text = result.path.read_text(encoding="utf-8")
    assert text.startswith("ATOM"), "PDBQT は ATOM 行から始まる"
    # PDBQT は末尾に部分電荷と原子型を持つ
    first_line = text.splitlines()[0]
    assert len(first_line) > 70, f"部分電荷と原子型が無い: {first_line!r}"


@pytest.mark.skipif(not (has_meeko or has_obabel), reason="PDBQT 化の道具が無い")
def test_force_bypasses_the_cache(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path / "cache")
    prepare_receptor(RECEPTOR, fmt="pdbqt", cache=cache)
    forced = prepare_receptor(RECEPTOR, fmt="pdbqt", cache=cache, force=True)
    assert forced.from_cache is False
    assert forced.tool in {"meeko", "openbabel"}


@pytest.mark.skipif(not (has_meeko or has_obabel), reason="PDBQT 化の道具が無い")
def test_works_without_a_cache(tmp_path: Path) -> None:
    """キャッシュを渡さなくても動く（入力の隣に置く）。"""
    source = tmp_path / "receptor.pdb"
    shutil.copyfile(RECEPTOR, source)
    result = prepare_receptor(source, fmt="pdbqt")
    assert result.path.is_file()
    assert result.path.parent == tmp_path


@pytest.mark.skipif(not has_unidock2, reason="unidock2 が PATH に無い")
def test_dms_conversion_and_cache(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path / "cache")
    first = prepare_receptor(RECEPTOR, fmt="dms", cache=cache)
    assert first.format == "dms"
    assert first.tool == "unidock2"
    assert first.path.is_file()
    assert prepare_receptor(RECEPTOR, fmt="dms", cache=cache).from_cache is True
