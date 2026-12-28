"""前処理キャッシュの単体テスト（PLAN.md 段階2）。"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import pytest

from ankyra.errors import EnvironmentNotReady, ExitCode
from ankyra.prep.cache import (
    CACHE_DIR_VAR,
    PrepCache,
    cache_key,
    cache_root,
    file_sha256,
)


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# 置き場所
# --------------------------------------------------------------------------
def test_env_var_overrides_location(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CACHE_DIR_VAR, str(tmp_path / "custom"))
    assert cache_root() == tmp_path / "custom"


def test_xdg_cache_home_is_respected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CACHE_DIR_VAR, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_root() == tmp_path / "xdg" / "ankyra"


def test_default_location(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CACHE_DIR_VAR, raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert cache_root() == Path.home() / ".cache" / "ankyra"


# --------------------------------------------------------------------------
# 鍵
# --------------------------------------------------------------------------
def test_key_depends_on_content_not_on_path(tmp_path: Path) -> None:
    """同じ内容なら別のパスに置かれていても同じ鍵になる。"""
    a = write(tmp_path / "a.pdb", "ATOM      1  N   ALA A   1\n")
    b = write(tmp_path / "subdir_b.pdb", "ATOM      1  N   ALA A   1\n")
    assert cache_key(inputs=[a], settings={}) == cache_key(inputs=[b], settings={})


def test_key_changes_with_content(tmp_path: Path) -> None:
    a = write(tmp_path / "a.pdb", "ATOM      1  N   ALA A   1\n")
    b = write(tmp_path / "b.pdb", "ATOM      1  N   ALA A   2\n")
    assert cache_key(inputs=[a], settings={}) != cache_key(inputs=[b], settings={})


def test_key_changes_with_settings(tmp_path: Path) -> None:
    """変換に効く設定が違えば別物として扱う。"""
    a = write(tmp_path / "a.pdb", "x\n")
    assert cache_key(inputs=[a], settings={"ph": 7.4}) != cache_key(
        inputs=[a], settings={"ph": 6.0}
    )


def test_key_is_insensitive_to_settings_order(tmp_path: Path) -> None:
    a = write(tmp_path / "a.pdb", "x\n")
    first = cache_key(inputs=[a], settings={"b": 2, "a": 1})
    second = cache_key(inputs=[a], settings={"a": 1, "b": 2})
    assert first == second


def test_key_is_stable_across_calls(tmp_path: Path) -> None:
    a = write(tmp_path / "a.pdb", "x\n")
    assert cache_key(inputs=[a], settings={"k": 1}) == cache_key(inputs=[a], settings={"k": 1})


def test_file_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert file_sha256(path) == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


# --------------------------------------------------------------------------
# 入れる・取り出す
# --------------------------------------------------------------------------
def test_store_and_reuse(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path / "cache")
    source = write(tmp_path / "receptor.pdb", "ATOM\n")
    produced = write(tmp_path / "receptor.dms", "DMS の中身\n")

    entry = cache.entry(inputs=[source], settings={"format": "dms"})
    assert not entry.has("receptor.dms"), "最初は無い"

    cache.prepare_directory(entry, meta={"source": str(source)})
    cache.store(entry, "receptor.dms", produced)

    # 同じ入力・同じ設定なら、2回目は同じ場所を指して既にある
    again = cache.entry(inputs=[source], settings={"format": "dms"})
    assert again.key == entry.key
    assert again.has("receptor.dms")
    assert again.path("receptor.dms").read_text(encoding="utf-8") == "DMS の中身\n"


def test_meta_records_what_it_was_made_from(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path / "cache")
    source = write(tmp_path / "receptor.pdb", "ATOM\n")
    entry = cache.entry(inputs=[source], settings={"format": "dms"})
    cache.prepare_directory(entry, meta={"source": str(source), "engine_version": "unidock2 0.6.3"})
    meta = json.loads(entry.path("meta.json").read_text(encoding="utf-8"))
    assert meta["key"] == entry.key
    assert meta["engine_version"] == "unidock2 0.6.3"


def test_different_settings_get_separate_entries(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path / "cache")
    source = write(tmp_path / "receptor.pdb", "ATOM\n")
    first = cache.entry(inputs=[source], settings={"format": "dms"})
    second = cache.entry(inputs=[source], settings={"format": "pdbqt"})
    assert first.directory != second.directory


def test_store_leaves_no_partial_file(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path / "cache")
    source = write(tmp_path / "r.pdb", "ATOM\n")
    produced = write(tmp_path / "r.dms", "x\n")
    entry = cache.entry(inputs=[source], settings={})
    cache.store(entry, "r.dms", produced)
    names = sorted(p.name for p in entry.directory.iterdir())
    assert names == ["r.dms"], f"中途半端なファイルが残っている: {names}"


def test_concurrent_store_uses_distinct_temps_without_changing_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同じ鍵への保存が置換直前に重なっても、どちらか一方の完全な内容が残る。"""
    cache = PrepCache(tmp_path / "cache")
    entry = cache.entry(inputs=[write(tmp_path / "r.pdb", "ATOM\n")], settings={})
    sources = [write(tmp_path / f"{letter}.dms", letter * 8192) for letter in "AB"]
    target = entry.path("r.dms")
    barrier = Barrier(2, timeout=10)
    temps: list[Path] = []
    replace = os.replace

    def synchronized_replace(source: Path, destination: Path) -> None:
        assert destination == target
        temps.append(source)
        barrier.wait()
        replace(source, destination)

    umask = Mock(side_effect=AssertionError("プロセス全体の umask を変更してはいけない"))
    monkeypatch.setattr(os, "umask", umask)
    monkeypatch.setattr(os, "replace", synchronized_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(cache.store, entry, "r.dms", source) for source in sources]
        assert [future.result() for future in futures] == [target, target]

    umask.assert_not_called()
    assert len(set(temps)) == 2
    assert target.read_bytes() in {source.read_bytes() for source in sources}
    assert list(entry.directory.iterdir()) == [target]


def test_clear_and_size(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path / "cache")
    source = write(tmp_path / "r.pdb", "ATOM\n")
    produced = write(tmp_path / "r.dms", "0123456789\n")
    entry = cache.entry(inputs=[source], settings={})
    cache.prepare_directory(entry, meta={})
    cache.store(entry, "r.dms", produced)

    assert cache.size_bytes() > 0
    assert cache.clear() == 1
    assert cache.size_bytes() == 0
    assert cache.clear() == 0, "空のキャッシュを消しても失敗しない"


def test_clear_on_missing_root(tmp_path: Path) -> None:
    assert PrepCache(tmp_path / "absent").clear() == 0
    assert PrepCache(tmp_path / "absent").size_bytes() == 0


def test_unwritable_cache_dir_says_what_to_do(tmp_path: Path) -> None:
    """書けない置き場所は終了コード4と、環境変数の名前つきの助言で説明する。

    Docker で `/work` が別の利用者のものだと実際に起きる。素の PermissionError が
    「予期しないエラー」として出ると、次に何をすればいいか分からない。
    """
    readonly = tmp_path / "readonly"
    readonly.mkdir()
    readonly.chmod(0o500)
    try:
        cache = PrepCache(readonly / "cache")
        entry = cache.entry(inputs=[write(tmp_path / "r.pdb", "ATOM\n")], settings={})
        with pytest.raises(EnvironmentNotReady) as caught:
            cache.prepare_directory(entry, meta={})
    finally:
        readonly.chmod(0o700)

    assert caught.value.exit_code == ExitCode.ENVIRONMENT
    assert CACHE_DIR_VAR in caught.value.hint, "どの環境変数を直せばいいかを言う"
