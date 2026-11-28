"""ボックスの解釈の単体テスト（PLAN.md 段階1の受け入れ条件）。

「ボックスの直接指定とボックスファイルの両方が解釈できる」ことを検査する。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ankyra.errors import ErrorCode, ExitCode, InputError, UsageError
from ankyra.io.box import BOX_FILE_COLUMNS, Box, read_box_file, resolve_box, write_box_file


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Box そのもの
# --------------------------------------------------------------------------
def test_corners_and_volume() -> None:
    box = Box(center=(1.0, 2.0, 3.0), size=(10.0, 20.0, 30.0))
    assert box.min_corner == (-4.0, -8.0, -12.0)
    assert box.max_corner == (6.0, 12.0, 18.0)
    assert box.volume == pytest.approx(6000.0)


def test_contains() -> None:
    box = Box(center=(0.0, 0.0, 0.0), size=(10.0, 10.0, 10.0))
    assert box.contains((0.0, 0.0, 0.0))
    assert box.contains((5.0, 5.0, 5.0)), "境界上は内側として扱う"
    assert not box.contains((5.001, 0.0, 0.0))
    assert box.contains((5.5, 0.0, 0.0), margin=1.0), "margin で箱を広げられる"


def test_contains_rejects_bad_point() -> None:
    box = Box(center=(0.0, 0.0, 0.0), size=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="3個"):
        box.contains((0.0, 0.0))


@pytest.mark.parametrize("size", [(0.0, 10.0, 10.0), (10.0, -1.0, 10.0), (10.0, 10.0, 0.0)])
def test_non_positive_size_is_rejected(size: tuple[float, float, float]) -> None:
    with pytest.raises(InputError) as caught:
        Box(center=(0.0, 0.0, 0.0), size=size)
    assert caught.value.code == ErrorCode.INVALID_BOX_FILE
    assert caught.value.hint


def test_non_finite_is_rejected() -> None:
    with pytest.raises(InputError):
        Box(center=(float("nan"), 0.0, 0.0), size=(1.0, 1.0, 1.0))
    with pytest.raises(InputError):
        Box(center=(0.0, 0.0, 0.0), size=(float("inf"), 1.0, 1.0))


def test_to_dict_is_json_friendly() -> None:
    box = Box(center=(1.0, 2.0, 3.0), size=(4.0, 5.0, 6.0))
    assert box.to_dict() == {"center": [1.0, 2.0, 3.0], "size": [4.0, 5.0, 6.0]}


# --------------------------------------------------------------------------
# ボックスファイルの読み込み
# --------------------------------------------------------------------------
def test_read_box_file(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n1.5,-2.5,3.0,20,22,24\n")
    box = read_box_file(path)
    assert box.center == (1.5, -2.5, 3.0)
    assert box.size == (20.0, 22.0, 24.0)


def test_read_tolerates_bom_case_whitespace_and_extra_columns(tmp_path: Path) -> None:
    """読み込みは寛容にする: BOM、列名の大小、前後の空白、余分な列、空行を許す。"""
    path = write(
        tmp_path / "box.csv",
        "﻿ x , y , z , dx , dy , dz , note \n\n 1 , 2 , 3 , 10 , 10 , 10 , memo \n\n",
    )
    box = read_box_file(path)
    assert box.center == (1.0, 2.0, 3.0)
    assert box.size == (10.0, 10.0, 10.0)


def test_read_accepts_reordered_columns(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "DZ,DY,DX,Z,Y,X\n30,20,10,3,2,1\n")
    box = read_box_file(path)
    assert box.center == (1.0, 2.0, 3.0)
    assert box.size == (10.0, 20.0, 30.0)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError) as caught:
        read_box_file(tmp_path / "absent.csv")
    assert caught.value.code == ErrorCode.INPUT_NOT_FOUND
    assert caught.value.exit_code is ExitCode.USAGE


def test_missing_column(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY\n1,2,3,10,10\n")
    with pytest.raises(InputError) as caught:
        read_box_file(path)
    assert caught.value.code == ErrorCode.INVALID_BOX_FILE
    assert "DZ" in caught.value.message


def test_multiple_data_rows_is_an_error(tmp_path: Path) -> None:
    """黙って1行目を選ぶと、利用者が気づかないまま別の箱で計算してしまう。"""
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n1,2,3,10,10,10\n4,5,6,20,20,20\n")
    with pytest.raises(InputError) as caught:
        read_box_file(path)
    assert caught.value.code == ErrorCode.INVALID_BOX_FILE
    assert "2 行" in caught.value.message


def test_header_only(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n")
    with pytest.raises(InputError):
        read_box_file(path)


def test_non_numeric_value(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n1,2,three,10,10,10\n")
    with pytest.raises(InputError) as caught:
        read_box_file(path)
    assert "Z" in caught.value.message


def test_short_data_row(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n1,2,3\n")
    with pytest.raises(InputError):
        read_box_file(path)


def test_zero_size_in_file_is_rejected(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n1,2,3,0,10,10\n")
    with pytest.raises(InputError):
        read_box_file(path)


# --------------------------------------------------------------------------
# 書き出しと往復
# --------------------------------------------------------------------------
def test_write_header_is_fixed(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    write_box_file(path, Box(center=(1.0, 2.0, 3.0), size=(10.0, 11.0, 12.0)))
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == ",".join(BOX_FILE_COLUMNS) == "X,Y,Z,DX,DY,DZ"


def test_round_trip(tmp_path: Path) -> None:
    original = Box(center=(-1.25, 0.5, 99.125), size=(18.0, 20.0, 22.5))
    path = tmp_path / "out.csv"
    write_box_file(path, original)
    assert read_box_file(path) == original


# --------------------------------------------------------------------------
# resolve_box: 引数からの解決
# --------------------------------------------------------------------------
def test_resolve_from_direct_values() -> None:
    box = resolve_box(center=[1, 2, 3], size=[10, 10, 10], boxfile=None)
    assert box == Box(center=(1.0, 2.0, 3.0), size=(10.0, 10.0, 10.0))


def test_resolve_from_boxfile(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n7,8,9,15,15,15\n")
    box = resolve_box(center=None, size=None, boxfile=path)
    assert box == Box(center=(7.0, 8.0, 9.0), size=(15.0, 15.0, 15.0))


def test_both_sources_is_a_usage_error(tmp_path: Path) -> None:
    """どちらを優先するかを黙って決めると、意図と違う箱で計算が走る。"""
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n7,8,9,15,15,15\n")
    with pytest.raises(UsageError) as caught:
        resolve_box(center=[1, 2, 3], size=[10, 10, 10], boxfile=path)
    assert caught.value.code == ErrorCode.CONFLICTING_ARGUMENTS
    assert caught.value.exit_code is ExitCode.USAGE


def test_boxfile_with_only_size_is_also_conflict(tmp_path: Path) -> None:
    path = write(tmp_path / "box.csv", "X,Y,Z,DX,DY,DZ\n7,8,9,15,15,15\n")
    with pytest.raises(UsageError) as caught:
        resolve_box(center=None, size=[10, 10, 10], boxfile=path)
    assert caught.value.code == ErrorCode.CONFLICTING_ARGUMENTS


@pytest.mark.parametrize(
    ("center", "size"),
    [(None, [10, 10, 10]), ([1, 2, 3], None), (None, None)],
)
def test_incomplete_direct_specification(
    center: list[float] | None, size: list[float] | None
) -> None:
    """サイズに既定値は与えない。箱は計算結果を根本から変えるので常に明示させる。"""
    with pytest.raises(UsageError) as caught:
        resolve_box(center=center, size=size, boxfile=None)
    assert caught.value.code == ErrorCode.MISSING_ARGUMENT


@pytest.mark.parametrize("values", [[1, 2], [1, 2, 3, 4]])
def test_wrong_number_of_values(values: list[float]) -> None:
    with pytest.raises(UsageError) as caught:
        resolve_box(center=values, size=[10, 10, 10], boxfile=None)
    assert caught.value.code == ErrorCode.INVALID_ARGUMENT
