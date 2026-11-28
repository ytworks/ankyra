"""化合物リストCSVの読み込みの単体テスト（PLAN.md 3.1、段階1）。"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ankyra.errors import ErrorCode, InputError
from ankyra.io.library import DOCKING_COLUMN, LIBNAME_COLUMN, read_library


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_read_basic(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "ID,SMILES\nC1,CCO\nC2,c1ccccc1\n")
    library = read_library(path)
    assert len(library) == 2
    assert library.ids == ["C1", "C2"]
    assert library.smiles == ["CCO", "c1ccccc1"]


def test_row_order_is_preserved(tmp_path: Path) -> None:
    """行の順番が意味を持つ（PLAN.md 3.3.1 は行の順番で乱数を割り当てる）。"""
    path = write(tmp_path / "lib.csv", "ID,SMILES\nZ,CCC\nA,CC\nM,C\n")
    library = read_library(path)
    assert library.ids == ["Z", "A", "M"], "CSV に書かれた順のまま"


def test_ids_are_not_mangled_by_type_inference(tmp_path: Path) -> None:
    """ID は結果を対応付ける鍵なので、字面をそのまま保つ。

    pandas に型を推論させると ``007`` が ``7``、``1e5`` が ``100000.0``、
    ``NA`` が欠損値になる。どれも結果の対応付けを壊す。
    """
    path = write(
        tmp_path / "lib.csv",
        "ID,SMILES\n007,CCO\n1e5,CC\nNA,C\nTRUE,CCCC\n0x10,CCCCC\n03.10,CCCCCC\n",
    )
    library = read_library(path)
    assert library.ids == ["007", "1e5", "NA", "TRUE", "0x10", "03.10"]


def test_custom_idcol(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "compound_id,SMILES\nX1,CCO\n")
    library = read_library(path, idcol="compound_id")
    assert library.ids == ["X1"]


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError) as caught:
        read_library(tmp_path / "absent.csv")
    assert caught.value.code == ErrorCode.INPUT_NOT_FOUND


def test_missing_smiles_column(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "ID,smiles\nC1,CCO\n")
    with pytest.raises(InputError) as caught:
        read_library(path)
    assert caught.value.code == ErrorCode.INVALID_LIBRARY_CSV
    assert "SMILES" in caught.value.message


def test_missing_id_column_mentions_idcol_option(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "name,SMILES\nC1,CCO\n")
    with pytest.raises(InputError) as caught:
        read_library(path)
    assert "--idcol" in caught.value.hint


def test_blank_smiles_is_an_error_with_row_number(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "ID,SMILES\nC1,CCO\nC2,\nC3,CC\n")
    with pytest.raises(InputError) as caught:
        read_library(path)
    assert caught.value.code == ErrorCode.INVALID_LIBRARY_CSV
    assert "3" in caught.value.message, "ヘッダを1行目として数えた行番号を出す"


def test_blank_id_is_an_error(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "ID,SMILES\n,CCO\n")
    with pytest.raises(InputError):
        read_library(path)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    """黙って1件目を選ぶと、利用者が気づかないまま別の化合物の結果を見ることになる。"""
    path = write(tmp_path / "lib.csv", "ID,SMILES\nC1,CCO\nC2,CC\nC1,CCC\n")
    with pytest.raises(InputError) as caught:
        read_library(path)
    assert caught.value.code == ErrorCode.INVALID_LIBRARY_CSV
    assert "C1" in caught.value.message
    assert caught.value.details["duplicated"] == ["C1"]


def test_invalid_smiles_is_not_rejected_here(tmp_path: Path) -> None:
    """SMILES として解釈できない字面はここでは落とさない。

    それは PLAN.md 3.3.4 のエラー化合物の除去が理由つきで扱う。
    読み込みの段階で落とすと、除去件数のログと整合しなくなる。
    """
    path = write(tmp_path / "lib.csv", "ID,SMILES\nC1,not-a-smiles((((\n")
    library = read_library(path)
    assert library.smiles == ["not-a-smiles(((("]


def test_empty_file(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "")
    with pytest.raises(InputError) as caught:
        read_library(path)
    assert caught.value.code == ErrorCode.INVALID_LIBRARY_CSV


def test_header_only_is_accepted(tmp_path: Path) -> None:
    """化合物0件は構造的には正しい。件数の判断は呼び出し側に任せる。"""
    path = write(tmp_path / "lib.csv", "ID,SMILES\n")
    assert len(read_library(path)) == 0


def test_bom_is_handled(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "﻿ID,SMILES\nC1,CCO\n")
    assert read_library(path).ids == ["C1"]


# --------------------------------------------------------------------------
# 任意の列（再開用リストの Docking / Libname）
# --------------------------------------------------------------------------
def test_optional_columns_absent(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", "ID,SMILES\nC1,CCO\n")
    library = read_library(path)
    assert library.optional_floats(DOCKING_COLUMN) is None
    assert library.optional_strings(LIBNAME_COLUMN) is None


def test_optional_docking_column(tmp_path: Path) -> None:
    path = write(
        tmp_path / "lib.csv",
        f"ID,SMILES,{DOCKING_COLUMN},{LIBNAME_COLUMN}\nC1,CCO,-7.5,libA\nC2,CC,-8,libB\n",
    )
    library = read_library(path)
    assert library.optional_floats(DOCKING_COLUMN) == [-7.5, -8.0]
    assert library.optional_strings(LIBNAME_COLUMN) == ["libA", "libB"]


def test_blank_docking_becomes_nan(tmp_path: Path) -> None:
    """空欄は NaN。PLAN.md 3.3.8 は Docking が NaN の化合物を集計から除く。"""
    path = write(tmp_path / "lib.csv", f"ID,SMILES,{DOCKING_COLUMN}\nC1,CCO,\nC2,CC,-8\n")
    values = read_library(path).optional_floats(DOCKING_COLUMN)
    assert values is not None
    assert math.isnan(values[0])
    assert values[1] == -8.0


def test_non_numeric_docking_is_an_error(tmp_path: Path) -> None:
    path = write(tmp_path / "lib.csv", f"ID,SMILES,{DOCKING_COLUMN}\nC1,CCO,good\n")
    library = read_library(path)
    with pytest.raises(InputError) as caught:
        library.optional_floats(DOCKING_COLUMN)
    assert caught.value.code == ErrorCode.INVALID_LIBRARY_CSV
    assert DOCKING_COLUMN in caught.value.message


def test_many_bad_rows_are_summarised(tmp_path: Path) -> None:
    """巨大なリストでエラーメッセージを溢れさせない。"""
    rows = "\n".join(f"C{i},CCO," for i in range(40))
    path = write(tmp_path / "lib.csv", f"ID,SMILES,{DOCKING_COLUMN}\n{rows}\n")
    library = read_library(path)
    # 空欄は NaN なのでエラーにならない。数値でない値を40行入れた場合を見る
    rows_bad = "\n".join(f"D{i},CCO,bad" for i in range(40))
    path2 = write(tmp_path / "lib2.csv", f"ID,SMILES,{DOCKING_COLUMN}\n{rows_bad}\n")
    assert len(library) == 40
    with pytest.raises(InputError) as caught:
        read_library(path2).optional_floats(DOCKING_COLUMN)
    assert "ほか計 40 行" in caught.value.message
    assert len(caught.value.details["rows"]) == 10
