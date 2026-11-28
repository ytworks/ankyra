"""化合物リストCSVの読み書き（PLAN.md 3.1）。

入力は CSV で、``SMILES`` 列と ID 列（列名は ``--idcol``、既定 ``ID``）を持つ。

**すべての列を文字列として読む。** pandas に型を推論させると ID が壊れる
（``007`` が ``7`` になる、``1e5`` が ``100000.0`` になる、``NA`` が欠損値になる）。
ID はドッキング結果を化合物に対応付ける鍵なので、入力の字面をそのまま保つ。

**行の順番を保つ。** 能動学習の初期値は「化合物リストの行数ぶんの乱数を一度に生成し、
行の順番で割り当てる」と決まっており（PLAN.md 3.3.1）、CSV の索引列ではなく
行の順番が意味を持つ。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from ankyra.errors import ErrorCode, InputError

#: SMILES の列名。固定（PLAN.md 3.1）。
SMILES_COLUMN: Final[str] = "SMILES"

#: ID 列の既定の列名。``--idcol`` で変えられる。
DEFAULT_ID_COLUMN: Final[str] = "ID"

#: 再開用リストが持つスコアの列名（PLAN.md 3.3.1）。
DOCKING_COLUMN: Final[str] = "Docking"

#: 由来を表す列名（PLAN.md 3.3.1）。
LIBNAME_COLUMN: Final[str] = "Libname"

#: エラーメッセージに並べる行番号の上限。巨大なリストで出力を溢れさせない。
_MAX_REPORTED_ROWS: Final[int] = 10


@dataclass(frozen=True)
class Library:
    """読み込んだ化合物リスト。行の順番と字面をそのまま保つ。"""

    path: Path
    idcol: str
    frame: pd.DataFrame

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def ids(self) -> list[str]:
        """ID。行の順番で返す。"""
        return [str(value) for value in self.frame[self.idcol].to_numpy()]

    @property
    def smiles(self) -> list[str]:
        """SMILES。行の順番で返す。"""
        return [str(value) for value in self.frame[SMILES_COLUMN].to_numpy()]

    @property
    def columns(self) -> list[str]:
        return [str(name) for name in self.frame.columns]

    def optional_strings(self, column: str) -> list[str] | None:
        """ある列を文字列の一覧で返す。列が無ければ ``None``。"""
        if column not in self.frame.columns:
            return None
        return [str(value) for value in self.frame[column].to_numpy()]

    def optional_floats(self, column: str) -> list[float] | None:
        """ある列を実数の一覧で返す。列が無ければ ``None``。

        空のセルは ``NaN`` にする。数値でない字面はエラーにする（黙って捨てない）。
        """
        if column not in self.frame.columns:
            return None
        values: list[float] = []
        bad: list[int] = []
        for position, raw in enumerate(self.frame[column].to_numpy()):
            text = str(raw).strip()
            if not text:
                values.append(math.nan)
                continue
            try:
                values.append(float(text))
            except ValueError:
                values.append(math.nan)
                bad.append(position + 2)  # ヘッダを1行目として数えた行番号
        if bad:
            raise InputError(
                ErrorCode.INVALID_LIBRARY_CSV,
                f"{self.path} の {column} 列に数値でない値がある（行 {_format_rows(bad)}）",
                f"{column} 列には実数か空欄だけを書くこと",
                details={"column": column, "rows": bad[:_MAX_REPORTED_ROWS]},
            )
        return values


def _format_rows(rows: list[int]) -> str:
    head = ", ".join(str(row) for row in rows[:_MAX_REPORTED_ROWS])
    if len(rows) > _MAX_REPORTED_ROWS:
        return f"{head} ほか計 {len(rows)} 行"
    return head


def read_library(path: str | Path, *, idcol: str = DEFAULT_ID_COLUMN) -> Library:
    """化合物リストCSVを読む。

    構造的な問題は読んだ時点でエラーにする（利用者が直せるもの）:

    - ``SMILES`` 列または ID 列が無い
    - SMILES か ID が空のセル
    - ID の重複

    ID の重複を許さないのは、**ドッキング結果を化合物に対応付ける鍵が ID** であり、
    重複があると結果の対応が一意に決まらないため。黙って1件目を選ぶと、
    利用者が気づかないまま別の化合物の結果を見ることになる。

    一方、**SMILES として解釈できない字面はここではエラーにしない。**
    それは PLAN.md 3.3.4 のエラー化合物の除去が扱う（理由つきで落とす）。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise InputError(
            ErrorCode.INPUT_NOT_FOUND,
            f"化合物リストが無い: {file_path}",
            "--libpath に実在する CSV のパスを与えること",
        )

    try:
        # dtype=str で型推論を止め、keep_default_na=False で 'NA' や 'None' を
        # 欠損値に変えさせない。空のセルは空文字になる。
        frame = pd.read_csv(
            file_path,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            encoding="utf-8-sig",
        )
    except UnicodeDecodeError as exc:
        raise InputError(
            ErrorCode.INVALID_LIBRARY_CSV,
            f"化合物リストを UTF-8 として読めない: {file_path}",
            "CSV を UTF-8 で保存し直すこと",
        ) from exc
    except pd.errors.ParserError as exc:
        raise InputError(
            ErrorCode.INVALID_LIBRARY_CSV,
            f"化合物リストを CSV として解釈できない: {file_path}: {exc}",
            "列数が揃った CSV にすること",
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise InputError(
            ErrorCode.INVALID_LIBRARY_CSV,
            f"化合物リストが空である: {file_path}",
            f"1行目に {idcol},{SMILES_COLUMN} を含むヘッダを書くこと",
        ) from exc

    present = [str(name) for name in frame.columns]
    missing = [column for column in (idcol, SMILES_COLUMN) if column not in present]
    if missing:
        raise InputError(
            ErrorCode.INVALID_LIBRARY_CSV,
            f"化合物リストに列が足りない: {', '.join(missing)}"
            f"（見つかった列: {', '.join(present)}）",
            f"ヘッダに {idcol} と {SMILES_COLUMN} を含めること。"
            f"ID の列名が違う場合は --idcol で指定すること",
            details={"missing": missing, "found": present},
        )

    _reject_blank_cells(frame, file_path, idcol)
    _reject_duplicate_ids(frame, file_path, idcol)

    return Library(path=file_path, idcol=idcol, frame=frame)


def _reject_blank_cells(frame: pd.DataFrame, path: Path, idcol: str) -> None:
    for column in (idcol, SMILES_COLUMN):
        blank = [
            position + 2
            for position, value in enumerate(frame[column].to_numpy())
            if not str(value).strip()
        ]
        if blank:
            raise InputError(
                ErrorCode.INVALID_LIBRARY_CSV,
                f"{path} の {column} 列が空の行がある（行 {_format_rows(blank)}）",
                f"{column} 列を埋めるか、その行を削除すること",
                details={"column": column, "rows": blank[:_MAX_REPORTED_ROWS]},
            )


def _reject_duplicate_ids(frame: pd.DataFrame, path: Path, idcol: str) -> None:
    seen: dict[str, int] = {}
    duplicates: dict[str, list[int]] = {}
    for position, value in enumerate(frame[idcol].to_numpy()):
        key = str(value)
        row = position + 2
        if key in seen:
            duplicates.setdefault(key, [seen[key]]).append(row)
        else:
            seen[key] = row
    if duplicates:
        sample = list(duplicates.items())[:_MAX_REPORTED_ROWS]
        shown = ", ".join(f"{key}（行 {', '.join(map(str, rows))}）" for key, rows in sample)
        raise InputError(
            ErrorCode.INVALID_LIBRARY_CSV,
            f"{path} の {idcol} が重複している: {shown}"
            + (f" ほか計 {len(duplicates)} 件" if len(duplicates) > len(sample) else ""),
            f"{idcol} を一意にすること。ID はドッキング結果を化合物に対応付ける鍵である",
            details={"duplicated": sorted(duplicates)[:_MAX_REPORTED_ROWS]},
        )


__all__ = [
    "DEFAULT_ID_COLUMN",
    "DOCKING_COLUMN",
    "LIBNAME_COLUMN",
    "SMILES_COLUMN",
    "Library",
    "read_library",
]
