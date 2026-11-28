"""ボックス（探索空間の直方体）の読み書きと解決。

入力形式は2通り受け付ける（PLAN.md 3.1）。

1. 中心座標とサイズの直接指定
2. ボックスファイル（CSV、列は ``X,Y,Z,DX,DY,DZ``）

**サイズに既定値を与えない。** Uni-Dock2 は箱を指定しないと黙って 30×30×30 を使い、
公式ドキュメントの誤記のせいで利用者がそれに気づかない事例が実際にある
（docs/engines.md §2.6(a)）。箱は計算結果を根本から変えるので、常に明示させる。
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from ankyra.errors import ErrorCode, InputError, UsageError

#: ボックスファイルの列。この綴りと順序で書き出す。
BOX_FILE_COLUMNS: Final[tuple[str, ...]] = ("X", "Y", "Z", "DX", "DY", "DZ")

Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class Box:
    """探索空間の直方体。中心と各辺の長さで表す。"""

    center: Vector3
    size: Vector3

    def __post_init__(self) -> None:
        for name, values in (("center", self.center), ("size", self.size)):
            if len(values) != 3:
                raise InputError(
                    ErrorCode.INVALID_BOX_FILE,
                    f"{name} は3個の数値でなければならない（{len(values)}個だった）",
                    f"{name} に X Y Z の3値を与えること",
                )
            for value in values:
                if not math.isfinite(value):
                    raise InputError(
                        ErrorCode.INVALID_BOX_FILE,
                        f"{name} に有限でない値が入っている: {values!r}",
                        "NaN や inf ではなく実数を与えること",
                    )
        for axis, length in zip("XYZ", self.size, strict=True):
            if length <= 0.0:
                raise InputError(
                    ErrorCode.INVALID_BOX_FILE,
                    f"ボックスの {axis} 方向の長さが 0 以下である: {length}",
                    "各辺の長さには正の数を与えること",
                )

    @property
    def min_corner(self) -> Vector3:
        """各軸の下限。"""
        cx, cy, cz = self.center
        sx, sy, sz = self.size
        return (cx - sx / 2.0, cy - sy / 2.0, cz - sz / 2.0)

    @property
    def max_corner(self) -> Vector3:
        """各軸の上限。"""
        cx, cy, cz = self.center
        sx, sy, sz = self.size
        return (cx + sx / 2.0, cy + sy / 2.0, cz + sz / 2.0)

    @property
    def volume(self) -> float:
        """体積（立方オングストローム）。見積り時間の算出に使う。"""
        sx, sy, sz = self.size
        return sx * sy * sz

    def contains(self, point: Sequence[float], *, margin: float = 0.0) -> bool:
        """点が箱の中にあるか。``margin`` を正にすると箱を広げて判定する。

        参照化合物がボックス内にあるかの検査（テンプレートドッキング）に使う。
        """
        if len(point) != 3:
            raise ValueError(f"point は3個の数値でなければならない: {point!r}")
        low = self.min_corner
        high = self.max_corner
        return all(low[i] - margin <= point[i] <= high[i] + margin for i in range(3))

    def to_row(self) -> dict[str, float]:
        """ボックスファイル1行ぶんの辞書。"""
        return {
            "X": self.center[0],
            "Y": self.center[1],
            "Z": self.center[2],
            "DX": self.size[0],
            "DY": self.size[1],
            "DZ": self.size[2],
        }

    def to_dict(self) -> dict[str, list[float]]:
        """JSON 出力用。"""
        return {"center": list(self.center), "size": list(self.size)}


def _as_vector3(values: Sequence[float], name: str) -> Vector3:
    if len(values) != 3:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"{name} は3個の数値でなければならない（{len(values)}個与えられた）",
            f"{name} に X Y Z の3値を空白区切りで与えること",
        )
    return (float(values[0]), float(values[1]), float(values[2]))


def read_box_file(path: str | Path) -> Box:
    """ボックスファイル（CSV: ``X,Y,Z,DX,DY,DZ``）を読む。

    読み込みは寛容にする（列名の大小と前後の空白、余分な列、空行は許す）が、
    **データ行は厳密に1行だけ**を許す。複数行あるとどれを使うべきか決められず、
    黙って1行目を選ぶと利用者が気づかないまま別の箱で計算してしまう。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise InputError(
            ErrorCode.INPUT_NOT_FOUND,
            f"ボックスファイルが無い: {file_path}",
            "--boxfile に実在する CSV のパスを与えること",
        )

    # utf-8-sig で BOM 付きの CSV も読める
    with file_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        rows = [row for row in reader if any(cell.strip() for cell in row)]

    if len(rows) < 2:
        raise InputError(
            ErrorCode.INVALID_BOX_FILE,
            f"ボックスファイルにヘッダとデータ行が無い: {file_path}",
            f"1行目に {','.join(BOX_FILE_COLUMNS)} を、2行目に数値を書くこと",
        )

    header = [cell.strip().upper() for cell in rows[0]]
    data_rows = rows[1:]

    missing = [column for column in BOX_FILE_COLUMNS if column not in header]
    if missing:
        raise InputError(
            ErrorCode.INVALID_BOX_FILE,
            f"ボックスファイルに列が足りない: {', '.join(missing)}（見つかった列: {', '.join(header)}）",
            f"1行目を {','.join(BOX_FILE_COLUMNS)} にすること",
        )

    if len(data_rows) != 1:
        raise InputError(
            ErrorCode.INVALID_BOX_FILE,
            f"ボックスファイルのデータ行が {len(data_rows)} 行ある（1行だけにすること）: {file_path}",
            "1つのボックスだけを書いた CSV にすること。複数の箱を扱う機能は無い",
        )

    index = {column: header.index(column) for column in BOX_FILE_COLUMNS}
    cells = data_rows[0]
    values: dict[str, float] = {}
    for column, position in index.items():
        if position >= len(cells):
            raise InputError(
                ErrorCode.INVALID_BOX_FILE,
                f"ボックスファイルのデータ行に {column} の値が無い: {file_path}",
                f"データ行に {len(BOX_FILE_COLUMNS)} 個の数値を書くこと",
            )
        raw = cells[position].strip()
        try:
            values[column] = float(raw)
        except ValueError as exc:
            raise InputError(
                ErrorCode.INVALID_BOX_FILE,
                f"ボックスファイルの {column} が数値でない: {raw!r}",
                f"{column} に実数を書くこと",
            ) from exc

    return Box(
        center=(values["X"], values["Y"], values["Z"]),
        size=(values["DX"], values["DY"], values["DZ"]),
    )


def write_box_file(path: str | Path, box: Box) -> None:
    """ボックスファイルを書く。ヘッダは ``X,Y,Z,DX,DY,DZ`` に固定。"""
    file_path = Path(path)
    row = box.to_row()
    with file_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(BOX_FILE_COLUMNS)
        writer.writerow([row[column] for column in BOX_FILE_COLUMNS])


def resolve_box(
    *,
    center: Sequence[float] | None,
    size: Sequence[float] | None,
    boxfile: str | Path | None,
) -> Box:
    """コマンドライン引数からボックスを決める。

    規則（docs/cli.md に明記する）:

    - ボックスファイルと「中心・サイズの直接指定」を同時に与えるのは**引数の誤り**とする。
      どちらを優先するかを黙って決めると、意図と違う箱で計算が走る。
    - 直接指定するときは中心とサイズの**両方**が必要。サイズに既定値は与えない。
    """
    has_direct = center is not None or size is not None

    if boxfile is not None and has_direct:
        raise UsageError(
            ErrorCode.CONFLICTING_ARGUMENTS,
            "ボックスファイルと中心・サイズの直接指定が両方与えられている",
            "--boxfile か、--center と --size の組のどちらか一方だけを与えること",
        )

    if boxfile is not None:
        return read_box_file(boxfile)

    if center is None or size is None:
        missing = "--center" if center is None else "--size"
        raise UsageError(
            ErrorCode.MISSING_ARGUMENT,
            f"ボックスの指定が足りない（{missing} が無い）",
            "--boxfile を与えるか、--center と --size の両方を与えること",
        )

    return Box(center=_as_vector3(center, "--center"), size=_as_vector3(size, "--size"))


__all__ = ["BOX_FILE_COLUMNS", "Box", "read_box_file", "resolve_box", "write_box_file"]
