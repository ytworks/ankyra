"""能動学習が扱う化合物1件の内部表現（PLAN.md 3.3.1）。

**キー名を変えない。** 7つのキーを持つ辞書である。

``ID`` / ``SMILES`` / ``FP`` / ``Docking`` / ``Predict`` / ``Confidence`` / ``Libname``

辞書のままにしているのは仕様がそう決めているからで、加えて**ループが
同じ辞書オブジェクトを使い回す**ことにも意味がある。3.3.7 の手順5→6→7 は
未計算・計算済み・検証用のそれぞれに予測値を書き戻すが、検証用データは
計算済み化合物の一部をそのまま参照している。どこかで複製を作ると、
何のテストも落ちないまま予測値が伝播しなくなる。
"""

from __future__ import annotations

from typing import Any, Final, TypedDict

import numpy as np

#: 化合物1件が持つキー。順序も含めて変えない。CSV の列はここから導く。
COMPOUND_KEYS: Final[tuple[str, ...]] = (
    "ID",
    "SMILES",
    "FP",
    "Docking",
    "Predict",
    "Confidence",
    "Libname",
)

#: 初期化合物リストの3つの値（PLAN.md 3.3.1）。
INITIAL_SCORE: Final[float] = -3.0

#: 再開用リストで ``Libname`` 列が無いときに入れる値（PLAN.md 3.3.1）。
RESTART_LIBNAME: Final[str] = "Restart"

#: CSV に書き出すときに落とす列（PLAN.md 3.3.8）。
DROPPED_COLUMNS: Final[tuple[str, ...]] = ("FP",)


class Compound(TypedDict):
    """化合物1件。"""

    ID: str
    SMILES: str
    #: Morgan フィンガープリント（float32）。
    FP: Any
    #: ドッキングのスコア。失敗は ``NaN``。
    Docking: float
    #: 予測値。
    Predict: float
    #: 不確実性（アンサンブル予測の標準偏差）。**名前を変えない。**
    Confidence: float
    #: 由来。
    Libname: str


def make_compound(
    *,
    compound_id: str,
    smiles: str,
    fingerprint: Any,
    docking: float,
    predict: float,
    confidence: float,
    libname: str,
) -> Compound:
    """化合物1件を作る。"""
    return Compound(
        ID=compound_id,
        SMILES=smiles,
        FP=fingerprint,
        Docking=float(docking),
        Predict=float(predict),
        Confidence=float(confidence),
        Libname=libname,
    )


def csv_columns(drop: tuple[str, ...] = DROPPED_COLUMNS) -> list[str]:
    """CSV に書く列。``COMPOUND_KEYS`` 1箇所から導く。

    `pd.DataFrame(records)` を素で呼ぶと、最初の辞書の挿入順に依存してしまう。
    列の名前と順序はここだけで決める。
    """
    return [key for key in COMPOUND_KEYS if key not in drop]


def assert_compound_shape(record: Any) -> None:
    """キーがちょうど7つであることを確かめる。"""
    keys = set(record)
    expected = set(COMPOUND_KEYS)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise AssertionError(f"化合物のキーが合わない: 足りない={missing} 余分={extra}")


def stack_fingerprints(compounds: list[Compound]) -> Any:
    """フィンガープリントを行列にする。学習と予測に渡す形。"""
    if not compounds:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([compound["FP"] for compound in compounds])


def docking_values(compounds: list[Compound]) -> Any:
    """``Docking`` の並び。"""
    return np.array([compound["Docking"] for compound in compounds], dtype=np.float64)


__all__ = [
    "COMPOUND_KEYS",
    "DROPPED_COLUMNS",
    "INITIAL_SCORE",
    "RESTART_LIBNAME",
    "Compound",
    "assert_compound_shape",
    "csv_columns",
    "docking_values",
    "make_compound",
    "stack_fingerprints",
]
