"""PLAN.md 3.3.3 の疑似コードを、効率を考えずそのまま書き写しただけの実装。

**このファイルは読みやすさや速さのために直してはいけない。**
疑似コードとの1対1対応がこのファイルの価値である。

本体（`src/ankyra/al/sampling.py`）は構造化や高速化をしてよいが、
**選択結果はこの実装と完全に一致しなければならない。**
その一致はテストで検査する（PLAN.md §4.2 テスト1）。

疑似コード（PLAN.md 3.3.3）:

    mols を Predict の昇順に並べる
    if n_sample < len(mols):
        top_n    = int((0.5 + 0.5 * rand()) * n_sample)
        bottom_n = n_sample - top_n
        library  = mols[0:top_n]                       # 予測値が良い順
        rest     = mols[top_n:]
        rest     = rest を Confidence の降順に並べる     # 不確実性が大きい順
        library += rest[0:bottom_n]
        base     = rest[bottom_n:]
        assert len(mols) == len(base) + len(library)   # 件数保存の検査を残す
    else:
        library = mols
        base    = []
    library = エラー化合物の除去(library)
    return library, base

**乱数は引数で受け取る。** 写経側が乱数を引くと、本体との比較で
乱数列を二重に消費してしまい、消費順序の検査（3.3.9-3）と両立しなくなる。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

# 本体から何も import しない。独立していることがこのファイルの価値である。
# 化合物の型には触らない（疑似コードは中身を Predict と Confidence でしか見ない）。
RecordT = TypeVar("RecordT", bound=Mapping[str, Any])


def select_reference(
    mols: Sequence[RecordT],
    n_sample: int,
    rand_value: float,
    remove_error_compounds: Callable[[list[RecordT]], list[RecordT]] | None = None,
) -> tuple[list[RecordT], list[RecordT]]:
    """疑似コードそのままの選択。

    Args:
        mols: 未計算化合物の集合。
        n_sample: このサイクルで計算する化合物数。
        rand_value: ``rand()`` の値。呼ぶ側が引いて渡す。
        remove_error_compounds: エラー化合物の除去。既定は何もしない。

    Returns:
        ``(library, base)``
    """
    if remove_error_compounds is None:

        def remove_error_compounds(library: list[RecordT]) -> list[RecordT]:
            return library

    # mols を Predict の昇順に並べる
    mols = sorted(mols, key=lambda m: m["Predict"])

    if n_sample < len(mols):
        top_n = int((0.5 + 0.5 * rand_value) * n_sample)
        bottom_n = n_sample - top_n
        library = mols[0:top_n]
        rest = mols[top_n:]
        # rest を Confidence の降順に並べる
        rest = sorted(rest, key=lambda m: m["Confidence"], reverse=True)
        library += rest[0:bottom_n]
        base = rest[bottom_n:]
        assert len(mols) == len(base) + len(library)
    else:
        library = list(mols)
        base = []

    library = remove_error_compounds(library)
    return library, base


def n_sample_reference(cycle: int, sample_num: int, n_initial_library: int) -> int:
    """1サイクルで計算する化合物数（PLAN.md 3.3.3）。

    「1サイクル目のみ ``n_sample = --sample-num + 初期化合物リストの件数``、
    2サイクル目以降は ``n_sample = --sample-num``」をそのまま書く。
    """
    if cycle == 1:
        return sample_num + n_initial_library
    return sample_num
