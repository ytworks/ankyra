"""化合物の選択（PLAN.md 3.3.3）。**一切変更しない。**

このモジュールは意図的に**純粋**にしてある。

- RDKit も乱数も I/O も import しない。
- 乱数値は**引数で受け取る**（`rand()` を引くのは呼ぶ側）。
- エラー化合物の除去は**関数として注入する**。

そうしてある理由は3つある。

1. 照合用実装（`tests/reference/selection_reference.py`）との総当たり比較が、
   重い依存の無い環境で高速に回せる。
2. 乱数を引く場所が1箇所に限られるので、消費順序の検査（3.3.9-3）が成立する。
3. 疑似コードとの対応が目で追える。

**並べ替えは安定ソートを使う**（`sorted`）。初期化合物リストは `Predict` が
全件 `-3.0`、再開リストも同値が並ぶので、**同値は例外ではなく常態**である。
非安定ソートだと同じ入力で選択結果が変わり、ゴールデンテストが環境依存で壊れる。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ankyra.al.compound import Compound

#: エラー化合物の除去。``library`` を受け、残ったものを返す。
ErrorFilter = Callable[[list[Compound]], list[Compound]]


def _identity(library: list[Compound]) -> list[Compound]:
    return library


@dataclass(frozen=True)
class Partition:
    """選択の内訳。検査とログのために途中の値も残す。"""

    library: list[Compound] = field(default_factory=list)
    base: list[Compound] = field(default_factory=list)
    n_sample: int = 0
    top_n: int = 0
    bottom_n: int = 0
    #: ``n_sample >= len(mols)`` で全件を選んだ場合。このとき乱数を引かない。
    exhausted: bool = False
    #: エラー化合物の除去で落ちた件数。
    n_dropped: int = 0


def n_sample_for_cycle(cycle: int, sample_num: int, n_initial_library: int) -> int:
    """1サイクルで計算する化合物数（PLAN.md 3.3.3）。

    1サイクル目のみ ``sample_num + 初期化合物リストの件数``、
    2サイクル目以降は ``sample_num``。
    """
    if cycle == 1:
        return sample_num + n_initial_library
    return sample_num


def partition(
    mols: Sequence[Compound], n_sample: int, rand_value: float
) -> tuple[list[Compound], list[Compound], int, int, bool]:
    """疑似コードの分割そのまま。**エラー化合物の除去は含まない。**

    純粋な関数である（同じ入力から必ず同じ出力、乱数を引かない）。

    Returns:
        ``(library, base, top_n, bottom_n, exhausted)``
    """
    ordered = sorted(mols, key=lambda m: m["Predict"])

    if n_sample < len(ordered):
        top_n = int((0.5 + 0.5 * rand_value) * n_sample)
        bottom_n = n_sample - top_n
        library = list(ordered[0:top_n])
        rest = sorted(ordered[top_n:], key=lambda m: m["Confidence"], reverse=True)
        library += rest[0:bottom_n]
        base = list(rest[bottom_n:])
        # 件数保存の検査。仕様が残すよう求めている（python -O では消えるので非対応）
        assert len(ordered) == len(base) + len(library)
        return library, base, top_n, bottom_n, False

    return list(ordered), [], len(ordered), 0, True


def select(
    mols: Sequence[Compound],
    n_sample: int,
    rand_value: float,
    *,
    error_filter: ErrorFilter = _identity,
) -> Partition:
    """化合物を選ぶ（PLAN.md 3.3.3 の全体）。

    **エラー化合物の除去で落ちた化合物は ``base`` に戻さず、そのまま捨てる**
    （既存実装と同じ挙動）。ただし除去件数は :class:`Partition` に残し、
    呼ぶ側がログに出す。

    Args:
        mols: 未計算化合物の集合。
        n_sample: このサイクルで計算する化合物数。
        rand_value: ``rand()`` の値。**呼ぶ側が引いて渡す。**
        error_filter: エラー化合物の除去。
    """
    library, base, top_n, bottom_n, exhausted = partition(mols, n_sample, rand_value)
    before = len(library)
    library = error_filter(library)
    return Partition(
        library=library,
        base=base,
        n_sample=n_sample,
        top_n=top_n,
        bottom_n=bottom_n,
        exhausted=exhausted,
        n_dropped=before - len(library),
    )


__all__ = [
    "ErrorFilter",
    "Partition",
    "n_sample_for_cycle",
    "partition",
    "select",
]
