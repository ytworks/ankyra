"""化合物の選択の回帰テスト（PLAN.md 3.3.9-1）。

**本体の選択結果が、疑似コードを写経した照合用実装と完全に一致すること**を検査する。
本体は構造化してよいが、結果は一致しなければならない。

照合用実装は `tests/reference/selection_reference.py` にあり、本体から何も
import していない。両者が独立に同じ答えを出すことが価値である。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ankyra.al.compound import Compound, make_compound
from ankyra.al.sampling import n_sample_for_cycle, partition, select
from reference.selection_reference import (
    n_sample_reference,
    select_reference,
)


def compound(name: str, predict: float, confidence: float) -> Compound:
    return make_compound(
        compound_id=name,
        smiles="CCO",
        fingerprint=np.zeros(4, dtype=np.float32),
        docking=0.0,
        predict=predict,
        confidence=confidence,
        libname="lib",
    )


def ids(items: list[Any]) -> list[str]:
    return [item["ID"] for item in items]


# --------------------------------------------------------------------------
# 照合用実装との一致（最重要）
# --------------------------------------------------------------------------
def build_pool(rng: np.random.RandomState, size: int, n_values: int) -> list[Compound]:
    """同値を多く含む集合を作る。

    同値は例外ではなく常態である（初期化合物リストは `Predict` が全件 -3.0）。
    値の種類を少なくして、並べ替えの安定性が効く状況を意図的に作る。
    """
    values = [round(-3.0 + index * 0.5, 3) for index in range(n_values)]
    pool: list[Compound] = []
    for index in range(size):
        pool.append(
            compound(
                f"C{index:03d}",
                values[rng.randint(len(values))],
                values[rng.randint(len(values))],
            )
        )
    return pool


@pytest.mark.parametrize("seed", range(12))
def test_matches_the_reference_implementation(seed: int) -> None:
    """件数・乱数値・同値の多さを振って総当たりで比べる。"""
    rng = np.random.RandomState(seed)
    for _ in range(40):
        size = int(rng.randint(0, 40))
        n_sample = int(rng.randint(0, 50))
        n_values = int(rng.randint(1, 5))
        rand_value = float(rng.rand())
        pool = build_pool(rng, size, n_values)

        got = select(pool, n_sample, rand_value)
        want_library, want_base = select_reference(pool, n_sample, rand_value)

        assert ids(got.library) == ids(want_library), (
            f"library が違う seed={seed} size={size} n_sample={n_sample} "
            f"rand={rand_value} n_values={n_values}"
        )
        assert ids(got.base) == ids(want_base), (
            f"base が違う seed={seed} size={size} n_sample={n_sample} rand={rand_value}"
        )


@pytest.mark.parametrize("rand_value", [0.0, 0.25, 0.5, 0.75, float(np.nextafter(1.0, 0))])
def test_matches_at_the_edges_of_the_random_value(rand_value: float) -> None:
    """乱数値の端でも一致すること（top_n の切り捨てが効く境目）。"""
    rng = np.random.RandomState(0)
    pool = build_pool(rng, 23, 3)
    for n_sample in range(0, 30):
        got = select(pool, n_sample, rand_value)
        want_library, want_base = select_reference(pool, n_sample, rand_value)
        assert ids(got.library) == ids(want_library), (rand_value, n_sample)
        assert ids(got.base) == ids(want_base), (rand_value, n_sample)


def test_matches_when_everything_is_tied() -> None:
    """全件同値（初期化合物リストがそうなる）でも一致すること。"""
    pool = [compound(f"C{i:02d}", -3.0, -3.0) for i in range(20)]
    for n_sample in (0, 1, 7, 19, 20, 21):
        for rand_value in (0.0, 0.5, 0.999):
            got = select(pool, n_sample, rand_value)
            want_library, want_base = select_reference(pool, n_sample, rand_value)
            assert ids(got.library) == ids(want_library)
            assert ids(got.base) == ids(want_base)


def test_n_sample_matches_the_reference() -> None:
    for cycle in (1, 2, 3):
        for sample_num in (0, 5, 100):
            for n_initial in (0, 3, 50):
                assert n_sample_for_cycle(cycle, sample_num, n_initial) == n_sample_reference(
                    cycle, sample_num, n_initial
                )


# --------------------------------------------------------------------------
# 疑似コードの性質
# --------------------------------------------------------------------------
def test_first_cycle_adds_the_initial_library_count() -> None:
    assert n_sample_for_cycle(1, 10, 4) == 14
    assert n_sample_for_cycle(2, 10, 4) == 10


def test_counts_are_preserved() -> None:
    """件数保存。疑似コードの assert が守っている性質。"""
    pool = [compound(f"C{i:02d}", float(i), float(-i)) for i in range(30)]
    result = select(pool, 12, 0.5)
    assert len(result.library) + len(result.base) == len(pool)
    assert len(result.library) == 12


def test_top_n_formula() -> None:
    """``top_n = int((0.5 + 0.5 * rand()) * n_sample)`` を固定値にしない。"""
    pool = [compound(f"C{i:02d}", float(i), float(-i)) for i in range(100)]
    for rand_value, expected in ((0.0, 10), (1.0, 20), (0.5, 15)):
        _, _, top_n, bottom_n, _ = partition(pool, 20, rand_value)
        assert top_n == expected
        assert bottom_n == 20 - expected


def test_sorted_by_predict_then_confidence() -> None:
    """``Predict`` 昇順で上位を取り、残りは ``Confidence`` 降順で取る。"""
    pool = [
        compound("good", -9.0, 0.1),
        compound("mid-a", -5.0, 0.9),
        compound("mid-b", -5.0, 0.5),
        compound("bad", -1.0, 0.2),
    ]
    # n_sample=2、rand=0 なら top_n=1、bottom_n=1
    result = select(pool, 2, 0.0)
    assert ids(result.library) == ["good", "mid-a"], "残りは不確実性が大きい順"
    assert ids(result.base) == ["mid-b", "bad"]


def test_exhausted_branch_takes_everything() -> None:
    """``n_sample >= len(mols)`` なら全件を取り、``base`` は空。"""
    pool = [compound(f"C{i}", float(i), 0.0) for i in range(5)]
    result = select(pool, 5, 0.5)
    assert len(result.library) == 5
    assert result.base == []
    assert result.exhausted is True


def test_partition_draws_no_randomness() -> None:
    """``partition`` は純粋な関数である（乱数値は引数で受ける）。"""
    pool = [compound(f"C{i}", float(i), 0.0) for i in range(10)]
    import numpy

    numpy.random.seed(1234)
    before = numpy.random.get_state()
    partition(pool, 4, 0.5)
    after = numpy.random.get_state()
    assert before[1].tobytes() == after[1].tobytes()
    assert before[2] == after[2]


def test_empty_pool() -> None:
    result = select([], 10, 0.5)
    assert result.library == []
    assert result.base == []
    assert result.exhausted is True


# --------------------------------------------------------------------------
# エラー化合物の除去
# --------------------------------------------------------------------------
def test_dropped_compounds_are_not_returned_to_base() -> None:
    """落ちた化合物は ``base`` に戻さず捨てる（既存実装と同じ挙動）。"""
    pool = [compound(f"C{i:02d}", float(i), 0.0) for i in range(10)]

    def drop_evens(library: list[Compound]) -> list[Compound]:
        return [item for item in library if int(item["ID"][1:]) % 2 == 1]

    result = select(pool, 4, 0.0, error_filter=drop_evens)
    assert result.n_dropped > 0
    dropped_ids = (
        {f"C{i:02d}" for i in range(10)} - set(ids(result.library)) - set(ids(result.base))
    )
    assert dropped_ids, "捨てられた化合物がある"
    assert len(result.library) + len(result.base) + len(dropped_ids) == len(pool)


def test_error_filter_matches_the_reference() -> None:
    """除去を挟んでも照合用実装と一致すること。"""
    pool = [compound(f"C{i:02d}", float(i % 3), float(i % 2)) for i in range(15)]

    def drop_some(library: list[Compound]) -> list[Compound]:
        return [item for item in library if item["ID"] != "C03"]

    got = select(pool, 6, 0.3, error_filter=drop_some)
    want_library, want_base = select_reference(pool, 6, 0.3, drop_some)
    assert ids(got.library) == ids(want_library)
    assert ids(got.base) == ids(want_base)


# --------------------------------------------------------------------------
# 安定ソートであること
# --------------------------------------------------------------------------
def test_sort_is_stable() -> None:
    """同値のときは入力順を保つ。非安定ソートだと結果が環境で変わる。"""
    pool = [compound(f"C{i:02d}", -3.0, -3.0) for i in range(10)]
    first = select(pool, 4, 0.0)
    second = select(list(pool), 4, 0.0)
    assert ids(first.library) == ids(second.library)
    # n_sample=4、rand=0.0 なので top_n=2、bottom_n=2。
    # 全件同値なので安定ソートでは入力順のまま上から4件が選ばれる。
    assert ids(first.library) == ["C00", "C01", "C02", "C03"], "入力順のまま上から取る"


def test_sampling_module_imports_nothing_heavy() -> None:
    """選択部は RDKit も乱数も I/O も import しない。"""
    import ast

    source = Path("src/ankyra/al/sampling.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"rdkit", "numpy", "pandas", "lightgbm", "optuna", "os", "random"}
    assert not (imported & forbidden), f"重い依存を import している: {imported & forbidden}"
