"""OpenMP のスレッド数の既定値の単体テスト。

**モデルのパラメータは触らない。** 3.3.6 の params は4つのままで、スレッド数は
OpenMP の環境変数で決める。実測の根拠は `docs/model.md` §3.6 にある。
"""

from __future__ import annotations

import os

import pytest

from ankyra.threads import (
    DEFAULT_OMP_THREADS,
    OMP_THREADS_VAR,
    configure_thread_limits,
    default_thread_count,
    usable_cpu_count,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """環境変数を汚さない。"""
    monkeypatch.delenv(OMP_THREADS_VAR, raising=False)


def test_default_is_eight() -> None:
    """実測で 2000〜8000 行のとき最速だった値（docs/model.md §3.6）。"""
    assert DEFAULT_OMP_THREADS == 8


def test_usable_cpu_count_is_positive() -> None:
    assert usable_cpu_count() >= 1


def test_default_thread_count_is_capped_by_cpu_count() -> None:
    """CPU が少ない機械では、それ以上のスレッドを要求しない。"""
    assert 1 <= default_thread_count() <= DEFAULT_OMP_THREADS
    assert default_thread_count() <= max(1, usable_cpu_count())


def test_sets_the_variable_when_unset() -> None:
    threads = configure_thread_limits()
    assert threads == default_thread_count()
    assert os.environ[OMP_THREADS_VAR] == str(threads)


def test_respects_an_existing_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """利用者が明示した選択を書き換えない。"""
    monkeypatch.setenv(OMP_THREADS_VAR, "3")
    assert configure_thread_limits() is None
    assert os.environ[OMP_THREADS_VAR] == "3"


def test_blank_value_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OMP_THREADS_VAR, "   ")
    threads = configure_thread_limits()
    assert threads is not None
    assert os.environ[OMP_THREADS_VAR] == str(threads)


def test_override() -> None:
    assert configure_thread_limits(override=2) == 2
    assert os.environ[OMP_THREADS_VAR] == "2"


def test_override_is_floored_at_one() -> None:
    assert configure_thread_limits(override=0) == 1
    assert os.environ[OMP_THREADS_VAR] == "1"


def test_module_surface_is_threads_only() -> None:
    """この仕組みは LightGBM のパラメータに触らない。

    3.3.6 は「パラメータは次の4つだけ。追加しない、変えない」と決めている。
    スレッド数は OpenMP の環境変数で決めるので、params は4つのままである。
    モジュールの公開面を固定して、ここにモデルのパラメータを作る関数が
    紛れ込まないようにする。
    """
    import ankyra.threads as threads_module

    assert set(threads_module.__all__) == {
        "DEFAULT_OMP_THREADS",
        "OMP_THREADS_VAR",
        "configure_thread_limits",
        "default_thread_count",
        "usable_cpu_count",
    }
    assert threads_module.OMP_THREADS_VAR == "OMP_NUM_THREADS"


def test_configure_only_touches_the_one_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    """BLAS 専用の変数など、利用者の環境を必要以上に書き換えない。"""
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    configure_thread_limits()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert name not in os.environ, f"{name} を勝手に設定している"
