"""CPU のプロセス並列（PLAN.md 7.1）。

**子プロセスの起こし方は ``forkserver``（無ければ ``spawn``）にする。``fork`` は使わない。**
Python 3.12 は、スレッドがある状態での ``fork`` に対して
``This process is multi-threaded, use of fork() may lead to deadlocks in the child``
という警告を出す。本ツールは OpenMP のスレッド数を設定して動く（ankyra.threads）ので、
RDKit や numpy を触った後のプロセスは必ずスレッドを持っている。``fork`` のままだと
子プロセスがロックを握ったまま生まれて止まりうる。``forkserver`` は単一スレッドの
中継プロセスから fork するので、この危険が無い。

- **ワーカ数の既定は物理コア数。** コンテナの CPU 制限も見る。
- **作業の分配は動的にする。** 化合物ごとに計算時間が大きく違うため、
  ワーカ数だけ投入し、完了するたびに補充する。途中停止後は実行中の分だけ回収する。
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterable, Sized
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, TypeVar

from ankyra.logging_setup import get_logger

log = get_logger("parallel.cpu")

ResultT = TypeVar("ResultT")

#: 子プロセスの起こし方。左から順に使える方法を探す。``fork`` は入れない。
_START_METHODS: tuple[str, ...] = ("forkserver", "spawn")


def safe_context() -> multiprocessing.context.BaseContext:
    """スレッドがあっても安全に子プロセスを起こせる文脈を返す。"""
    available = multiprocessing.get_all_start_methods()
    for method in _START_METHODS:
        if method in available:
            return multiprocessing.get_context(method)
    # ここに来ることは無いが、来たら既定に任せる
    return multiprocessing.get_context()


#: `/proc/cpuinfo` から物理コア数を読むときの手がかり。
_PHYSICAL_HINT = ("core id", "physical id")


def logical_cpu_count() -> int:
    """このプロセスが使える論理CPU数。コンテナの制限も見る。"""
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        value = process_cpu_count()
        if value:
            return int(value)
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        count = len(sched_getaffinity(0))
        if count:
            return count
    return os.cpu_count() or 1


def physical_cpu_count() -> int:
    """物理コア数。読めなければ論理コア数に落ちる。

    Vina は1化合物1プロセスで回すので、同時に走らせる数は**物理コア数**が目安に
    なる。論理コア数（SMT を含む）まで増やすと、1件あたりが遅くなるぶんで
    打ち消されることがある。段階3の測定でこの目安を確かめる。
    """
    logical = logical_cpu_count()
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return logical

    seen: set[tuple[str, str]] = set()
    current: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            if all(key in current for key in _PHYSICAL_HINT):
                seen.add((current["physical id"], current["core id"]))
            current = {}
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            current[key.strip()] = value.strip()
    if all(key in current for key in _PHYSICAL_HINT):
        seen.add((current["physical id"], current["core id"]))

    if not seen:
        return logical
    # 使えるCPU数より多く見えることは無いようにする（コンテナで絞られている場合）
    return max(1, min(len(seen), logical))


def default_workers() -> int:
    """ワーカ数の既定値。"""
    return physical_cpu_count()


def map_unordered(
    function: Callable[..., ResultT],
    tasks: Iterable[tuple[Any, ...]],
    *,
    workers: int | None = None,
    on_result: Callable[[ResultT], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> list[ResultT]:
    """``tasks`` を並列に処理し、**終わった順に**集めて返す。

    各要素は ``function`` に渡す引数の組である。最後の要素が ``dict`` なら
    キーワード引数として渡す。

    返す順序は完了順なので、**呼ぶ側が入力順に並べ直すこと**
    （`ankyra.engines.base.order_by_input`）。順序を保証しないのは、
    動的な分配の利点をそのまま活かすためである。

    ``on_result`` を渡すと、**1件終わるたびに**呼ばれる。全件の完了を待たずに
    履歴へ書き出すために使う（終了直前に中断しても、それまでの完了分が
    次回の ``--resume`` で再計算されないようにする）。
    """
    count = max(1, workers if workers is not None else default_workers())
    if isinstance(tasks, Sized):
        count = min(count, len(tasks))
    remaining = iter(tasks)
    results: list[ResultT] = []

    def stopped() -> bool:
        return stop_requested is not None and stop_requested()

    def record(value: ResultT) -> None:
        if on_result is not None:
            on_result(value)
        results.append(value)

    if not count or stopped():
        return []
    if count == 1:
        # for の次の反復で、停止済みなのに前処理をもう1件進めないようにする。
        while not stopped():
            task = next(remaining, None)
            if task is None or stopped():
                break
            record(_call(function, task))
        return results

    log.debug("プロセス並列で最大 %d ワーカを使う", count, extra={"workers": count})
    with ProcessPoolExecutor(max_workers=count, mp_context=safe_context()) as executor:
        pending: set[Future[ResultT]] = set()
        initial = True
        while True:
            while len(pending) < count and not stopped():
                task = next(remaining, None)
                if task is None:
                    break
                # 初回の各ワーカへの割当後は、前処理中に終わった分も
                # 新しい投入より先に記録する。前処理自身の失敗でも停止しうる。
                if not initial:
                    for future in tuple(pending):
                        if future.done():
                            pending.remove(future)
                            record(future.result())
                if stopped():
                    break
                pending.add(executor.submit(_call, function, task))
            if not pending:
                break
            initial = False
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                record(future.result())
    return results


def _call(function: Callable[..., ResultT], task: tuple[Any, ...]) -> ResultT:
    """引数の組を関数に渡す。最後が ``dict`` ならキーワード引数にする。"""
    if task and isinstance(task[-1], dict):
        return function(*task[:-1], **task[-1])
    return function(*task)


__all__ = [
    "default_workers",
    "logical_cpu_count",
    "map_unordered",
    "physical_cpu_count",
    "safe_context",
]
