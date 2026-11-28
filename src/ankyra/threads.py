"""OpenMP のスレッド数の既定値（LightGBM の性能の崖を避けるため）。

**モデルのパラメータは触らない。** `PLAN.md` 3.3.6 の params は4つのままである。
スレッド数は LightGBM のパラメータとしてではなく、**OpenMP の環境変数**で決める。

なぜ必要か（すべて実測値。`docs/model.md` §3.6）:

- LightGBM の wheel は OpenMP で並列化されており、スレッド数を指定しないと
  実行機の全コアを使う。
- この機械（64物理コア / 128論理）では、全コアを使うと1回の学習が
  **260 秒**かかる。``OMP_NUM_THREADS=8`` なら **0.35 秒**である。約750倍の差。
- 行数を増やしても解消しない。全コアでの所要時間は 105 秒（500行）→ 218 秒（2000行）
  → 527 秒（8000行）と悪化する。
- **スレッド数は予測値を1ビットも変えない。** 変わるのは速さだけである
  （1 / 4 / 8 / 16 / 全コアで予測が完全に一致することを実測した）。
- Optuna の LightGBM Tuner は ``num_threads`` を設定しない。ソースに一度も現れず、
  渡さなければ ``booster.params`` にキーごと存在しない。**自動で面倒を見てはくれない。**

``OMP_NUM_THREADS`` は OpenMP ランタイムが初期化される前に設定しなければ効かないので、
**LightGBM を import する前に** :func:`configure_thread_limits` を呼ぶ。
本ツールは LightGBM を関数の中で遅延 import しているので、コマンドの入口で呼べば足りる。
"""

from __future__ import annotations

import os
from typing import Final

#: スレッド数の既定値。実測で 2000〜8000 行のとき最速だった値
#: （500行では4が最速だが差は 0.07 対 0.11 秒で小さく、行数が増える側に合わせる）。
DEFAULT_OMP_THREADS: Final[int] = 8

#: 本ツールが設定しうる環境変数。OpenMP を使う数値計算ライブラリが参照する。
#: ``OMP_NUM_THREADS`` だけを設定し、BLAS 専用のものは触らない（利用者の環境を
#: 必要以上に書き換えないため）。
OMP_THREADS_VAR: Final[str] = "OMP_NUM_THREADS"


def usable_cpu_count() -> int:
    """このプロセスが実際に使える論理CPU数。

    コンテナの CPU 制限を見るため、``os.process_cpu_count``（Python 3.13 以降）と
    ``os.sched_getaffinity`` を順に試し、どちらも無ければ ``os.cpu_count`` に落ちる。
    """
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


def default_thread_count() -> int:
    """既定のスレッド数。使えるCPU数が少ない機械ではそれに合わせる。"""
    return max(1, min(DEFAULT_OMP_THREADS, usable_cpu_count()))


def configure_thread_limits(*, override: int | None = None) -> int | None:
    """``OMP_NUM_THREADS`` を設定する。

    **利用者が既に設定していれば何もしない。** 明示された選択を書き換えない。

    Args:
        override: この値を使う。``None`` なら :func:`default_thread_count`。

    Returns:
        設定した値。既に設定されていて何もしなかった場合は ``None``。
    """
    existing = os.environ.get(OMP_THREADS_VAR, "").strip()
    if existing:
        return None

    threads = default_thread_count() if override is None else max(1, int(override))
    os.environ[OMP_THREADS_VAR] = str(threads)
    return threads


__all__ = [
    "DEFAULT_OMP_THREADS",
    "OMP_THREADS_VAR",
    "configure_thread_limits",
    "default_thread_count",
    "usable_cpu_count",
]
