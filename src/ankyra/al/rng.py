"""能動学習の乱数（PLAN.md 3.3.1・3.3.3・3.3.9-3）。

**`numpy.random` のグローバル状態を使う。** 専用の乱数列に隔離しない（判断10）。
3.3.9-3 が「乱数は numpy.random のグローバル状態に依存する」と明言しており、
その前提で消費順序を固定するテストを書く。

**`numpy.random` に触るのはこのモジュールだけである。** 他のファイルからの
参照は AST 検査のテストで禁じている。乱数を引く場所が2箇所に限られていることが、
消費順序の検査が成立する条件だからである。

乱数を引く場所は2つだけ:

1. :func:`rand_array` — 化合物リストの初期値（行数ぶんを**一度に**生成）
2. :func:`rand_scalar` — 選択の ``(0.5 + 0.5 * rand())``（1サイクルに1回）

実測により、3.3.6 の学習経路（``train_test_split`` / ``KFold`` / LightGBM Tuner）は
numpy も Python の乱数状態も一切消費しない（docs/model.md §3.2）。
したがって、この2箇所だけが消費者である。
"""

from __future__ import annotations

from typing import Any

import numpy as np


def seed(value: int | None) -> None:
    """``--seed`` を適用する。``None`` なら何もしない。"""
    if value is not None:
        np.random.seed(value)


def rand_array(size: int) -> Any:
    """``size`` 個の乱数を**一度に**生成する（PLAN.md 3.3.1）。

    1件ずつ呼んではいけない。``rand(100)`` と ``rand()`` × 100 では
    消費の形が変わり、3.3.9-3 の検査が区別する。
    """
    return np.random.rand(size)


def rand_scalar() -> float:
    """乱数を1つ引く（PLAN.md 3.3.3 の ``rand()``）。"""
    return float(np.random.rand())


def get_state() -> dict[str, Any]:
    """グローバル乱数状態を、そのまま JSON に書ける形で取り出す。

    再開（``--resume``）の状態ファイルに入れる。``pickle`` は使わない
    （PLAN.md §7.1。パッケージ名や版を変えると古い状態ファイルが読めなくなる）。
    鍵の配列は 624 個の 32 ビット整数なので、整数の一覧として**正確に**書ける。
    """
    kind, key, position, has_gauss, cached = np.random.get_state()
    return {
        "kind": str(kind),
        "key": [int(value) for value in key],
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def set_state(stored: dict[str, Any]) -> None:
    """:func:`get_state` で取り出した状態に戻す。"""
    kind = stored["kind"]
    if kind != "MT19937":
        raise ValueError(f"知らない乱数生成器の種類: {kind}")
    np.random.set_state(
        (
            kind,
            np.array(stored["key"], dtype=np.uint32),
            int(stored["position"]),
            int(stored["has_gauss"]),
            float(stored["cached_gaussian"]),
        )
    )


def state_fingerprint() -> str:
    """グローバル乱数状態の指紋。消費を検出するのに使う。"""
    import hashlib

    kind, key, position, has_gauss, cached = np.random.get_state()
    return hashlib.sha256(
        key.tobytes() + repr((kind, position, has_gauss, cached)).encode()
    ).hexdigest()[:16]


__all__ = [
    "get_state",
    "rand_array",
    "rand_scalar",
    "seed",
    "set_state",
    "state_fingerprint",
]
