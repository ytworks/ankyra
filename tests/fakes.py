"""テスト専用の差し替え部品（PLAN.md §4.2 の2つの差し替え口）。

**モジュールの最上位に置く。** ゴールデンテストはモデルを pickle で保存する経路も
通るので、入れ子のクラスだと pickle できない（実物の ``lightgbm.Booster`` は
pickle できるので、偽の部品もそれに合わせる必要がある）。

1. **偽のスコア関数** — ドッキングの代わり。SMILES の sha256 から決まった値を返す。
   組み込みの ``hash()`` は使わない（``PYTHONHASHSEED`` でプロセスごとに変わる）。
2. **偽のモデル** — LightGBM の学習をしない。フィンガープリントから決まった式で
   予測値を返す。これで出力CSVの数値が版やCPUに依らず固定できる。

どちらも本番経路を特別扱いしない形で差し替える（`Deps` に渡すだけ）。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ankyra.al.compound import Compound
from ankyra.al.model import EnsembleSurrogate

#: 偽のスコアの範囲（kcal/mol）。実際のドッキングの値域に似せてある。
FAKE_SCORE_LOW = -12.0
FAKE_SCORE_HIGH = -2.0

#: 小数の桁。CSV の文字列表現を機械に依らず固定するために丸める。
FAKE_SCORE_DIGITS = 3


def fake_score(smiles: str) -> float:
    """SMILES から決まったスコアを返す。

    ``hash()`` ではなく ``sha256`` を使う。組み込みの ``hash()`` は
    ``PYTHONHASHSEED`` でプロセスごとに変わるので、ゴールデンが実行ごとに変わる。
    """
    digest = hashlib.sha256(smiles.encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / 2.0**64
    return round(FAKE_SCORE_LOW + (FAKE_SCORE_HIGH - FAKE_SCORE_LOW) * unit, FAKE_SCORE_DIGITS)


def fake_dock(compounds: Sequence[Compound]) -> dict[str, float]:
    """偽のドッキング。``ID`` から スコア への対応を返す。"""
    return {compound["ID"]: fake_score(compound["SMILES"]) for compound in compounds}


@dataclass
class FakeFoldModel:
    """偽の fold モデル。フィンガープリントの重み付き和を返すだけ。

    **モジュールの最上位にあるので pickle できる。**
    """

    weights: Any
    offset: float

    def predict(self, data: Any) -> Any:
        return self.offset + np.asarray(data, dtype=np.float64) @ self.weights


@dataclass
class FakeFoldTrainer:
    """偽の fold 学習器。LightGBM を呼ばない。

    **差し替えるのは fold の学習だけである。** ``train_test_split``、
    ``KFold(n_splits=3)``、平均と標準偏差、pickle の形はすべて本番と同じ経路を通る。
    そこが仕様の要だからである。
    """

    name: str = "fake-linear"

    def train_fold(self, x_fit: Any, y_fit: Any, x_valid: Any, y_valid: Any) -> FakeFoldModel:
        features = np.asarray(x_fit, dtype=np.float64)
        targets = np.asarray(y_fit, dtype=np.float64)
        if features.size == 0:
            return FakeFoldModel(weights=np.zeros(features.shape[1]), offset=0.0)
        # 各ビットの「立っている化合物の平均スコア」を重みにする。
        # 決定的で、fold ごとに違う値になり、fold 数が結果に効くことも確かめられる。
        counts = features.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            weights = np.where(counts > 0, (features.T @ targets) / np.maximum(counts, 1), 0.0)
        offset = float(targets.mean())
        # 重みをそのまま足すと値域が大きくなるので、立っているビット数で割る
        scale = float(max(1.0, counts.mean()))
        return FakeFoldModel(weights=weights / (len(weights) * scale), offset=offset)


def fake_surrogate_factory() -> EnsembleSurrogate:
    """偽のモデルを使うアンサンブル。分割と集約は本番と同じ。"""
    return EnsembleSurrogate(trainer=FakeFoldTrainer())


def allow_all(library: list[Compound]) -> list[Compound]:
    """エラー化合物の除去をしない差し替え（RDKit を使わない経路のため）。"""
    return library


def drop_ids(*ids: str):  # type: ignore[no-untyped-def]
    """指定した ID を落とす除去関数を作る。"""
    unwanted = set(ids)

    def filter_out(library: list[Compound]) -> list[Compound]:
        return [item for item in library if item["ID"] not in unwanted]

    return filter_out


__all__ = [
    "FAKE_SCORE_DIGITS",
    "FAKE_SCORE_HIGH",
    "FAKE_SCORE_LOW",
    "FakeFoldModel",
    "FakeFoldTrainer",
    "allow_all",
    "drop_ids",
    "fake_dock",
    "fake_score",
    "fake_surrogate_factory",
]
