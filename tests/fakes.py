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
from typing import Any, Final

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


#: 整数で計算するときの分母。2の冪なので float に直しても丸めが起きない。
SCALE: Final = 1 << 20


@dataclass
class FakeFoldModel:
    """偽の fold モデル。フィンガープリントの重み付き和を返すだけ。

    **計算は整数で行う。** 以前は numpy の ``@``（BLAS の行列積）を使っていたが、
    行列積の縮約順序は CPU・スレッド数・プラットフォームで変わるため、
    **同じ入力でも下位ビットが揺れる**。偽のモデルを使うゴールデンテストでも
    macOS arm64 と Linux x86_64 で2サイクル目の選択順が入れ替わり、
    同じ HEAD の CI でも合否が分かれていた。

    そこで重みと予測を整数で持ち、最後に2の冪で割って float にする。
    こうすると丸めが一切起きないので、**どの機械でもビット単位で同じ値**になる。

    **モジュールの最上位にあるので pickle できる。**
    """

    #: 整数の重み（各ビットにつき1つ）。
    weights: list[int]
    #: 整数の切片。
    offset: int
    #: 整数から float に直すときの分母（2の冪）。
    denominator: int = SCALE
    #: 重みを割る数（立っているビット数の目安）。
    divisor: int = 1

    def predict(self, data: Any) -> Any:
        rows = np.asarray(data)
        values: list[float] = []
        for row in rows:
            total = self.offset
            # **足す順序を固定する。** ビットの番号順に、整数で足す
            for index, value in enumerate(row):
                if value:
                    total += self.weights[index] // self.divisor
            values.append(total / self.denominator)
        return np.array(values, dtype=np.float64)


@dataclass
class FakeFoldTrainer:
    """偽の fold 学習器。LightGBM を呼ばない。

    **差し替えるのは fold の学習だけである。** ``train_test_split``、
    ``KFold(n_splits=3)``、平均と標準偏差、pickle の形はすべて本番と同じ経路を通る。
    そこが仕様の要だからである。

    計算は整数で行う（:class:`FakeFoldModel` の説明を参照）。
    """

    name: str = "fake-linear"

    def train_fold(self, x_fit: Any, y_fit: Any, x_valid: Any, y_valid: Any) -> FakeFoldModel:
        features = np.asarray(x_fit)
        targets = np.asarray(y_fit, dtype=np.float64)
        n_bits = int(features.shape[1]) if features.ndim == 2 else 0
        if features.size == 0 or n_bits == 0:
            return FakeFoldModel(weights=[0] * max(n_bits, 1), offset=0)

        # 目的値を整数に写す（2の冪倍して丸める）。以降は整数だけで計算する
        scaled = [round(float(value) * SCALE) for value in targets]

        # 各ビットの「立っている化合物の平均スコア」を重みにする。
        # fold ごとに違う値になり、fold 数が結果に効くことも確かめられる。
        sums = [0] * n_bits
        counts = [0] * n_bits
        for row_index in range(int(features.shape[0])):
            row = features[row_index]
            for bit in range(n_bits):
                if row[bit]:
                    sums[bit] += scaled[row_index]
                    counts[bit] += 1
        weights = [sums[bit] // max(counts[bit], 1) for bit in range(n_bits)]
        offset = sum(scaled) // len(scaled)
        # 重みをそのまま足すと値域が大きくなるので、立っているビット数で割る
        mean_count = max(1, sum(counts) // n_bits)
        return FakeFoldModel(weights=weights, offset=offset, divisor=n_bits * mean_count)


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
