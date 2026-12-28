"""エンジン共通の抽象。**エンジンは vina と unidock2 の2つだけ。**

3つめに備えた仕組みは作らない（指示書「書かないもの」）。ここにあるのは、
能動学習とドッキングコマンドの両方が同じ形でエンジンを呼べるようにするための、
最小の取り決めだけである。

設計の要点:

- **入力は化合物の一覧、出力はスコアとポーズ。** 1回の呼び出しで複数件を受ける。
  Vina は内部でプロセス並列、Uni-Dock2 は内部でバッチにする。呼ぶ側はどちらかを知らない。
- **結果は化合物 ID で引き当て、入力順に並べ直して返す。** 並列実行の完了順が
  結果の順序に漏れないようにする。これが無いと、並べ替えた途端に化合物と
  スコアの対応がずれる（PLAN.md 7.2 の「IDとの対応は必ず保つ」）。
- **化合物1件の失敗で全体を止めない。** 失敗は理由つきで記録し、残りを続ける。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class PoseScore:
    """ポーズ1つのスコア。"""

    #: 結合親和性（kcal/mol）。小さい（負に大きい）ほど良い。
    affinity: float
    #: 最良ポーズからの RMSD（下限・上限）。Vina の出力にある。
    rmsd_lb: float = 0.0
    rmsd_ub: float = 0.0
    #: 分子間・分子内エネルギー。エンジンが出さない場合は ``None``。
    inter: float | None = None
    intra: float | None = None
    inter_plus_intra: float | None = None
    unbound: float | None = None


@dataclass(frozen=True)
class DockOutcome:
    """化合物1件のドッキング結果。

    ``score`` が ``None`` なら失敗である。能動学習側ではこれを ``NaN`` として
    扱い、計算済み一覧に残す（PLAN.md §4.4 項目5）。
    """

    compound_id: str
    #: 最良（最小）の親和性。``None`` は失敗。
    score: float | None = None
    #: 全ポーズのスコア。平均・最小・最大を出すのに使う（PLAN.md 7.1）。
    poses: list[PoseScore] = field(default_factory=list)
    #: 分子内エネルギー。既存実装が取っていたので同じく出す（PLAN.md 7.1）。
    intra: float | None = None
    #: 保存したポーズファイル。``--is-dump`` が偽なら ``None``。
    pose_path: str | None = None
    #: 失敗の理由。成功なら ``None``。
    error: str | None = None
    elapsed_s: float | None = None
    failure_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.score is not None

    @property
    def affinities(self) -> list[float]:
        return [pose.affinity for pose in self.poses]

    @property
    def mean_score(self) -> float | None:
        values = self.affinities
        return sum(values) / len(values) if values else None

    @property
    def min_score(self) -> float | None:
        values = self.affinities
        return min(values) if values else None

    @property
    def max_score(self) -> float | None:
        values = self.affinities
        return max(values) if values else None

    @property
    def docking_value(self) -> float:
        """能動学習の ``Docking`` に入れる値。失敗は ``NaN``。"""
        return float("nan") if self.score is None else self.score

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.compound_id,
            "score": self.score,
            "mean_score": self.mean_score,
            "min_score": self.min_score,
            "max_score": self.max_score,
            "intra": self.intra,
            "n_poses": len(self.poses),
            "pose_path": self.pose_path,
            "error": self.error,
            "elapsed_s": self.elapsed_s,
        }


@dataclass(frozen=True)
class DockRequest:
    """ドッキング1回の依頼。"""

    #: ``(ID, 入力ファイルのパス)`` の一覧。形式はエンジンが決める
    #: （Vina は PDBQT、Uni-Dock2 は SDF）。
    compounds: list[tuple[str, Path]]
    #: 変換済みの受容体。
    receptor: Path
    #: 探索空間。
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    #: 作業ディレクトリ。中間ファイルはここに置き、呼ぶ側が掃除する。
    workdir: Path
    #: ポーズファイルを保存するか（``--is-dump``）。
    dump_poses: bool = False
    seed: int | None = None
    heavy_atoms_by_id: dict[str, int] = field(default_factory=dict)
    stop_requested: Callable[[], bool] | None = None
    #: 失敗率を監視する dock と al は、準備済みの先頭に続く分を空き枠に応じて読む。
    #: 親でのみ消費する (ID, ファイル, 重原子数) の列。上限 1.0 では None。
    remaining_compounds: Iterator[tuple[str, Path, int | None]] | None = None

    def __len__(self) -> int:
        """依頼時点で準備済みの件数。後続のイテレータは進めない。"""
        return len(self.compounds)


@runtime_checkable
class DockingEngine(Protocol):
    """エンジンの最小の取り決め。"""

    name: str

    def dock(
        self,
        request: DockRequest,
        *,
        on_progress: Callable[[DockOutcome], None] | None = None,
    ) -> list[DockOutcome]:
        """依頼された化合物をドッキングし、**入力順に**結果を返す。

        ``on_progress`` は結果が1つ確定するたびに呼ぶ（GPU のようにバッチで
        動くエンジンはバッチ単位で、その分をまとめて呼ぶ）。呼ぶ側が履歴を
        書き足すために使う。全件の完了を待ってから書くと、終了直前の中断で
        それまでの完了分が失われる。
        """
        ...

    def describe(self) -> dict[str, Any]:
        """解決後の設定。``--json`` の出力に載せる。"""
        ...


def order_by_input(
    compound_ids: Sequence[str], outcomes: Iterable[DockOutcome]
) -> list[DockOutcome]:
    """結果を入力順に並べ直す。

    並列実行の完了順やバッチの分割が、結果の順序に漏れないようにする。
    結果が返ってこなかった化合物は、理由つきの失敗として埋める
    （黙って件数が減ると、呼ぶ側で対応がずれる）。
    """
    by_id: dict[str, DockOutcome] = {}
    for outcome in outcomes:
        by_id[outcome.compound_id] = outcome
    ordered: list[DockOutcome] = []
    for compound_id in compound_ids:
        found = by_id.get(compound_id)
        if found is None:
            ordered.append(
                DockOutcome(
                    compound_id=compound_id,
                    score=None,
                    error="エンジンがこの化合物の結果を返さなかった",
                )
            )
        else:
            ordered.append(found)
    return ordered


def summarize(outcomes: Sequence[DockOutcome]) -> dict[str, object]:
    """結果全体の要約。``--json`` の出力に使う。"""
    succeeded = [o for o in outcomes if o.ok]
    scores = [o.score for o in succeeded if o.score is not None]
    finite = [s for s in scores if math.isfinite(s)]
    return {
        "n_total": len(outcomes),
        "n_succeeded": len(succeeded),
        "n_failed": len(outcomes) - len(succeeded),
        "best_score": min(finite) if finite else None,
        "mean_best_score": (sum(finite) / len(finite)) if finite else None,
        "worst_score": max(finite) if finite else None,
    }


__all__ = [
    "DockOutcome",
    "DockRequest",
    "DockingEngine",
    "PoseScore",
    "order_by_input",
    "summarize",
]
