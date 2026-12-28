"""能動学習の本体（PLAN.md 3.3.7）。**1サイクルの処理順序を変えない。**

```
1. 化合物の選択（3.3.3）
2. ドッキング計算（選ばれた化合物）
3. 計算済み化合物に追加
4. 外れ値を除いて予測モデルを学習（3.3.5, 3.3.6）
5. 未計算化合物の予測値・不確実性を更新
6. 計算済み化合物の予測値・不確実性を更新
7. 検証用データの予測値を更新
8. 結果ファイルの出力
9. モデルの保存
10. 学習結果の詳細出力
```

**特に 5→6→7 の順序と、計算済み化合物に対しても毎サイクル予測を上書きする点を変えない。**

手順7は手順6と同じ値を書き直すだけに見える。実際そうである（検証用データは
`train_test_split` がリストをスライスして作るので、計算済み化合物と**同じ辞書
オブジェクト**を指している）。観測できる効果は ``model_result`` の統計だけである。
それでも順序は変えないし、手順7を「何もしていない」として削除してもいけない。

各手順は小さな関数に分け、実行順を記録する。順序の制約を実行時に守らせるため
（並べ替えても例外は出ないので、テストでしか捕まえられない）。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ankyra.al import rng
from ankyra.al.compound import Compound, stack_fingerprints
from ankyra.al.model import EnsembleSurrogate, split_training_data, training_subset
from ankyra.al.sampling import ErrorFilter, Partition, n_sample_for_cycle, select
from ankyra.logging_setup import get_logger
from ankyra.report import (
    CHART_TEMPLATE,
    DOCKED_LIBRARY_TEMPLATE,
    MODEL_PICKLE_TEMPLATE,
    MODEL_RESULT_TEMPLATE,
    PREDICTED_LIST_FILENAME,
    ChartRow,
    compute_set_stats,
    make_chart_row,
    output_path,
    write_chart,
    write_model_result,
    write_records_csv,
)

log = get_logger("al.loop")

#: 1サイクルの手順の名前。**この順序が不変条件である。**
CYCLE_STEPS: tuple[str, ...] = (
    "1:select",
    "2:dock",
    "3:append_docked",
    "4:filter_and_train",
    "5:predict_undocked",
    "6:predict_docked",
    "7:predict_test",
    "8:write_results",
    "9:save_model",
    "10:write_training_detail",
)

#: ドッキングを行う関数。化合物を受け、``ID`` から ``Docking`` への対応を返す。
DockFunction = Callable[[Sequence[Compound]], dict[str, float]]

#: 予測モデルを作る関数。毎サイクル新しく作る（毎サイクル学習し直すため）。
SurrogateFactory = Callable[[], EnsembleSurrogate]


class CycleStopped(Exception):
    """前処理・ドッキングの途中停止。未確定分は学習や状態保存に進めない。"""


@dataclass
class Deps:
    """差し替え口をまとめたもの。**本番経路に ``if テスト中`` を書かないため。**"""

    dock: DockFunction
    surrogate_factory: SurrogateFactory
    error_filter: ErrorFilter
    #: 実行した手順の記録。順序の検査に使う。
    trace: list[str] = field(default_factory=list)


@dataclass
class ALState:
    """サイクルをまたいで持ち越す状態。"""

    #: 完了したサイクル番号（開始時は 0）。
    cycle: int = 0
    #: 計算済み化合物。**単調に増える。一覧からは消さない。**
    docked: list[Compound] = field(default_factory=list)
    #: 未計算化合物（疑似コードの ``base``）。
    undocked: list[Compound] = field(default_factory=list)
    #: 検証用データ。毎サイクル作り直す。計算済み化合物と**同じ辞書を指す**。
    test_set: list[Compound] = field(default_factory=list)
    #: chart の累積行。
    chart_rows: list[ChartRow] = field(default_factory=list)
    #: 初期化合物リストの件数（1サイクル目の件数に効く）。
    n_initial_library: int = 0
    #: --restart-path から取り込んだ件数。再開時も最初の値を使う。
    n_restart: int = 0
    #: エンジンが返した失敗の詳細。Docking の NaN だけでは原因を復元できない。
    failures: list[dict[str, str]] = field(default_factory=list)
    #: 前処理や共通骨格で落ちた化合物。**再開後も件数を保つため状態に持つ。**
    excluded: list[dict[str, str]] = field(default_factory=list)

    @property
    def n_lib_total(self) -> int:
        return len(self.docked) + len(self.undocked)


@dataclass(frozen=True)
class CycleReport:
    """1サイクルの結果。"""

    cycle: int
    partition: Partition
    n_docked_now: int
    n_trained_on: int
    trained: bool
    training_failures: list[str]
    train_stats: Any
    test_stats: Any
    outputs: dict[str, str]
    #: fold ごとの探索の試行数。少なければ打ち切られた疑いがある。
    trials_per_fold: list[int] = field(default_factory=list)
    #: 探索が時間上限で打ち切られた可能性があるか。
    budget_fired: bool = False


def run_cycle(
    state: ALState,
    deps: Deps,
    *,
    cycle: int,
    sample_num: int,
    min_score_cutoff: float,
    max_score_cutoff: float,
    resultpath: str,
) -> CycleReport:
    """1サイクルを回す。**手順の順序を変えない。**"""
    deps.trace.clear()

    # ---- 1. 化合物の選択 ----------------------------------------------
    deps.trace.append(CYCLE_STEPS[0])
    # **1サイクル目は初期化合物リストを全件計算する。**
    # 3.3.3 の選択式に任せると、確信度順の枠に主リストの化合物が入ってきて
    # 初期リストが一部しか計算されない（12件の主リスト＋初期8件、`--sample-num 2` の
    # 初回10件に初期化合物が5件しか入らない例が報告された）。
    # `--initial-libpath` の契約は「初回に必ず全件」なので、初期リストは選択式を
    # 通さずに**無条件で含め**、残りの枠を選択式で埋める（オーナーの決定）。
    # 選択式そのもの（`select`）は疑似コードのまま変えない。
    forced, candidates = _split_initial(state, cycle)
    n_sample = sample_num if forced else n_sample_for_cycle(cycle, sample_num, 0)
    # 乱数を引くのはここだけ（3.3.3 の rand() 1回）。
    # 全件を選ぶ分岐では疑似コードが rand() を呼ばないので、こちらも引かない。
    rand_value = 0.0 if n_sample >= len(candidates) else rng.rand_scalar()
    partition = select(candidates, n_sample, rand_value, error_filter=deps.error_filter)
    if forced:
        partition = _prepend_forced(partition, forced, error_filter=deps.error_filter)
    if partition.n_dropped:
        log.info(
            "エラー化合物を %d 件除いた（選ばれた %d 件のうち）",
            partition.n_dropped,
            partition.n_dropped + len(partition.library),
            extra={"n_dropped": partition.n_dropped},
        )

    # ---- 2. ドッキング計算 --------------------------------------------
    deps.trace.append(CYCLE_STEPS[1])
    scores = deps.dock(partition.library)

    # ---- 3. 計算済み化合物に追加 --------------------------------------
    deps.trace.append(CYCLE_STEPS[2])
    # 停止した場合は選択前の一覧を残し、確定分だけを進捗から集計する。
    state.undocked = partition.base
    for compound in partition.library:
        compound["Docking"] = float(scores.get(compound["ID"], float("nan")))
    state.docked.extend(partition.library)

    # ---- 4. 外れ値を除いて学習 ----------------------------------------
    deps.trace.append(CYCLE_STEPS[3])
    evaluated = training_subset(
        state.docked, min_cutoff=min_score_cutoff, max_cutoff=max_score_cutoff
    )
    train_set, test_set = split_training_data(evaluated)
    state.test_set = test_set
    surrogate = deps.surrogate_factory()
    trained = False
    if train_set:
        import numpy as np

        trained = surrogate.fit(
            stack_fingerprints(train_set),
            np.array([c["Docking"] for c in train_set], dtype=np.float64),
        )
    else:
        reason = "スコアの範囲内にある学習データが 0 件のため、学習を見送った"
        surrogate.failures.append(reason)
        log.warning(reason, extra={"cycle": cycle, "n_rows": 0})

    # ---- 5. 未計算化合物の予測を更新 ----------------------------------
    deps.trace.append(CYCLE_STEPS[4])
    _update_predictions(state.undocked, surrogate)

    # ---- 6. 計算済み化合物の予測を更新 --------------------------------
    deps.trace.append(CYCLE_STEPS[5])
    _update_predictions(state.docked, surrogate)

    # ---- 7. 検証用データの予測を更新 ----------------------------------
    # 手順6と同じ値を書き直すだけである（検証用データは計算済み化合物と同じ
    # 辞書オブジェクトを指す）。観測できる効果は model_result の統計だけだが、
    # **順序は変えないし、削除してもいけない。**
    deps.trace.append(CYCLE_STEPS[6])
    _update_predictions(state.test_set, surrogate)

    # ---- 8. 結果ファイルの出力 ----------------------------------------
    deps.trace.append(CYCLE_STEPS[7])
    docked_path = output_path(resultpath, DOCKED_LIBRARY_TEMPLATE, cycle)
    predicted_path = output_path(resultpath, PREDICTED_LIST_FILENAME)
    chart_path = output_path(resultpath, CHART_TEMPLATE, cycle)
    write_records_csv(docked_path, state.docked)
    write_records_csv(predicted_path, state.undocked)
    state.chart_rows.append(make_chart_row(state.docked, state.undocked))
    write_chart(chart_path, state.chart_rows)

    # ---- 9. モデルの保存 ----------------------------------------------
    deps.trace.append(CYCLE_STEPS[8])
    model_path = output_path(resultpath, MODEL_PICKLE_TEMPLATE, cycle)
    if trained:
        surrogate.save(model_path)
    else:
        # 上書き実行や中断したサイクルの再実行で、同じ番号の古いモデルを残さない。
        Path(model_path).unlink(missing_ok=True)

    # ---- 10. 学習結果の詳細出力 ---------------------------------------
    deps.trace.append(CYCLE_STEPS[9])
    train_stats = compute_set_stats(train_set)
    test_stats = compute_set_stats(state.test_set)
    result_path = output_path(resultpath, MODEL_RESULT_TEMPLATE, cycle)
    write_model_result(result_path, cycle=cycle, train=train_stats, test=test_stats)

    state.cycle = cycle
    log.info(
        "サイクル %d 完了: 計算済み %d 件、未計算 %d 件、学習に使った %d 件",
        cycle,
        len(state.docked),
        len(state.undocked),
        len(train_set),
        extra={
            "cycle": cycle,
            "n_docked": len(state.docked),
            "n_undocked": len(state.undocked),
            "n_trained_on": len(train_set),
        },
    )
    return CycleReport(
        cycle=cycle,
        partition=partition,
        n_docked_now=len(partition.library),
        n_trained_on=len(train_set),
        trained=trained,
        training_failures=list(surrogate.failures),
        # 探索が打ち切られた可能性と fold ごとの試行数を**結果に残す**。
        # ログだけでは、標準出力の JSON しか読まない呼び出し側が
        # 「この数値が再現する条件で出たのか」を判断できない（docs/cli.md §3）。
        trials_per_fold=list(getattr(surrogate.trainer, "trials_per_fold", [])),
        budget_fired=bool(getattr(surrogate.trainer, "budget_fired", False)),
        train_stats=train_stats,
        test_stats=test_stats,
        outputs={
            "docked_library": docked_path,
            "predicted_list": predicted_path,
            "chart": chart_path,
            **({"model": model_path} if trained else {}),
            "model_result": result_path,
        },
    )


def _split_initial(state: ALState, cycle: int) -> tuple[list[Compound], list[Compound]]:
    """1サイクル目に無条件で計算する分と、選択式にかける分に分ける。

    初期化合物リストは `undocked` の**先頭**に置かれている
    （`[*initial, *main]` の順で作る）。1サイクル目はまだ何も取り出していないので、
    先頭の `n_initial_library` 件がそれである。
    2サイクル目以降、および初期リストが無い場合は分けない。
    """
    if cycle != 1 or state.n_initial_library <= 0:
        return [], state.undocked
    count = min(state.n_initial_library, len(state.undocked))
    return state.undocked[:count], state.undocked[count:]


def _prepend_forced(
    chosen: Partition, forced: list[Compound], *, error_filter: ErrorFilter
) -> Partition:
    """無条件に計算する分を、選択結果の**前**に足す。

    エラー化合物の除去（3.3.4）は初期リストにも効かせる。計算に投げられない
    化合物を無条件に投げる意味は無く、除いた件数は選択側と合わせて数える。
    """
    from dataclasses import replace

    kept = error_filter(forced)
    dropped = len(forced) - len(kept)
    return replace(
        chosen,
        library=[*kept, *chosen.library],
        n_dropped=chosen.n_dropped + dropped,
    )


def _update_predictions(compounds: list[Compound], surrogate: EnsembleSurrogate) -> None:
    """予測値と不確実性を書き戻す。

    **同じ辞書オブジェクトを書き換える。** 複製を作ると、手順5→6→7 の
    予測の伝播が静かに壊れる（何のテストも落ちない）。
    """
    if not compounds or not surrogate.models:
        return
    mean, spread = surrogate.predict(stack_fingerprints(compounds))
    if len(mean) != len(compounds):
        raise AssertionError(f"予測の件数が合わない: {len(mean)} 対 {len(compounds)}")
    for compound, value, deviation in zip(compounds, mean, spread, strict=True):
        compound["Predict"] = float(value)
        compound["Confidence"] = float(deviation)


def run_active_learning(
    state: ALState,
    deps: Deps,
    *,
    sample_num: int,
    max_iter: int,
    min_score_cutoff: float,
    max_score_cutoff: float,
    resultpath: str,
    on_cycle_end: Callable[[ALState, CycleReport], None] | None = None,
) -> list[CycleReport]:
    """サイクルを ``max_iter`` 回まわす。

    ``on_cycle_end`` は**1サイクルが完全に終わってから**呼ばれる
    （3.3.7 の10段の外側）。再開のための状態を書くのに使う。
    サイクルの途中で落ちれば呼ばれないので、そのサイクルは次回やり直しになる
    （PLAN.md §7.1）。
    """
    reports: list[CycleReport] = []
    for cycle in range(state.cycle + 1, max_iter + 1):
        if not state.undocked:
            log.info("未計算の化合物が無くなったのでサイクル %d で止める", cycle)
            break
        try:
            report = run_cycle(
                state,
                deps,
                cycle=cycle,
                sample_num=sample_num,
                min_score_cutoff=min_score_cutoff,
                max_score_cutoff=max_score_cutoff,
                resultpath=resultpath,
            )
        except CycleStopped:
            break
        reports.append(report)
        if on_cycle_end is not None:
            on_cycle_end(state, report)
    return reports


__all__ = [
    "CYCLE_STEPS",
    "ALState",
    "CycleReport",
    "Deps",
    "DockFunction",
    "SurrogateFactory",
    "run_active_learning",
    "run_cycle",
]
