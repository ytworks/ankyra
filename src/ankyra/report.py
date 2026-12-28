"""能動学習の出力ファイル（PLAN.md 3.3.8）。**ファイル名と列構成を変えない。**

| ファイル名 | 内容 |
|---|---|
| ``docked_library_iter_{i}.csv`` | 計算済み化合物の一覧（``FP`` 列は落とす） |
| ``predicted_list.csv`` | 未計算化合物の一覧（``FP`` 列は落とす）。毎サイクル上書き |
| ``lgbm_model_{i}.pkl`` | 学習に成功したサイクルの3モデルのリスト |
| ``model_result_{i}.txt`` | 学習データと検証データに対する相関係数・R2・誤差・スコアの最大最小・件数 |
| ``chart_{i}.csv`` | サイクルごとの四分位点・相関係数・件数の累積表 |
| ``activelearning.log`` | ログ |

守らなければならない細部:

- ``chart_{i}.csv`` のヘッダは
  ``q0, q25, q50, q75, q100, coeficient, n_eval, n_remain, n_lib_total``
  の**リテラル文字列**（``coeficient`` の綴りを直さない）。
- ``model_result_{i}.txt`` の ``RMSE`` は ``mean_squared_error``（**平方根を取らない**）。
  数値を変えてはいけないため、ラベルの誤りは直さない。正しい平方根の値は
  既存の行を変えずに**別の行として追加するだけ**にする。
- ``Docking`` が ``NaN`` の化合物は、相関係数などの集計から**除く**。
- 出力先のパスの連結は ``os.path.join``（3.3.8 が認めたバグ修正）。
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np

from ankyra.al.compound import Compound, csv_columns
from ankyra.io.atomic import atomic_write

#: 出力ファイル名。変えない。
DOCKED_LIBRARY_TEMPLATE: Final[str] = "docked_library_iter_{i}.csv"
PREDICTED_LIST_FILENAME: Final[str] = "predicted_list.csv"
MODEL_PICKLE_TEMPLATE: Final[str] = "lgbm_model_{i}.pkl"
MODEL_RESULT_TEMPLATE: Final[str] = "model_result_{i}.txt"
CHART_TEMPLATE: Final[str] = "chart_{i}.csv"
LOG_FILENAME: Final[str] = "activelearning.log"

#: ``chart_{i}.csv`` のヘッダ。**綴りを直さない**（``coeficient``）。
CHART_HEADER: Final[str] = "q0, q25, q50, q75, q100, coeficient, n_eval, n_remain, n_lib_total"

#: chart のデータ行の区切り。ヘッダに合わせる。
CHART_SEPARATOR: Final[str] = ", "

#: 四分位点を取るときの方法。既定に任せず明示する。
PERCENTILE_METHOD: Final[Literal["linear"]] = "linear"


def output_path(resultpath: str, template: str, cycle: int | None = None) -> str:
    """出力先のパス。``os.path.join`` を使う（3.3.8 が認めたバグ修正）。"""
    name = template if cycle is None else template.format(i=cycle)
    return os.path.join(resultpath, name)


def finite_docking(compounds: Sequence[Compound]) -> list[Compound]:
    """``Docking`` が有限な化合物だけ。``NaN`` を集計から除く（PLAN.md 3.3.8）。"""
    return [c for c in compounds if math.isfinite(c["Docking"])]


@dataclass(frozen=True)
class SetStats:
    """1つのデータ集合に対する統計。"""

    n: int
    coeficient: float
    r2: float
    #: ``mean_squared_error`` の値。**平方根を取らない**（3.3.8）。
    mse_reported_as_rmse: float
    #: 正しい平方根の値。既存の行を変えずに追加する行のためのもの。
    rmse_corrected: float
    score_min: float
    score_max: float


def compute_set_stats(compounds: Sequence[Compound]) -> SetStats:
    """相関係数・R2・誤差・スコアの最大最小・件数を出す。

    実測値と予測値が両方とも有限な組だけを使う。
    """
    usable = [c for c in finite_docking(compounds) if math.isfinite(c["Predict"])]
    if len(usable) < 2:
        return SetStats(
            n=len(usable),
            coeficient=float("nan"),
            r2=float("nan"),
            mse_reported_as_rmse=float("nan"),
            rmse_corrected=float("nan"),
            score_min=float("nan") if not usable else usable[0]["Docking"],
            score_max=float("nan") if not usable else usable[0]["Docking"],
        )

    from sklearn.metrics import mean_squared_error, r2_score

    actual = np.array([c["Docking"] for c in usable], dtype=np.float64)
    predicted = np.array([c["Predict"] for c in usable], dtype=np.float64)
    mse = float(mean_squared_error(actual, predicted))
    with np.errstate(invalid="ignore"):
        correlation = float(np.corrcoef(actual, predicted)[0, 1])
    return SetStats(
        n=len(usable),
        coeficient=correlation,
        r2=float(r2_score(actual, predicted)),
        mse_reported_as_rmse=mse,
        rmse_corrected=math.sqrt(mse),
        score_min=float(np.min(actual)),
        score_max=float(np.max(actual)),
    )


@dataclass(frozen=True)
class ChartRow:
    """``chart_{i}.csv`` の1行。"""

    q0: float
    q25: float
    q50: float
    q75: float
    q100: float
    coeficient: float
    n_eval: int
    n_remain: int
    n_lib_total: int

    def to_line(self) -> str:
        values = (
            self.q0,
            self.q25,
            self.q50,
            self.q75,
            self.q100,
            self.coeficient,
            self.n_eval,
            self.n_remain,
            self.n_lib_total,
        )
        return CHART_SEPARATOR.join(repr(v) if isinstance(v, float) else str(v) for v in values)


def make_chart_row(docked: Sequence[Compound], undocked: Sequence[Compound]) -> ChartRow:
    """計算済み化合物全体（累積）から chart の1行を作る。

    四分位点は**計算済み化合物の累積**の ``Docking`` から取る。
    同じ行の ``n_eval`` / ``n_remain`` / ``n_lib_total`` が累積値であることと整合させる。
    ``NaN`` は除く。
    """
    usable = finite_docking(docked)
    if usable:
        scores = np.array([c["Docking"] for c in usable], dtype=np.float64)
        quartiles = np.percentile(scores, [0, 25, 50, 75, 100], method=PERCENTILE_METHOD)
    else:
        quartiles = np.array([float("nan")] * 5)
    stats = compute_set_stats(docked)
    return ChartRow(
        q0=float(quartiles[0]),
        q25=float(quartiles[1]),
        q50=float(quartiles[2]),
        q75=float(quartiles[3]),
        q100=float(quartiles[4]),
        coeficient=stats.coeficient,
        n_eval=len(docked),
        n_remain=len(undocked),
        n_lib_total=len(docked) + len(undocked),
    )


def write_chart(path: str, rows: Sequence[ChartRow]) -> None:
    """``chart_{i}.csv`` を書く。

    ヘッダは :data:`CHART_HEADER` を**リテラルのまま**書く。
    pandas の ``to_csv`` に任せると、カンマの後ろの空白が列名に入ってしまう。
    """
    with atomic_write(path, newline="\n") as handle:
        handle.write(CHART_HEADER + "\n")
        for row in rows:
            handle.write(row.to_line() + "\n")


def write_records_csv(
    path: str, compounds: Sequence[Compound], *, drop: tuple[str, ...] = ("FP",)
) -> int:
    """化合物の一覧を CSV に書く。``FP`` 列は落とす（PLAN.md 3.3.8）。

    列の名前と順序は ``COMPOUND_KEYS`` 1箇所から導く。
    """
    columns = csv_columns(drop)
    with atomic_write(path, newline="\n") as handle:
        handle.write(",".join(columns) + "\n")
        for compound in compounds:
            cells = []
            for column in columns:
                value = compound[column]  # type: ignore[literal-required]
                if isinstance(value, float):
                    cells.append("" if math.isnan(value) else repr(value))
                else:
                    text = str(value)
                    if any(ch in text for ch in (",", '"', "\n")):
                        text = '"' + text.replace('"', '""') + '"'
                    cells.append(text)
            handle.write(",".join(cells) + "\n")
    return len(compounds)


def write_model_result(path: str, *, cycle: int, train: SetStats, test: SetStats) -> None:
    """``model_result_{i}.txt`` を書く。

    **``RMSE`` の行には ``mean_squared_error`` の値を書く**（平方根を取らない）。
    3.3.8 が「数値を変えてはいけないため、ラベルの誤りは直さない」と決めている。
    正しい平方根の値は ``RMSE_corrected`` という**別の行**として足す。
    """
    lines: list[str] = [f"cycle: {cycle}"]
    for label, stats in (("train", train), ("test", test)):
        lines.extend(
            [
                f"[{label}]",
                f"n: {stats.n}",
                f"coeficient: {stats.coeficient}",
                f"R2: {stats.r2}",
                # ラベルは RMSE だが値は mean_squared_error（3.3.8 の指定）
                f"RMSE: {stats.mse_reported_as_rmse}",
                # 正しい平方根の値。既存の行を変えずに追加した行
                f"RMSE_corrected: {stats.rmse_corrected}",
                f"score_min: {stats.score_min}",
                f"score_max: {stats.score_max}",
            ]
        )
    with atomic_write(path, newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def stats_to_dict(stats: SetStats) -> dict[str, Any]:
    """``--json`` の出力用。"""
    return {
        "n": stats.n,
        "coeficient": stats.coeficient,
        "r2": stats.r2,
        "rmse_reported": stats.mse_reported_as_rmse,
        "rmse_corrected": stats.rmse_corrected,
        "score_min": stats.score_min,
        "score_max": stats.score_max,
    }


__all__ = [
    "CHART_HEADER",
    "CHART_SEPARATOR",
    "CHART_TEMPLATE",
    "DOCKED_LIBRARY_TEMPLATE",
    "LOG_FILENAME",
    "MODEL_PICKLE_TEMPLATE",
    "MODEL_RESULT_TEMPLATE",
    "PREDICTED_LIST_FILENAME",
    "ChartRow",
    "SetStats",
    "compute_set_stats",
    "finite_docking",
    "make_chart_row",
    "output_path",
    "stats_to_dict",
    "write_chart",
    "write_model_result",
    "write_records_csv",
]
