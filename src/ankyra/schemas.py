"""主要コマンドの入出力のスキーマ（レビュー [21]）。

README の設計前提は「設定と出力のすべてに JSON Schema がある」だが、
登録されていたのは `box` / `common` / `doctor` / `run_manifest` の4つだけで、
**`dock` / `al` / `prep` の要求も返却値も自己検査できなかった。**

ここで定義するのは次の2種類である。

- **引数のスキーマ**: `cli.py` の parser から**自動生成する**。手で書くと必ず
  実物とずれるので、実際に受け付ける引数名から作る（`ankyra schema dock_arguments`）。
- **結果のスキーマ**: 正常終了と部分失敗の両方を表せる形で手で定義する
  （`ankyra schema dock_result` / `al_result` / `prep_result`）。
  こちらは「呼び出し側が何を読めるか」の約束なので、実装から導出せずに明示する。

結果のスキーマは**追加のキーを許す**（`extra="allow"`）。出力に項目を足すことは
呼び出し側を壊さないが、スキーマで禁じると足せなくなる。逆に、ここに書いた
キーが消えたらテストが落ちる。
"""

from __future__ import annotations

import argparse
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field


class ResultModel(BaseModel):
    """結果のスキーマの共通設定。知らないキーは許す（上で説明した理由）。"""

    model_config = ConfigDict(extra="allow")


class FailedCompound(ResultModel):
    """失敗した化合物1件。"""

    id: str = Field(description="化合物 ID")
    reason: str = Field(description="失敗の種類を表す安定した識別子")
    detail: str | None = Field(default=None, description="人間向けの説明")
    smiles: str | None = Field(default=None, description="分かる場合の SMILES")


class DockSummary(ResultModel):
    """ドッキングの要約。失敗だけだった場合も形は変わらない。"""

    n_total: int
    n_succeeded: int
    n_failed: int
    best_score: float | None = Field(description="最良スコア。1件も成功しなければ null")
    worst_score: float | None = None
    mean_best_score: float | None = None


class ReceptorInfo(ResultModel):
    path: str
    format: str
    source: str
    tool: str | None = None
    from_cache: bool = False


class BoxInfo(ResultModel):
    center: list[float] = Field(min_length=3, max_length=3)
    size: list[float] = Field(min_length=3, max_length=3)


class DockResult(ResultModel):
    """``ankyra dock --json`` の出力。

    **終了コード0（全件成功）と3（一部失敗）で形は同じ。** 失敗の有無は
    `n_failed` と `failed` で見る。これを分けないのは、呼び出し側が
    1つの形だけを扱えるようにするためである。
    """

    engine: str = Field(description="vina か unidock2")
    engine_settings: dict[str, Any] | None = Field(
        description="解決後のエンジン設定。再開で全件済みならエンジンを立てないので null"
    )
    receptor: ReceptorInfo
    box: BoxInfo
    reference: dict[str, Any] | None = Field(default=None, description="テンプレートの情報")
    n_input: int
    failure_rate_exceeded: bool
    n_unprocessed: int
    n_docked: int
    n_failed: int
    n_resumed: int
    summary: DockSummary
    failed: list[FailedCompound]
    output: dict[str, str] = Field(description="書いたファイルの場所")


class SetStats(ResultModel):
    """学習・検証の統計。未定義の値は null になる（`NaN` は出さない）。"""

    n: int
    coeficient: float | None = Field(description="相関係数。綴りは既存実装のまま")
    r2: float | None = None
    rmse_reported: float | None = Field(
        default=None, description="`model_result` の `RMSE` 行と同じ値（平方根を取らない）"
    )
    rmse_corrected: float | None = None
    score_min: float | None = None
    score_max: float | None = None


class CycleResult(ResultModel):
    """能動学習の1サイクル。"""

    cycle: int
    n_docked_now: int
    n_trained_on: int
    n_dropped_by_error_filter: int
    trained: bool = Field(description="偽なら学習できず、予測は前のサイクルのまま")
    training_failures: list[str]
    trials_per_fold: list[int] = Field(description="fold ごとの完了試行数")
    budget_fired: bool = Field(description="真なら時間上限で打ち切られた可能性がある")
    train: SetStats
    test: SetStats
    outputs: dict[str, str] = Field(description="成果物のパス。model は trained が真のときのみ含む")


class AlResult(ResultModel):
    """``ankyra al --json`` の出力。"""

    engine: str
    engine_settings: dict[str, Any] | None = Field(
        description=(
            "解決後のエンジン設定。`dock` と同じ鍵が入る。"
            "1件も計算しなかった場合（全件が再開済み、全件が除外された、など）は null。"
            "`vina` なら `seed_is_auto` で自動シードかどうかが分かる"
        )
    )
    n_cycles: int
    failure_rate_exceeded: bool = Field(description="今回確定した結果の失敗率が上限を超えたか")
    stopped_cycle: int | None = Field(description="上限超過で中断したサイクル番号。完走時は null")
    n_unprocessed: int = Field(description="中断したサイクル内の未確定件数。完走時は0")
    n_docked: int = Field(description="計算済みの件数。**失敗も含む**")
    n_scored: int = Field(description="スコアが付いた件数。成功の判断はこちらで行う")
    n_failed: int
    failed: list[FailedCompound]
    n_undocked: int = Field(description="未選択分を含む残件数。中断時の確定分は除く")
    n_initial_library: int
    n_restart: int
    resumed_from_cycle: int | None = Field(description="再開した場合、どのサイクルまで済んでいたか")
    cycles: list[CycleResult]


class PrepReceptorResult(ResultModel):
    """``ankyra prep receptor`` の出力。

    必須項目を宣言する。何も必須にしないと空の ``{}`` まで適合してしまい、
    呼び出し側の自己検査にならない。
    """

    receptor: ReceptorInfo
    n_targets: int


class PrepLigandsResult(ResultModel):
    """``ankyra prep ligands`` の出力。"""

    n_input: int
    failure_rate_exceeded: bool
    n_unprocessed: int
    n_prepared: int
    n_failed: int
    failed: list[FailedCompound]
    output: dict[str, Any] = Field(description="`paths` は ID から書いたファイルへの対応")


class DryRunResult(ResultModel):
    """``--dry-run`` の出力。**本番の結果とは別の形である。**

    計算していないので `summary` も `failed` も無い。代わりに解決後の設定と
    対象件数、実行予定の外部コマンド、所要時間の見積りが入る。
    形が違うものを同じスキーマで表すと、どちらでもない中間の形が通ってしまう。
    """

    dry_run: bool = Field(description="常に真")
    settings: dict[str, Any] = Field(description="解決後の設定")
    n_targets: int = Field(description="計算対象の件数")
    n_resumed: int | None = Field(default=None, description="dock の再開時に再計算しない件数")
    receptor_check: str | None = Field(
        default=None, description="pending_conversion の場合は受容体の変換結果を本実行で再照合する"
    )
    planned_commands: list[list[str]] = Field(description="実行予定の外部コマンド")
    estimated_seconds: float | None = Field(description="所要時間の見積り。分からなければ null")
    estimate_reason: str | None = Field(
        default=None, description="見積りの根拠、または算出できない理由"
    )


#: 結果のスキーマ。`ankyra schema <名前>` で出せる。
RESULT_MODELS: Final[dict[str, type[BaseModel]]] = {
    "dock_result": DockResult,
    "al_result": AlResult,
    "prep_receptor_result": PrepReceptorResult,
    "prep_ligands_result": PrepLigandsResult,
    "dry_run_result": DryRunResult,
}


def arguments_schema(parser: argparse.ArgumentParser, *, title: str) -> dict[str, Any]:
    """parser が実際に受け付ける引数から JSON Schema を作る。

    **手で書かない。** 引数の表は `cli.py` にあり、手で写すと必ずずれる。
    ここでは argparse の情報（dest・型・既定値・説明・選択肢）をそのまま写す。

    既定値は書かない。本ツールは引数の既定値をすべて ``None`` にしてあり
    （「指定されていない」と区別するため）、実際の既定値は各コマンドの処理側に
    ある。スキーマに ``None`` を既定として書くと誤解を招く。
    """
    from ankyra.cli import NON_CONFIGURABLE

    type_names: dict[Any, str] = {int: "integer", float: "number", str: "string"}
    properties: dict[str, Any] = {}
    required = parser.get_default("required_values") or ()
    for action in parser._actions:  # argparse は公開 API を持たない
        dest = action.dest
        if dest in NON_CONFIGURABLE or dest == "help":
            continue
        entry: dict[str, Any] = {}
        if action.help:
            entry["description"] = action.help
        if action.choices:
            entry["enum"] = sorted(str(choice) for choice in action.choices)
        elif isinstance(action, argparse._StoreTrueAction | argparse._StoreFalseAction):
            entry["type"] = "boolean"
        elif action.nargs in (None, "?"):
            entry["type"] = type_names.get(action.type, "string")
        else:
            entry["type"] = "array"
            entry["items"] = {"type": type_names.get(action.type, "string")}
            if isinstance(action.nargs, int):
                entry["minItems"] = action.nargs
                entry["maxItems"] = action.nargs
        if "type" in entry and dest not in required:
            entry["type"] = [entry["type"], "null"]
            if dest == "failure_rate_min_samples":
                entry["minimum"] = 1
            if dest in ("sample_num", "max_iter"):
                entry["minimum"] = 0
            if dest == "max_failure_rate":
                entry.update(minimum=0, maximum=1)
            if dest in ("gpus", "batch_size"):
                entry["type"].append("integer")
                entry["minimum"] = 0 if dest == "gpus" else 1
        if "enum" in entry and dest not in required:
            entry["enum"].append(None)
        properties[dest] = entry

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": title,
        "type": "object",
        "description": (
            "このコマンドが受け付ける項目。--config のファイルにも同じ名前で書ける。"
            "既定値は各コマンドのヘルプを参照"
        ),
        "properties": properties,
        "additionalProperties": False,
    }


__all__ = [
    "RESULT_MODELS",
    "AlResult",
    "BoxInfo",
    "CycleResult",
    "DockResult",
    "DockSummary",
    "DryRunResult",
    "FailedCompound",
    "PrepLigandsResult",
    "PrepReceptorResult",
    "ReceptorInfo",
    "SetStats",
    "arguments_schema",
]
