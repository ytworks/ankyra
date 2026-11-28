"""結果ファイルの読み書きと、再開用の状態管理（PLAN.md 6.2）。

**再開は「化合物1件ごとの状態」で持つ。** 1行1件の JSON（JSON Lines）に追記する。

この形にする理由:

- **追記だけなので、途中で落ちても壊れない。** 最後の行が途中で切れていたら
  その行だけ捨てればよい（読む側でそう扱う）。
- 既に終わった化合物を引き当てるのに、全体を読み直す必要がない。
- `--resume` で完了分を再計算しないという要求（6.2）に、そのまま応えられる。

一方、人が見る・次の工程が読む結果は CSV で出す。こちらは**原子的に書き換える**
（一時ファイルに書いて差し替える）ので、読み手が中途半端な内容を見ることがない。
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Final

from ankyra.engines.base import DockOutcome, PoseScore
from ankyra.io.atomic import atomic_write
from ankyra.logging_setup import get_logger

log = get_logger("io.results")

#: ドッキング結果 CSV の列。順序を変えない（次の工程が位置で読む可能性があるため）。
DOCK_RESULT_COLUMNS: Final[tuple[str, ...]] = (
    "ID",
    "SMILES",
    "Docking",
    "mean_score",
    "min_score",
    "max_score",
    "intra",
    "n_poses",
    "pose_path",
    "error",
)

#: 化合物1件ごとの状態を追記するファイル名。
PROGRESS_FILENAME: Final[str] = "progress.jsonl"

#: ドッキング結果の CSV のファイル名。
DOCK_RESULT_FILENAME: Final[str] = "docking_results.csv"


def _csv_cell(value: Any) -> str:
    """CSV の1セル。``None`` は空欄、``NaN`` は空欄にする。"""
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return repr(value)
    return str(value)


def _quote(text: str) -> str:
    """CSV の引用。カンマ・引用符・改行を含むときだけ囲む。"""
    if any(ch in text for ch in (",", '"', "\n", "\r")):
        return '"' + text.replace('"', '""') + '"'
    return text


def write_dock_results(
    path: str | Path,
    outcomes: Sequence[DockOutcome],
    *,
    smiles_by_id: dict[str, str] | None = None,
) -> int:
    """ドッキング結果を CSV に書く。原子的に差し替える。

    ``Docking`` 列には最良スコアを入れ、**失敗は空欄**にする。
    能動学習側ではこれを ``NaN`` として読む（PLAN.md §4.4 項目5）。

    Returns:
        書いた行数。
    """
    smiles = smiles_by_id or {}
    with atomic_write(path, newline="\n") as handle:
        handle.write(",".join(DOCK_RESULT_COLUMNS) + "\n")
        for outcome in outcomes:
            row = {
                "ID": outcome.compound_id,
                "SMILES": smiles.get(outcome.compound_id, ""),
                "Docking": outcome.score,
                "mean_score": outcome.mean_score,
                "min_score": outcome.min_score,
                "max_score": outcome.max_score,
                "intra": outcome.intra,
                "n_poses": len(outcome.poses),
                "pose_path": outcome.pose_path,
                "error": outcome.error,
            }
            handle.write(
                ",".join(_quote(_csv_cell(row[column])) for column in DOCK_RESULT_COLUMNS) + "\n"
            )
    return len(outcomes)


# --------------------------------------------------------------------------
# 再開用の状態
# --------------------------------------------------------------------------
def _outcome_to_record(outcome: DockOutcome) -> dict[str, Any]:
    return {
        "id": outcome.compound_id,
        "score": outcome.score,
        "intra": outcome.intra,
        "pose_path": outcome.pose_path,
        "error": outcome.error,
        "elapsed_s": outcome.elapsed_s,
        "poses": [
            {
                "affinity": pose.affinity,
                "rmsd_lb": pose.rmsd_lb,
                "rmsd_ub": pose.rmsd_ub,
                "inter": pose.inter,
                "intra": pose.intra,
                "inter_plus_intra": pose.inter_plus_intra,
                "unbound": pose.unbound,
            }
            for pose in outcome.poses
        ],
    }


def _record_to_outcome(record: dict[str, Any]) -> DockOutcome:
    return DockOutcome(
        compound_id=str(record["id"]),
        score=record.get("score"),
        poses=[PoseScore(**pose) for pose in record.get("poses", [])],
        intra=record.get("intra"),
        pose_path=record.get("pose_path"),
        error=record.get("error"),
        elapsed_s=record.get("elapsed_s"),
    )


def append_progress(path: str | Path, outcomes: Iterable[DockOutcome]) -> int:
    """化合物1件ごとの状態を追記する。

    追記だけなので、途中で落ちても既に書いた行は無事である。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        for outcome in outcomes:
            handle.write(
                json.dumps(_outcome_to_record(outcome), ensure_ascii=False, sort_keys=True) + "\n"
            )
            written += 1
        handle.flush()
    return written


def load_progress(path: str | Path) -> dict[str, DockOutcome]:
    """追記された状態を読む。``ID`` から結果への対応を返す。

    **最後の行が途中で切れていたら、その行だけ捨てる。** 書いている最中に落ちた
    場合にそうなる。ここで止まると再開できなくなるので、警告だけ出して続ける。
    同じ ID が複数回あれば、後の行で上書きする（やり直した結果を優先する）。
    """
    target = Path(path)
    if not target.is_file():
        return {}

    completed: dict[str, DockOutcome] = {}
    broken = 0
    with target.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                broken += 1
                continue
            if not isinstance(record, dict) or "id" not in record:
                broken += 1
                continue
            outcome = _record_to_outcome(record)
            completed[outcome.compound_id] = outcome
    if broken:
        log.warning(
            "再開用の状態に読めない行が %d 行あったので捨てた（書き込み中に落ちた痕跡）",
            broken,
            extra={"broken_lines": broken},
        )
    return completed


def split_remaining(
    compound_ids: Sequence[str], completed: dict[str, DockOutcome]
) -> tuple[list[str], list[DockOutcome]]:
    """まだ計算していない化合物と、既に終わっている結果に分ける。

    **順序を保つ。** 入力順が結果の順序に効くため（PLAN.md 7.2）。
    """
    remaining = [cid for cid in compound_ids if cid not in completed]
    done = [completed[cid] for cid in compound_ids if cid in completed]
    return remaining, done


__all__ = [
    "DOCK_RESULT_COLUMNS",
    "DOCK_RESULT_FILENAME",
    "PROGRESS_FILENAME",
    "append_progress",
    "load_progress",
    "split_remaining",
    "write_dock_results",
]
