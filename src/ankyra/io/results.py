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

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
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
@dataclass(frozen=True)
class ProgressStamp:
    """「この結果がどの入力から出たのか」を1行ごとに刻むためのもの。

    **ID だけで完了を判定してはいけない。** 同じ ID のまま SMILES を差し替えて
    ``--resume`` すると、別の化合物のスコアが終了コード0で返る（レビューで実際に
    `A,CCO` のスコア -2.547 が `A,c1ccccc1` の行に入った）。受容体・ボックス・
    エンジンを変えた場合も同じで、古いスコアがそのまま使われる。

    そこで各行に2つを書く。

    - ``compound``: その化合物の SMILES の指紋
    - ``settings``: スコアに効く設定（受容体の**内容**、ボックス、エンジン、
      探索の強さ、ポーズ数、シード、テンプレート）の指紋

    どちらかが変わっていれば、その行は「同じ計算の結果」ではない。
    """

    #: ID から SMILES への対応。
    smiles_by_id: dict[str, str]
    #: スコアに効く設定の指紋（呼ぶ側が :func:`settings_fingerprint` で作る）。
    settings: str
    #: 化合物ごとに違い、結果に効くもの（テンプレートの原子対応など）。
    #: ファイル全体のハッシュでは、**どの化合物にどれが当たったか**が変わった
    #: 場合を捕まえられない（ID も SMILES も同じままなので）。
    extra_by_id: dict[str, Any] = field(default_factory=dict)

    def of(self, compound_id: str) -> dict[str, str]:
        extra = self.extra_by_id.get(compound_id)
        payload = {
            "smiles": self.smiles_by_id.get(compound_id, ""),
            "extra": extra,
        }
        return {
            "compound": _fingerprint(
                json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
            ),
            "settings": self.settings,
        }


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def settings_fingerprint(values: dict[str, Any]) -> str:
    """スコアに効く設定の指紋。

    **ファイルはパスではなく内容で見る。** 同じパスの受容体を別の構造に
    差し替えて再開した場合も捕まえる必要があるため、呼ぶ側は内容のハッシュを
    値として入れる。
    """
    return _fingerprint(json.dumps(values, sort_keys=True, ensure_ascii=False, default=str))


def _outcome_to_record(
    outcome: DockOutcome, *, stamp: ProgressStamp | None = None
) -> dict[str, Any]:
    record: dict[str, Any] = {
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
    if stamp is not None:
        # **この結果がどの入力から出たのか**を一緒に残す。ID だけで突き合わせると、
        # 同じ ID で中身を差し替えて再開したときに別の化合物のスコアを返す
        record["input"] = stamp.of(outcome.compound_id)
    return record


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


def append_progress(
    path: str | Path, outcomes: Iterable[DockOutcome], *, stamp: ProgressStamp | None = None
) -> int:
    """化合物1件ごとの状態を追記する。

    追記だけなので、途中で落ちても既に書いた行は無事である。

    ``stamp`` を渡すと、各行に**その結果がどの入力から出たのか**（化合物の SMILES と
    スコアに効く設定の指紋）を書く。:func:`load_progress` がこれを突き合わせる。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        for outcome in outcomes:
            handle.write(
                json.dumps(
                    _outcome_to_record(outcome, stamp=stamp), ensure_ascii=False, sort_keys=True
                )
                + "\n"
            )
            written += 1
        handle.flush()
    return written


def load_progress(
    path: str | Path, *, stamp: ProgressStamp | None = None
) -> dict[str, DockOutcome]:
    """追記された状態を読む。``ID`` から結果への対応を返す。

    **最後の行が途中で切れていたら、その行だけ捨てる。** 書いている最中に落ちた
    場合にそうなる。ここで止まると再開できなくなるので、警告だけ出して続ける。
    同じ ID が複数回あれば、後の行で上書きする（やり直した結果を優先する）。

    ``stamp`` を渡すと、各行に書かれた入力の指紋と突き合わせる。**合わない行が
    1つでもあれば、終了コード2で止める。** 黙って再計算したり、古いスコアを
    返したりしない（どちらも呼び出し側が誤りに気づけない）。

    Raises:
        UsageError: 記録された入力が今回の入力と違う場合。
    """
    target = Path(path)
    if not target.is_file():
        return {}

    completed: dict[str, DockOutcome] = {}
    broken = 0
    changed_compounds: list[str] = []
    changed_settings = False
    missing_stamp = 0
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
            if stamp is not None:
                stored = record.get("input")
                if not isinstance(stored, dict):
                    missing_stamp += 1
                else:
                    expected = stamp.of(outcome.compound_id)
                    if stored.get("settings") != expected["settings"]:
                        changed_settings = True
                    elif stored.get("compound") != expected["compound"]:
                        changed_compounds.append(outcome.compound_id)
            completed[outcome.compound_id] = outcome

    if stamp is not None and (changed_settings or changed_compounds or missing_stamp):
        from ankyra.errors import ErrorCode, UsageError

        if changed_settings:
            message = "前回の計算と設定が違うので再開できない（受容体・ボックス・エンジン・探索の強さ・シードのいずれか）"
            hint = (
                "同じ設定で再開するか、別の --resultpath で新しく始めること。"
                "古いスコアをそのまま返すと、どの条件で計算した値なのか分からなくなる"
            )
        elif changed_compounds:
            shown = " / ".join(changed_compounds[:10])
            more = (
                f"（ほか {len(changed_compounds) - 10} 件）" if len(changed_compounds) > 10 else ""
            )
            message = f"同じ ID の化合物が前回と違うので再開できない: {shown}{more}"
            hint = (
                "ID は結果を化合物に戻す鍵なので、中身を変えたら別の --resultpath を使うこと。"
                "このまま再開すると別の化合物のスコアがその行に入る"
            )
        else:
            message = f"入力の記録が無い行が {missing_stamp} 行ある（この版より前に書かれた状態）"
            hint = "--resume を外して最初から走らせるか、別の --resultpath を使うこと"
        raise UsageError(ErrorCode.CONFLICTING_ARGUMENTS, message, hint)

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
    "ProgressStamp",
    "append_progress",
    "load_progress",
    "settings_fingerprint",
    "split_remaining",
    "write_dock_results",
]
