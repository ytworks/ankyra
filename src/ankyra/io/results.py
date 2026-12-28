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
import os
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

from ankyra.engines.base import DockOutcome, PoseScore
from ankyra.errors import ErrorCode, UsageError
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
_PROGRESS_FORMAT: Final[int] = 2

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

    そこで各行に2つの指紋を書く。

    - ``compound``: その化合物の SMILES の指紋
    - ``settings``: スコアに効く設定（受容体の**内容**、ボックス、エンジン、
      探索の強さ、ポーズ数、シード、テンプレート）の指紋

    どちらかが変わっていれば、その行は「同じ計算の結果」ではない。
    PDB を変換した場合は、変換を行わない dry-run の照合用に変換前後の
    SHA-256 も保存する。従来の format 2 の設定指紋には手を加えない。
    """

    #: ID から SMILES への対応。
    smiles_by_id: dict[str, str]
    #: スコアに効く設定の指紋（呼ぶ側が :func:`settings_fingerprint` で作る）。
    settings: str
    #: 化合物ごとに違い、結果に効くもの（テンプレートの原子対応など）。
    #: ファイル全体のハッシュでは、**どの化合物にどれが当たったか**が変わった
    #: 場合を捕まえられない（ID も SMILES も同じままなので）。
    extra_by_id: dict[str, Any] = field(default_factory=dict)
    receptor_source_sha256: str | None = None
    receptor_prepared_sha256: str | None = None

    def of(self, compound_id: str) -> dict[str, str | int]:
        extra = self.extra_by_id.get(compound_id)
        payload = {
            "smiles": self.smiles_by_id.get(compound_id, ""),
            "extra": extra,
        }
        result: dict[str, str | int] = {
            "format": _PROGRESS_FORMAT,
            "compound": _fingerprint(
                json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
            ),
            "settings": self.settings,
        }
        if self.receptor_source_sha256 is not None and self.receptor_prepared_sha256 is not None:
            result["receptor_source_sha256"] = self.receptor_source_sha256
            result["receptor_prepared_sha256"] = self.receptor_prepared_sha256
        return result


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
        "failure_reason": outcome.failure_reason,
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
        failure_reason=record.get("failure_reason"),
        elapsed_s=record.get("elapsed_s"),
    )


def _existing_progress(path: Path) -> UsageError:
    return UsageError(
        ErrorCode.CONFLICTING_ARGUMENTS,
        f"出力先に既存の進捗がある（{path}）",
        "--resume で再開するか、別の --resultpath を指定すること。"
        "既存の進捗を初期化してよい場合のみ --force を指定すること",
    )


def check_progress_paths(*paths: Path, resume: bool, force: bool) -> None:
    """設定合成後、前処理や出力先の変更より前に呼ぶ。空の履歴も保護する。"""
    if resume and force:
        raise UsageError(
            ErrorCode.CONFLICTING_ARGUMENTS,
            "--resume と --force は同時に使えない",
            "再開するには --resume、進捗を初期化するには --force だけを指定すること",
        )
    if not resume and not force:
        for path in paths:
            if path.exists() or path.is_symlink():
                raise _existing_progress(path)


def reset_progress(path: str | Path, *, force: bool = False) -> os.stat_result | None:
    """新規に排他作成したファイルだけ、作成元を確認できるよう情報を返す。"""
    if force:
        with atomic_write(path):
            pass
        return None
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("xb") as handle:
            return os.fstat(handle.fileno())
    except FileExistsError as exc:
        raise _existing_progress(target) from exc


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
                    _outcome_to_record(outcome, stamp=stamp),
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
            written += 1
        handle.flush()
    return written


def _finite_number(value: Any) -> bool:
    # JSON の true/false は Python では int の一種で math.isfinite も通ってしまう。
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_record(record: Any) -> DockOutcome:
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("id"), str)
        or "score" not in record
    ):
        raise ValueError("ID またはスコアが無い")
    if not isinstance(record.get("poses", []), list):
        raise ValueError("poses が一覧でない")
    outcome = _record_to_outcome(record)
    for value in (outcome.error, outcome.failure_reason, outcome.pose_path):
        if value is not None and not isinstance(value, str):
            raise ValueError("エラーまたはポーズのパスが文字列でない")
    for number in (outcome.score, outcome.intra, outcome.elapsed_s):
        if number is not None and not _finite_number(number):
            raise ValueError("結果には有限な数値または null が必要")
    for pose in outcome.poses:
        if pose.affinity is None or any(
            v is not None and not _finite_number(v) for v in vars(pose).values()
        ):
            raise ValueError("ポーズの数値が不正である")
    return outcome


_RESUME_HINT = "前回と同じ入力・設定で再開するか、--resume を外して別の --resultpath で実行すること"


def _check_stamp(
    stamp: ProgressStamp,
    stored: Any,
    cid: str,
    location: str,
    settings_for_prepared: Callable[[str], str] | None,
) -> ProgressStamp:
    """対象行を照合し、以降の行にも使う設定指紋を返す。"""
    if not isinstance(stored, dict) or stored.get("format") != _PROGRESS_FORMAT:
        raise UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            f"以前の形式の履歴で、設定を検証できない（{location}）",
            "以前の版で再開するか、--resume を外して新しい --resultpath で実行すること",
        )

    def mismatch(reason: str) -> UsageError:
        return UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            f"{reason}ので再開できない（{location}）",
            _RESUME_HINT,
        )

    has_hashes = "receptor_source_sha256" in stored or "receptor_prepared_sha256" in stored
    if settings_for_prepared is not None and not has_hashes:
        raise UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            f"履歴に変換前後の受容体の指紋が無く、--dry-run では照合できない（{location}）",
            "前回と同じ変換済み PDBQT または DMS を --pdb に指定するか、"
            "--dry-run を外して --resume で再開すること",
        )
    # 変換済みファイルの直接指定では、従来どおり settings 内の変換物の指紋で照合する。
    if stamp.receptor_source_sha256 is not None and has_hashes:
        if stored.get("receptor_source_sha256") != stamp.receptor_source_sha256:
            raise mismatch("変換前の受容体が前回と違う")
        prepared = stored.get("receptor_prepared_sha256")
        if not isinstance(prepared, str) or not re.fullmatch(r"[0-9a-f]{64}", prepared):
            raise mismatch("変換後の受容体の指紋が不正である")
        if settings_for_prepared is not None and stamp.receptor_prepared_sha256 is None:
            # dry-run では最初の対象行だけで設定指紋を再構成し、以降は同じ変換物を要求する。
            stamp = replace(
                stamp, settings=settings_for_prepared(prepared), receptor_prepared_sha256=prepared
            )
        if prepared != stamp.receptor_prepared_sha256:
            raise mismatch("変換後の受容体が一致しない")

    if stored.get("settings") != stamp.settings:
        raise mismatch("前回の計算と設定が違う")
    if stored.get("compound") != stamp.of(cid)["compound"]:
        raise mismatch(f"同じ ID の化合物または原子対応が前回と違う（{cid}）")
    return stamp


def load_progress(
    path: str | Path,
    *,
    stamp: ProgressStamp | None = None,
    repair_tail: bool = True,
    settings_for_prepared: Callable[[str], str] | None = None,
) -> dict[str, DockOutcome]:
    """今回の入力に対応する履歴を照合する。同一 ID は最後の結果を採用する。

    改行前に中断された末尾の JSON だけは無視する。次の追記と連結しないよう、
    すべての検査が済んでから末尾を直す。dry-run は repair_tail=False で読む。
    PDB の dry-run は settings_for_prepared に保存済みの変換物の SHA-256 から
    設定指紋を作る関数を渡す。実際の変換物の再照合は本実行で行う。
    """
    if settings_for_prepared is not None:
        if stamp is None or stamp.receptor_source_sha256 is None:
            raise ValueError("受容体の暫定照合には変換前の指紋が必要")
        repair_tail = False
    target = Path(path)
    if not target.is_file():
        return {}

    completed: dict[str, DockOutcome] = {}
    truncate_at: int | None = None
    needs_newline = False
    with target.open("rb") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            needs_newline = not line.endswith(b"\n")
            try:
                record = json.loads(line.decode("utf-8"))
                outcome = _validate_record(record)
            except (TypeError, ValueError, OverflowError) as exc:
                if needs_newline and isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
                    truncate_at = handle.tell() - len(line)
                    log.warning("履歴の末尾が途切れているので %d 行目を無視する", lineno)
                    break
                raise UsageError(
                    ErrorCode.RESUME_CONFIG_MISMATCH,
                    f"履歴 {target} の {lineno} 行目が不正である（{exc}）",
                    _RESUME_HINT,
                ) from exc

            cid = outcome.compound_id
            if stamp is not None:
                if cid not in stamp.smiles_by_id:
                    continue
                stamp = _check_stamp(
                    stamp,
                    record.get("input"),
                    cid,
                    f"{target} の {lineno} 行目",
                    settings_for_prepared,
                )
            completed[cid] = outcome

    if repair_tail and truncate_at is not None:
        with target.open("r+b") as handle:
            handle.truncate(truncate_at)
    elif repair_tail and needs_newline:
        with target.open("ab") as handle:
            handle.write(b"\n")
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
    "check_progress_paths",
    "load_progress",
    "reset_progress",
    "settings_fingerprint",
    "split_remaining",
    "write_dock_results",
]
