"""能動学習の再開（``--resume``）。PLAN.md §7.1 の設計をそのまま実装する。

**書くのは1サイクルの手順10が終わった後**である（3.3.7 の10段の外側）。
サイクルの途中で落ちた場合、状態ファイルは1つ前のサイクルのままなので、
**そのサイクルを丸ごとやり直す**。ドッキングは化合物1件ごとのキャッシュから
返るので再計算にはならないが、学習はやり直す。

設計上の約束（PLAN.md §7.1）:

- **``pickle`` は使わない。** パッケージ名やフィールドを変えると古い状態ファイルが
  読めなくなる。JSON だけで書く。
- **``FP`` は保存しない。** SMILES から作り直す（100万件×2048ビットで 8 GB になる）。
  作り直すので、指紋の作り方（``--degrees`` / ``--nbits``）が変わっていたら
  再開は拒否する。
- **設定が違えば拒否する。** どの項目が変わったかを並べて出す。
- **状態ファイルが無ければ拒否する。** `chart_*.csv` を読み返して累積行を
  復元すると、浮動小数が文字列を経由して劣化する。
- **乱数状態も保存して戻す。** 実測により 3.3.6 の学習経路は乱数を消費しないので
  （docs/model.md §3.2）、戻せば中断しなかった場合と同じ選択になる。

PLAN.md §7.1 は「JSON + 小さな npz」と書いたが、**JSON だけにした**。
保存するのは乱数状態（32ビット整数 624 個）と化合物の表だけで、どちらも
整数と文字列として正確に書ける。配列を別形式で持つ理由が無い。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

from ankyra.al.compound import Compound
from ankyra.al.loop import ALState
from ankyra.al.rng import get_state, set_state
from ankyra.errors import ErrorCode, UsageError
from ankyra.io.atomic import atomic_write
from ankyra.logging_setup import get_logger
from ankyra.report import ChartRow

log = get_logger("al.checkpoint")

#: 状態ファイルの名前。出力先に置く。
STATE_FILENAME: Final[str] = "al_state.json"

#: 形式の版。読めない形式を黙って読み違えないために入れる。
STATE_FORMAT: Final[int] = 1

#: 保存する化合物の鍵（``FP`` は作り直すので入れない）。
SAVED_COMPOUND_KEYS: Final[tuple[str, ...]] = (
    "ID",
    "SMILES",
    "Docking",
    "Predict",
    "Confidence",
    "Libname",
)

#: 再開の可否に効く設定。1つでも違えば拒否する。
#: 指紋の作り方、化合物リスト、受容体、箱、エンジン、選択の件数が変われば
#: 続きとして扱えない。
RESUME_CRITICAL_KEYS: Final[tuple[str, ...]] = (
    "libpath",
    "initial_libpath",
    "restart_path",
    "pdb",
    "center",
    "size",
    "boxfile",
    "sf_name",
    "idcol",
    "degrees",
    "nbits",
    "sample_num",
    "min_score_cutoff",
    "max_score_cutoff",
    "n_repeat",
    "template_sdf",
    # 共通骨格の下限は**どの化合物が計算されるか**を変えるので、再開の可否に効く
    # （下限を変えて再開すると、旧条件で採点した結果がそのまま返っていた）
    "min_core_atoms",
    "seed",
)


def state_path(resultpath: str | Path) -> Path:
    """状態ファイルの場所。"""
    return Path(resultpath) / STATE_FILENAME


def resume_settings(values: dict[str, Any]) -> dict[str, Any]:
    """再開の可否に効く設定だけを取り出す。

    ここに入れた項目が変わったら再開は拒否される。``--max-iter`` や
    ``--resultpath`` は**入れない**（回す回数を増やして続けるのが再開の用途であり、
    出力先は状態ファイルの場所そのものだから）。
    """
    return {key: values.get(key) for key in RESUME_CRITICAL_KEYS}


def _compound_to_record(compound: Compound) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key in SAVED_COMPOUND_KEYS:
        value = compound[key]  # type: ignore[literal-required]
        # NaN は JSON で表せないので null にする（ドッキング失敗の表現）
        if isinstance(value, float) and math.isnan(value):
            record[key] = None
        else:
            record[key] = value
    return record


def _record_to_compound(record: dict[str, Any], *, featurize: Any) -> Compound:
    docking = record["Docking"]
    compound: Compound = {
        "ID": str(record["ID"]),
        "SMILES": str(record["SMILES"]),
        "FP": featurize(str(record["SMILES"])),
        "Docking": float("nan") if docking is None else float(docking),
        "Predict": float(record["Predict"]),
        "Confidence": float(record["Confidence"]),
        "Libname": str(record["Libname"]),
    }
    return compound


def save_state(
    resultpath: str | Path,
    state: ALState,
    *,
    settings: dict[str, Any],
    failures: list[dict[str, str]] | None = None,
) -> Path:
    """状態を書き出す。**1サイクルの手順10が終わった後に呼ぶ。**"""
    target = state_path(resultpath)
    payload = {
        "format": STATE_FORMAT,
        "cycle": state.cycle,
        "n_initial_library": state.n_initial_library,
        "settings": resume_settings(settings),
        "rng": get_state(),
        "chart_rows": [asdict(row) for row in state.chart_rows],
        "docked": [_compound_to_record(item) for item in state.docked],
        "undocked": [_compound_to_record(item) for item in state.undocked],
        "failures": failures or [],
        # 前処理や共通骨格で落ちた分。再開後も失敗の件数を保つ
        "excluded": list(state.excluded),
    }
    with atomic_write(target) as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    log.debug(
        "サイクル %d の状態を書いた（計算済み %d 件 / 未計算 %d 件）",
        state.cycle,
        len(state.docked),
        len(state.undocked),
        extra={"cycle": state.cycle, "path": str(target)},
    )
    return target


def load_state(
    resultpath: str | Path,
    *,
    settings: dict[str, Any],
    featurize: Any,
) -> ALState:
    """状態を読み、乱数状態を戻す。読めない・合わない場合は終了コード2で止める。"""
    target = state_path(resultpath)
    if not target.is_file():
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"再開するための状態ファイルが無い: {target}",
            "--resume は前回の実行が書いた状態ファイルを読む。"
            "chart_*.csv から復元はしない（文字列を経由して数値が劣化するため）。"
            "--resume を外して最初から走らせること",
        )
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"状態ファイルが読めない: {target}（{error}）",
            "壊れている場合は消して最初から走らせること",
        ) from error

    if payload.get("format") != STATE_FORMAT:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"状態ファイルの形式が {payload.get('format')} で、"
            f"この版が読めるのは {STATE_FORMAT} である",
            "版を揃えるか、消して最初から走らせること",
        )

    wanted = resume_settings(settings)
    stored = payload.get("settings", {})
    changed = [
        f"{key}: {stored.get(key)!r} → {wanted[key]!r}"
        for key in RESUME_CRITICAL_KEYS
        if stored.get(key) != wanted[key]
    ]
    if changed:
        raise UsageError(
            ErrorCode.CONFLICTING_ARGUMENTS,
            "前回と設定が違うので再開できない: " + " / ".join(changed),
            "同じ設定で再開するか、別の --resultpath で新しく始めること。"
            "--max-iter と --resultpath は変えてよい（回す回数を増やすのが再開の用途）",
        )

    set_state(payload["rng"])
    state = ALState(
        cycle=int(payload["cycle"]),
        docked=[_record_to_compound(item, featurize=featurize) for item in payload["docked"]],
        undocked=[_record_to_compound(item, featurize=featurize) for item in payload["undocked"]],
        chart_rows=[ChartRow(**row) for row in payload["chart_rows"]],
        n_initial_library=int(payload["n_initial_library"]),
        excluded=list(payload.get("excluded", [])),
    )
    log.info(
        "サイクル %d まで完了した状態から再開する（計算済み %d 件 / 未計算 %d 件）",
        state.cycle,
        len(state.docked),
        len(state.undocked),
        extra={
            "cycle": state.cycle,
            "n_docked": len(state.docked),
            "n_undocked": len(state.undocked),
        },
    )
    return state


__all__ = [
    "RESUME_CRITICAL_KEYS",
    "SAVED_COMPOUND_KEYS",
    "STATE_FILENAME",
    "STATE_FORMAT",
    "load_state",
    "resume_settings",
    "save_state",
    "state_path",
]
