"""能動学習の再開（``--resume``）。PLAN.md §7.1 の設計をそのまま実装する。

初期化直後（サイクル0）と各サイクルの手順10が終わった後に書く。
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
STATE_FORMAT: Final[int] = 2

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
    "num_modes",
    "cpu_per_worker",
    "is_dump",
    "core_atom_mapping",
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
        if isinstance(value, float) and not math.isfinite(value):
            record[key] = None
        else:
            record[key] = value
    return record


def _number(value: Any) -> float:
    if value is None:
        return float("nan")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("スコアと統計には有限な数値または null が必要")
    return float(value)


def _count(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("件数と乱数状態の整数には 0 以上の整数が必要")
    return value


def _same_setting(saved: Any, wanted: Any) -> bool:
    # JSON の true と 1、false と 0 は区別する。center と size の各要素も同様。
    if isinstance(saved, list) and isinstance(wanted, list):
        return len(saved) == len(wanted) and all(
            _same_setting(left, right) for left, right in zip(saved, wanted, strict=True)
        )
    return isinstance(saved, bool) == isinstance(wanted, bool) and saved == wanted


def _record_to_compound(record: dict[str, Any], *, featurize: Any) -> Compound:
    compound: Compound = {
        "ID": str(record["ID"]),
        "SMILES": str(record["SMILES"]),
        "FP": featurize(str(record["SMILES"])),
        "Docking": _number(record["Docking"]),
        "Predict": _number(record["Predict"]),
        "Confidence": _number(record["Confidence"]),
        "Libname": str(record["Libname"]),
    }
    return compound


def _record_to_chart_row(record: dict[str, Any]) -> ChartRow:
    return ChartRow(
        q0=_number(record["q0"]),
        q25=_number(record["q25"]),
        q50=_number(record["q50"]),
        q75=_number(record["q75"]),
        q100=_number(record["q100"]),
        coeficient=_number(record["coeficient"]),
        n_eval=_count(record["n_eval"]),
        n_remain=_count(record["n_remain"]),
        n_lib_total=_count(record["n_lib_total"]),
    )


def save_state(
    resultpath: str | Path,
    state: ALState,
    *,
    settings: dict[str, Any],
    failures: list[dict[str, str]] | None = None,
) -> Path:
    """選択前の初期状態と、各サイクル終了時の状態を書き出す。"""
    target = state_path(resultpath)
    payload = {
        "format": STATE_FORMAT,
        "cycle": state.cycle,
        "n_initial_library": state.n_initial_library,
        "n_restart": state.n_restart,
        "settings": resume_settings(settings),
        "rng": get_state(),
        "chart_rows": [
            {key: value if math.isfinite(value) else None for key, value in asdict(row).items()}
            for row in state.chart_rows
        ],
        "docked": [_compound_to_record(item) for item in state.docked],
        "undocked": [_compound_to_record(item) for item in state.undocked],
        "failures": state.failures if failures is None else failures,
        # 前処理や共通骨格で落ちた分。再開後も失敗の件数を保つ
        "excluded": list(state.excluded),
    }
    with atomic_write(target) as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.write("\n")
    log.debug(
        "サイクル %d の状態を書いた（計算済み %d 件 / 未計算 %d 件）",
        state.cycle,
        len(state.docked),
        len(state.undocked),
        extra={"cycle": state.cycle, "path": str(target)},
    )
    return target


def _invalid_constant(value: str) -> None:
    raise ValueError(f"JSON の数値として無効な値: {value}")


def _validate_values(payload: dict[str, Any]) -> None:
    """dry-run でも、特徴量の計算やグローバル乱数の復元前に ID と数値を検証する。"""
    for name in ("cycle", "n_initial_library", "n_restart"):
        _count(payload[name])
    for group in ("docked", "undocked"):
        for record in payload[group]:
            if not isinstance(record["ID"], str) or not record["ID"]:
                raise ValueError("化合物の ID が不正である")
            for key in ("Docking", "Predict", "Confidence"):
                _number(record[key])
    for row in payload["chart_rows"]:
        _record_to_chart_row(row)

    rng = payload["rng"]
    # int() や NumPy 配列への変換で不正な値が整数に丸められる前に検査する。
    keys = rng["key"]
    if (
        rng["kind"] != "MT19937"
        or not isinstance(keys, list)
        or len(keys) != 624
        or any(_count(value) >= 2**32 for value in keys)
        or _count(rng["position"]) > len(keys)
        or _count(rng["has_gauss"]) > 1
        or not math.isfinite(_number(rng["cached_gaussian"]))
    ):
        raise ValueError("乱数状態が不正である")


def read_checkpoint(
    resultpath: str | Path,
    *,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """設定と形式を検査する。dry-run でも乱数や特徴量を扱わずに件数を読める。"""
    target = state_path(resultpath)
    if not target.is_file():
        raise UsageError(
            ErrorCode.RESUME_STATE_MISSING,
            f"再開するための状態ファイルが無い: {target}",
            "--resume は前回の実行が書いた状態ファイルを読む。"
            "chart_*.csv から復元はしない（文字列を経由して数値が劣化するため）。"
            "--resume を外して最初から走らせること",
        )
    try:
        payload = json.loads(target.read_text(encoding="utf-8"), parse_constant=_invalid_constant)
        if not isinstance(payload, dict):
            raise ValueError("状態の最上位は辞書でなければならない")
    except (OSError, ValueError) as error:
        raise UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            f"状態ファイルが読めない: {target}（{error}）",
            "旧版のファイルならその版で再開するか、新しい --resultpath で --resume を外して実行すること",
        ) from error

    if payload.get("format") != STATE_FORMAT:
        raise UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            f"状態ファイルの形式が {payload.get('format')} で、"
            f"この版が読めるのは {STATE_FORMAT} である",
            "以前の版を使うか、新しい --resultpath で --resume を外して実行すること",
        )

    wanted = resume_settings(settings)
    stored = payload.get("settings")
    if (
        not isinstance(stored, dict)
        or not isinstance(payload.get("rng"), dict)
        or any(
            not isinstance(payload.get(name), list)
            for name in ("docked", "undocked", "chart_rows", "excluded", "failures")
        )
    ):
        raise UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            f"状態ファイルの構造が不正である: {target}",
            "前回の状態ファイルを復元するか、新しい --resultpath で実行すること",
        )
    changed = [
        f"{key}: {stored.get(key)!r} → {wanted[key]!r}"
        for key in RESUME_CRITICAL_KEYS
        if key not in stored or not _same_setting(stored[key], wanted[key])
    ]
    if changed:
        raise UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            "前回と設定が違うので再開できない: " + " / ".join(changed),
            "同じ設定で再開するか、別の --resultpath で新しく始めること。"
            "--max-iter と --resultpath は変えてよい（回す回数を増やすのが再開の用途）",
        )

    try:
        _validate_values(payload)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            f"状態ファイルの値が不正である: {target}（{error}）",
            "前回の状態ファイルを復元するか、新しい --resultpath で実行すること",
        ) from error
    return payload


def load_state(
    resultpath: str | Path,
    *,
    settings: dict[str, Any],
    featurize: Any,
) -> ALState:
    """状態を読み、特徴量を作り直してから乱数状態を戻す。"""
    payload = read_checkpoint(resultpath, settings=settings)
    try:
        state = ALState(
            cycle=payload["cycle"],
            docked=[_record_to_compound(item, featurize=featurize) for item in payload["docked"]],
            undocked=[
                _record_to_compound(item, featurize=featurize) for item in payload["undocked"]
            ],
            chart_rows=[_record_to_chart_row(row) for row in payload["chart_rows"]],
            n_initial_library=payload["n_initial_library"],
            n_restart=payload["n_restart"],
            excluded=payload["excluded"],
            failures=payload["failures"],
        )
        if any(
            not isinstance(item, dict) or "id" not in item or "reason" not in item
            for item in [*state.excluded, *state.failures]
        ):
            raise ValueError("失敗の記録が不正である")
        set_state(payload["rng"])
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError, ValueError) as error:
        raise UsageError(
            ErrorCode.RESUME_CONFIG_MISMATCH,
            f"状態ファイルを復元できない: {state_path(resultpath)}（{error}）",
            "前回の状態ファイルを復元するか、新しい --resultpath で実行すること",
        ) from error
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
    "read_checkpoint",
    "resume_settings",
    "save_state",
    "state_path",
]
