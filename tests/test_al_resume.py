"""能動学習の再開（``--resume``、PLAN.md §7.1）。

**最も重要な検査は「中断して再開した実行の出力が、中断しなかった実行と
バイト単位で一致すること」である。** ただしこれが言えるのは**偽のドッキングと
偽のモデルで回したとき**に限る。実物の経路では Optuna の LightGBM Tuner が
決定的でないため、`Predict` と `Confidence` は一致しない（`docs/model.md` §3.8）。

ここで確かめるのは**状態の持ち回しが正しいこと**であって、実物のモデルの再現性では
ない。偽の部品なら決定的なので、一致しなければ再開の実装が壊れている。

ゴールデンテストと同じ固定条件を使い回す（`tests/test_golden.py`）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ankyra.al import rng
from ankyra.al.checkpoint import (
    RESUME_CRITICAL_KEYS,
    STATE_FILENAME,
    load_state,
    read_checkpoint,
    save_state,
    state_path,
)
from ankyra.al.loop import ALState, CycleReport, Deps, run_active_learning
from ankyra.errors import ErrorCode, ExitCode, UsageError
from fakes import allow_all, fake_dock, fake_surrogate_factory
from test_golden import MAX_CUTOFF, MIN_CUTOFF, SAMPLE_NUM, SEED, build_library

#: 再開の実験に使う設定。状態ファイルに入って次回と突き合わされる
SETTINGS: dict[str, Any] = {key: None for key in RESUME_CRITICAL_KEYS}
SETTINGS.update({"sample_num": SAMPLE_NUM, "seed": SEED, "nbits": 16, "degrees": 2})

#: 比較する出力ファイル（4サイクル分）。
OUTPUTS = (
    "docked_library_iter_1.csv",
    "docked_library_iter_2.csv",
    "docked_library_iter_3.csv",
    "docked_library_iter_4.csv",
    "predicted_list.csv",
    "chart_1.csv",
    "chart_2.csv",
    "chart_3.csv",
    "chart_4.csv",
    "model_result_1.txt",
    "model_result_2.txt",
    "model_result_3.txt",
    "model_result_4.txt",
)


def featurize_from_library(compounds: list[Any]) -> Any:
    """SMILES から指紋を返す関数。rdkit を使わず、作った集合から引く。

    再開の検査で確かめたいのは状態の持ち回しであって rdkit の挙動ではない。
    実物の経路（`Featurizer`）は別のテストで動かしている。
    """
    table = {c["SMILES"]: c["FP"] for c in compounds}

    def featurize(smiles: str) -> Any:
        return table[smiles]

    return featurize


def make_deps() -> Deps:
    return Deps(dock=fake_dock, surrogate_factory=fake_surrogate_factory, error_filter=allow_all)


def run_cycles(
    resultpath: Path,
    *,
    state: ALState,
    max_iter: int,
    save: bool = True,
) -> list[CycleReport]:
    """サイクルを回す。``save`` が真なら各サイクルの後に状態を書く。"""

    def checkpoint(current: ALState, report: CycleReport) -> None:
        save_state(resultpath, current, settings=SETTINGS)

    return run_active_learning(
        state,
        make_deps(),
        sample_num=SAMPLE_NUM,
        max_iter=max_iter,
        min_score_cutoff=MIN_CUTOFF,
        max_score_cutoff=MAX_CUTOFF,
        resultpath=str(resultpath),
        on_cycle_end=checkpoint if save else None,
    )


def fresh_state() -> tuple[ALState, Any]:
    """固定条件の初期状態と、SMILES から指紋を引く関数。"""
    compounds, n_initial = build_library()
    return (
        ALState(undocked=compounds, n_initial_library=n_initial),
        featurize_from_library(compounds),
    )


def read_outputs(directory: Path) -> dict[str, str]:
    return {
        name: (directory / name).read_text(encoding="utf-8")
        for name in OUTPUTS
        if (directory / name).is_file()
    }


# --------------------------------------------------------------------------
# 本題: 再開した実行は中断しなかった実行と一致する
# --------------------------------------------------------------------------
def test_resumed_run_matches_an_uninterrupted_run(tmp_path: Path) -> None:
    """**2サイクルで止めて再開した出力が、4サイクル通した出力と完全に一致する。**

    `docs/cli.md` §3.2 の主張そのものである。一致する理由は、
    3.3.6 の学習経路が乱数を消費しないこと（実測。docs/model.md §3.2）と、
    乱数状態を状態ファイルに保存して戻していることの2つ。
    """
    straight = tmp_path / "straight"
    straight.mkdir()
    state, _ = fresh_state()
    straight_reports = run_cycles(straight, state=state, max_iter=4, save=False)
    straight_ids = [[c["ID"] for c in r.partition.library] for r in straight_reports]

    # 2サイクルで止めて、別の実行として再開する
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    first_state, featurize = fresh_state()
    first_reports = run_cycles(interrupted, state=first_state, max_iter=2)
    assert len(first_reports) == 2

    # 乱数状態を壊してから読み込む（状態ファイルから戻ることを確かめる）
    rng.seed(999999)
    restored = load_state(interrupted, settings=SETTINGS, featurize=featurize)
    assert restored.cycle == 2, "2サイクル完了した状態として読めていない"
    second_reports = run_cycles(interrupted, state=restored, max_iter=4)
    assert len(second_reports) == 2, "残りの2サイクルが回っていない"

    resumed_ids = [[c["ID"] for c in r.partition.library] for r in first_reports + second_reports]
    assert resumed_ids == straight_ids, "選ばれた化合物が中断しなかった場合と違う"

    straight_files = read_outputs(straight)
    resumed_files = read_outputs(interrupted)
    assert set(straight_files) == set(OUTPUTS), "通した実行の出力が揃っていない"
    for name in OUTPUTS:
        assert resumed_files[name] == straight_files[name], f"{name} の中身が一致しない"


def test_state_is_written_after_every_cycle(tmp_path: Path) -> None:
    """状態ファイルは**1サイクルが完全に終わってから**書かれる。"""
    state, _ = fresh_state()
    seen: list[int] = []

    def checkpoint(current: ALState, report: CycleReport) -> None:
        # 手順10 まで終わっているので、報告のサイクル番号と状態の番号が一致する
        assert current.cycle == report.cycle
        seen.append(current.cycle)
        save_state(tmp_path, current, settings=SETTINGS)

    run_active_learning(
        state,
        make_deps(),
        sample_num=SAMPLE_NUM,
        max_iter=3,
        min_score_cutoff=MIN_CUTOFF,
        max_score_cutoff=MAX_CUTOFF,
        resultpath=str(tmp_path),
        on_cycle_end=checkpoint,
    )
    assert seen == [1, 2, 3]
    assert state_path(tmp_path).is_file()


def test_fingerprints_are_not_stored(tmp_path: Path) -> None:
    """``FP`` は保存しない（PLAN.md §7.1。100万件×2048ビットで 8 GB になる）。"""
    state, _ = fresh_state()
    run_cycles(tmp_path, state=state, max_iter=1)
    payload = json.loads(state_path(tmp_path).read_text(encoding="utf-8"))
    for group in ("docked", "undocked"):
        assert payload[group], f"{group} が空"
        for record in payload[group]:
            assert "FP" not in record, "指紋が保存されている"
            assert set(record) == {
                "ID",
                "SMILES",
                "Docking",
                "Predict",
                "Confidence",
                "Libname",
            }


def test_pickle_is_not_used(tmp_path: Path) -> None:
    """状態ファイルは JSON である（``pickle`` を使わない。PLAN.md §7.1）。"""
    state, _ = fresh_state()
    run_cycles(tmp_path, state=state, max_iter=1)
    text = state_path(tmp_path).read_text(encoding="utf-8")
    assert text.startswith("{"), "JSON ではない"
    json.loads(text)


def test_failed_compounds_keep_their_nan(tmp_path: Path) -> None:
    """ドッキング失敗（NaN）は JSON の null として保存し、NaN として戻す。

    JSON に NaN は書けない。`Docking` が NaN の化合物は 3.3.8 の集計から除かれる
    側なので、戻したときに NaN でなくなると集計が変わる。
    """
    import math

    compounds, n_initial = build_library()
    compounds[0]["Docking"] = float("nan")
    state = ALState(
        docked=[compounds[0]], undocked=compounds[1:], n_initial_library=n_initial, cycle=1
    )
    save_state(tmp_path, state, settings=SETTINGS)
    payload = json.loads(state_path(tmp_path).read_text(encoding="utf-8"))
    assert payload["docked"][0]["Docking"] is None, "NaN が null になっていない"

    restored = load_state(tmp_path, settings=SETTINGS, featurize=featurize_from_library(compounds))
    assert math.isnan(restored.docked[0]["Docking"]), "null が NaN に戻っていない"


# --------------------------------------------------------------------------
# 拒否する場合
# --------------------------------------------------------------------------
def test_resume_without_a_state_file_is_refused(tmp_path: Path) -> None:
    """状態ファイルが無ければ拒否する。chart から復元はしない。"""
    with pytest.raises(UsageError) as caught:
        load_state(tmp_path, settings=SETTINGS, featurize=lambda s: None)
    assert caught.value.exit_code == ExitCode.USAGE
    assert STATE_FILENAME in caught.value.message


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("nbits", 2048),
        ("degrees", 3),
        ("sample_num", 99),
        ("libpath", "別のファイル.csv"),
        ("seed", 1),
    ],
)
def test_changed_settings_refuse_the_resume(tmp_path: Path, key: str, value: Any) -> None:
    """再開の可否に効く設定が変わっていたら拒否し、**どれが変わったかを言う。**"""
    state, featurize = fresh_state()
    run_cycles(tmp_path, state=state, max_iter=1)

    changed = dict(SETTINGS)
    changed[key] = value
    with pytest.raises(UsageError) as caught:
        load_state(tmp_path, settings=changed, featurize=featurize)
    assert caught.value.exit_code == ExitCode.USAGE
    assert key in caught.value.message, "変わった項目の名前が出ていない"


def test_max_iter_and_resultpath_may_change(tmp_path: Path) -> None:
    """``--max-iter`` は変えてよい。回す回数を増やして続けるのが再開の用途である。"""
    state, featurize = fresh_state()
    run_cycles(tmp_path, state=state, max_iter=1)
    # SETTINGS に max_iter も resultpath も入っていないので、そのまま読める
    restored = load_state(tmp_path, settings=SETTINGS, featurize=featurize)
    assert restored.cycle == 1
    assert "max_iter" not in RESUME_CRITICAL_KEYS
    assert "resultpath" not in RESUME_CRITICAL_KEYS


def test_broken_state_file_is_refused(tmp_path: Path) -> None:
    """壊れた状態ファイルは拒否する（黙って最初から始めない）。"""
    state_path(tmp_path).write_text("{壊れている", encoding="utf-8")
    with pytest.raises(UsageError) as caught:
        load_state(tmp_path, settings=SETTINGS, featurize=lambda s: None)
    assert caught.value.exit_code == ExitCode.USAGE


def test_unknown_format_version_is_refused(tmp_path: Path) -> None:
    """知らない形式の版は拒否する。読み違えて別の意味に取らない。"""
    state_path(tmp_path).write_text(json.dumps({"format": 999}), encoding="utf-8")
    with pytest.raises(UsageError) as caught:
        load_state(tmp_path, settings=SETTINGS, featurize=lambda s: None)
    assert "999" in caught.value.message


@pytest.mark.parametrize(
    "field",
    [
        ("cycle",),
        ("n_restart",),
        ("n_initial_library",),
        ("docked", 0, "Docking"),
        ("undocked", 0, "Predict"),
        ("undocked", 0, "Confidence"),
        ("chart_rows", 0, "q50"),
        ("chart_rows", 0, "n_eval"),
        ("chart_rows", 0, "n_remain"),
        ("chart_rows", 0, "n_lib_total"),
        ("rng", "position"),
        ("rng", "has_gauss"),
        ("rng", "cached_gaussian"),
        ("rng", "key", 12),
        ("settings", "seed"),
        ("settings", "center", 1),
    ],
)
def test_checkpoint_rejects_boolean_numbers_before_restoring_rng(
    tmp_path: Path, field: tuple[str | int, ...]
) -> None:
    """true が 1 に等しい項目でも、状態の読み込み時点で拒否する。"""
    from ankyra.report import make_chart_row

    compounds, _ = build_library()
    state = ALState(docked=compounds[:1], undocked=compounds[1:2], cycle=1)
    state.chart_rows.append(make_chart_row(state.docked, state.undocked))
    settings = {**SETTINGS, "seed": 1, "center": [0.0, 1.0, 2.0], "is_dump": True}
    path = save_state(tmp_path, state, settings=settings)
    stored = read_checkpoint(tmp_path, settings=settings)
    assert stored["format"] == 2
    item: Any = stored
    for key in field[:-1]:
        item = item[key]
    item[field[-1]] = True
    path.write_text(json.dumps(stored), encoding="utf-8")

    before = rng.state_fingerprint()
    with pytest.raises(UsageError) as caught:
        read_checkpoint(tmp_path, settings=settings)
    assert caught.value.code == ErrorCode.RESUME_CONFIG_MISMATCH
    assert caught.value.exit_code == ExitCode.USAGE
    assert rng.state_fingerprint() == before


# --------------------------------------------------------------------------
# 乱数状態
# --------------------------------------------------------------------------
def test_rng_state_survives_a_round_trip() -> None:
    """乱数状態を JSON に通しても、続きの乱数列が同じになる。"""
    rng.seed(4242)
    rng.rand_array(7)
    stored = rng.get_state()
    expected = [rng.rand_scalar() for _ in range(5)]

    rng.seed(1)
    rng.set_state(stored)
    assert [rng.rand_scalar() for _ in range(5)] == expected


def test_rng_state_is_stored_as_integers(tmp_path: Path) -> None:
    """乱数状態は整数の一覧として正確に書く（浮動小数で劣化させない）。"""
    rng.seed(7)
    stored = rng.get_state()
    assert stored["kind"] == "MT19937"
    assert len(stored["key"]) == 624
    assert all(isinstance(value, int) for value in stored["key"])
    # JSON を通しても1ビットも変わらない
    assert json.loads(json.dumps(stored))["key"] == stored["key"]


def test_strict_json_preserves_missing_stats_and_failures(tmp_path: Path) -> None:
    import math

    from ankyra.report import make_chart_row

    compounds, _ = build_library()
    item = compounds[0]
    item["Docking"] = float("nan")
    item["Predict"] = float("inf")
    item["Confidence"] = float("-inf")
    state = ALState(
        docked=[item],
        cycle=1,
        n_restart=1,
        chart_rows=[make_chart_row([item], [])],
        failures=[{"id": item["ID"], "reason": "engine_failed", "detail": "test"}],
    )
    path = save_state(tmp_path, state, settings=SETTINGS)
    stored = json.loads(path.read_text(), parse_constant=pytest.fail)
    assert stored["chart_rows"][0]["q50"] is None
    assert stored["docked"][0]["Confidence"] is None
    loaded = load_state(tmp_path, settings=SETTINGS, featurize=featurize_from_library(compounds))
    assert math.isnan(loaded.docked[0]["Predict"]) and math.isnan(loaded.docked[0]["Confidence"])
    assert math.isnan(loaded.chart_rows[0].q50)
    assert loaded.n_restart == 1 and loaded.failures == state.failures
    assert loaded.chart_rows[0].to_line() == state.chart_rows[0].to_line()


def test_statistics_require_finite_pairs() -> None:
    from ankyra.report import compute_set_stats

    compounds, _ = build_library()
    for item, prediction in zip(
        compounds[:4], (float("nan"), float("inf"), -3.0, -4.0), strict=True
    ):
        item["Docking"] = -3.0
        item["Predict"] = prediction
    stats = compute_set_stats(compounds[:4])
    assert stats.n == 2
    assert stats.mse_reported_as_rmse == 0.5
    assert compute_set_stats(compounds[:2]).n == 0


@pytest.mark.parametrize("line", ['{"id":"A","score":null,"poses":[{"bad":1}]}', "{", "null"])
def test_progress_rejects_invalid_records(tmp_path: Path, line: str) -> None:
    from ankyra.io.results import load_progress

    path = tmp_path / "progress.jsonl"
    data = line + '\n{"id":"B","score":-1}\n'
    path.write_text(data)
    with pytest.raises(UsageError) as caught:
        load_progress(path)
    assert caught.value.code == ErrorCode.RESUME_CONFIG_MISMATCH
    assert path.read_text() == data


def test_progress_repair_is_safe_for_later_appends_and_input_subsets(tmp_path: Path) -> None:
    from ankyra.engines.base import DockOutcome
    from ankyra.io.results import ProgressStamp, append_progress, load_progress

    path = tmp_path / "progress.jsonl"
    old = ProgressStamp({"A": "CCC", "B": "CCO"}, "test")
    new = ProgressStamp({"B": "CCO", "C": "CCN"}, "test")
    append_progress(path, [DockOutcome("A", -1), DockOutcome("B", -2)], stamp=old)
    with path.open("ab") as handle:
        handle.write(b'{"id":"C","score":')
    before = path.read_bytes()
    assert list(load_progress(path, stamp=new, repair_tail=False)) == ["B"]
    assert path.read_bytes() == before
    assert list(load_progress(path, stamp=new)) == ["B"]
    append_progress(
        path, [DockOutcome("C", error="conversion", failure_reason="sdf_failed")], stamp=new
    )
    complete = load_progress(path, stamp=new)
    assert list(complete) == ["B", "C"]
    assert complete["C"].failure_reason == "sdf_failed"
    assert list(load_progress(path)) == ["A", "B", "C"]
