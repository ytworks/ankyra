"""エンジンの抽象、Vina の出力解析、プロセス並列、結果ファイルの単体テスト（段階3）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ankyra.engines.base import (
    DockOutcome,
    PoseScore,
    order_by_input,
    summarize,
)
from ankyra.engines.vina import (
    VINA_DEFAULT_EXHAUSTIVENESS,
    VINA_DEFAULT_NUM_MODES,
    VinaSettings,
    build_command,
    parse_vina_output,
)
from ankyra.io.results import (
    DOCK_RESULT_COLUMNS,
    append_progress,
    load_progress,
    split_remaining,
    write_dock_results,
)
from ankyra.parallel.cpu import (
    default_workers,
    logical_cpu_count,
    map_unordered,
    physical_cpu_count,
)

#: 実機の vina 1.2.7 が書いた出力そのまま（docs/engines.md §1.5）。
REAL_VINA_OUTPUT = """MODEL 1
REMARK VINA RESULT:    -7.460      0.000      0.000
REMARK INTER + INTRA:         -10.163
REMARK INTER:                  -9.859
REMARK INTRA:                  -0.304
REMARK UNBOUND:                -0.304
REMARK SMILES O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@@H]21
ROOT
ATOM      1  C   UNL     1       2.147  -0.461  -0.075  1.00  0.00    +0.012 C
ENDROOT
TORSDOF 5
ENDMDL
MODEL 2
REMARK VINA RESULT:    -6.277      1.182      1.471
REMARK INTER + INTRA:          -8.600
REMARK INTER:                  -8.296
REMARK INTRA:                  -0.304
REMARK UNBOUND:                -0.304
ENDMDL
MODEL 3
REMARK VINA RESULT:    -5.808      2.234      2.958
REMARK INTER:                  -7.500
ENDMDL
"""


# --------------------------------------------------------------------------
# Vina の出力解析
# --------------------------------------------------------------------------
def test_parse_real_output() -> None:
    poses = parse_vina_output(REAL_VINA_OUTPUT)
    assert len(poses) == 3
    first = poses[0]
    assert first.affinity == -7.460
    assert first.rmsd_lb == 0.0
    assert first.rmsd_ub == 0.0
    assert first.inter == -9.859
    assert first.intra == -0.304
    assert first.inter_plus_intra == -10.163
    assert first.unbound == -0.304


def test_parse_keeps_pose_order() -> None:
    poses = parse_vina_output(REAL_VINA_OUTPUT)
    assert [p.affinity for p in poses] == [-7.460, -6.277, -5.808]


def test_parse_handles_missing_labels() -> None:
    """一部のラベルが無くても落ちない。"""
    poses = parse_vina_output(REAL_VINA_OUTPUT)
    assert poses[2].inter == -7.500
    assert poses[2].intra is None


def test_parse_empty_and_garbage() -> None:
    assert parse_vina_output("") == []
    assert parse_vina_output("MODEL 1\nENDMDL\n") == []
    assert parse_vina_output("でたらめな内容\n") == []


def test_mean_min_max(tmp_path: Path) -> None:
    """平均・最小・最大を出す（PLAN.md 7.1）。"""
    poses = parse_vina_output(REAL_VINA_OUTPUT)
    outcome = DockOutcome(
        compound_id="X", score=min(p.affinity for p in poses), poses=poses, intra=poses[0].intra
    )
    assert outcome.min_score == -7.460
    assert outcome.max_score == -5.808
    assert outcome.mean_score == pytest.approx((-7.460 + -6.277 + -5.808) / 3)
    assert outcome.intra == -0.304


# --------------------------------------------------------------------------
# コマンドの組み立て
# --------------------------------------------------------------------------
def test_build_command_uses_independent_arguments() -> None:
    """exhaustiveness / num_modes / cpu は独立した引数である（PLAN.md 7.1）。"""
    command = build_command(
        binary="vina",
        receptor=Path("r.pdbqt"),
        ligand=Path("l.pdbqt"),
        out=Path("o.pdbqt"),
        center=(1.0, 2.0, 3.0),
        size=(20.0, 21.0, 22.0),
        settings=VinaSettings(exhaustiveness=16, num_modes=5, cpu_per_worker=2),
        seed=7,
    )
    pairs = dict(zip(command[1::2], command[2::2], strict=False))
    assert pairs["--exhaustiveness"] == "16"
    assert pairs["--num_modes"] == "5"
    assert pairs["--cpu"] == "2"
    assert pairs["--seed"] == "7"
    assert pairs["--center_x"] == "1.0"
    assert pairs["--size_y"] == "21.0"


def test_build_command_omits_seed_when_absent() -> None:
    command = build_command(
        binary="vina",
        receptor=Path("r"),
        ligand=Path("l"),
        out=Path("o"),
        center=(0.0, 0.0, 0.0),
        size=(1.0, 1.0, 1.0),
        settings=VinaSettings(),
        seed=None,
    )
    assert "--seed" not in command


def test_vina_defaults_match_the_binary() -> None:
    """実機の --help で確認した既定値（docs/engines.md §1.3）。"""
    assert VINA_DEFAULT_EXHAUSTIVENESS == 8
    assert VINA_DEFAULT_NUM_MODES == 9


# --------------------------------------------------------------------------
# 入力順への並べ直し
# --------------------------------------------------------------------------
def test_order_by_input_restores_the_input_order() -> None:
    """並列実行の完了順が結果の順序に漏れないこと（PLAN.md 7.2）。"""
    finished_out_of_order = [
        DockOutcome(compound_id="C", score=-3.0),
        DockOutcome(compound_id="A", score=-1.0),
        DockOutcome(compound_id="B", score=-2.0),
    ]
    ordered = order_by_input(["A", "B", "C"], finished_out_of_order)
    assert [o.compound_id for o in ordered] == ["A", "B", "C"]
    assert [o.score for o in ordered] == [-1.0, -2.0, -3.0]


def test_order_by_input_fills_missing_with_failures() -> None:
    """黙って件数が減ると、呼ぶ側で対応がずれる。"""
    ordered = order_by_input(["A", "B"], [DockOutcome(compound_id="A", score=-1.0)])
    assert len(ordered) == 2
    assert ordered[1].compound_id == "B"
    assert ordered[1].ok is False
    assert ordered[1].error


def test_summarize() -> None:
    outcomes = [
        DockOutcome(compound_id="A", score=-8.0, poses=[PoseScore(affinity=-8.0)]),
        DockOutcome(compound_id="B", score=-6.0, poses=[PoseScore(affinity=-6.0)]),
        DockOutcome(compound_id="C", score=None, error="失敗"),
    ]
    summary = summarize(outcomes)
    assert summary["n_total"] == 3
    assert summary["n_succeeded"] == 2
    assert summary["n_failed"] == 1
    assert summary["best_score"] == -8.0
    assert summary["worst_score"] == -6.0


def test_failed_outcome_becomes_nan() -> None:
    """失敗は NaN として計算済み一覧に残る（PLAN.md §4.4 項目5）。"""
    import math

    assert math.isnan(DockOutcome(compound_id="A", score=None).docking_value)


# --------------------------------------------------------------------------
# プロセス並列
# --------------------------------------------------------------------------
def _double(value: int) -> int:
    return value * 2


def _with_kwargs(value: int, *, offset: int) -> int:
    return value + offset


def test_cpu_counts() -> None:
    assert logical_cpu_count() >= 1
    assert 1 <= physical_cpu_count() <= logical_cpu_count()
    assert default_workers() == physical_cpu_count()


def test_map_unordered_runs_everything() -> None:
    results = map_unordered(_double, [(n,) for n in range(10)], workers=4)
    assert sorted(results) == [n * 2 for n in range(10)]


def test_map_unordered_passes_keyword_arguments() -> None:
    results = map_unordered(_with_kwargs, [(1, {"offset": 10})], workers=1)
    assert results == [11]


def test_map_unordered_empty() -> None:
    assert map_unordered(_double, [], workers=4) == []


def test_map_unordered_single_worker_avoids_processes() -> None:
    assert map_unordered(_double, [(3,)], workers=1) == [6]


# --------------------------------------------------------------------------
# 結果ファイル
# --------------------------------------------------------------------------
def test_write_dock_results(tmp_path: Path) -> None:
    poses = parse_vina_output(REAL_VINA_OUTPUT)
    outcomes = [
        DockOutcome(compound_id="A", score=-7.46, poses=poses, intra=-0.304),
        DockOutcome(compound_id="B", score=None, error="vina が失敗した"),
    ]
    path = tmp_path / "results.csv"
    assert write_dock_results(path, outcomes, smiles_by_id={"A": "CCO", "B": "CC"}) == 2

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(DOCK_RESULT_COLUMNS)
    assert lines[1].startswith("A,CCO,-7.46,")
    # 失敗は Docking 列が空欄になる（能動学習側で NaN として読む）
    assert lines[2].startswith("B,CC,,")


def test_write_dock_results_quotes_commas(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    write_dock_results(path, [DockOutcome(compound_id="A", score=None, error="失敗, 理由は不明")])
    assert '"失敗, 理由は不明"' in path.read_text(encoding="utf-8")


def test_progress_round_trip(tmp_path: Path) -> None:
    poses = parse_vina_output(REAL_VINA_OUTPUT)
    path = tmp_path / "progress.jsonl"
    append_progress(path, [DockOutcome(compound_id="A", score=-7.46, poses=poses)])
    append_progress(path, [DockOutcome(compound_id="B", score=None, error="失敗")])

    loaded = load_progress(path)
    assert set(loaded) == {"A", "B"}
    assert loaded["A"].score == -7.46
    assert len(loaded["A"].poses) == 3
    assert loaded["B"].ok is False


def test_progress_tolerates_a_truncated_last_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """書いている最中に落ちた場合、最後の行が切れている。そこで止まらないこと。"""
    path = tmp_path / "progress.jsonl"
    append_progress(path, [DockOutcome(compound_id="A", score=-7.0)])
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"id": "B", "score": -6')  # 途中で切れた行

    loaded = load_progress(path)
    assert set(loaded) == {"A"}, "読める行だけ使う"


def test_progress_later_lines_win(tmp_path: Path) -> None:
    """やり直した結果を優先する。"""
    path = tmp_path / "progress.jsonl"
    append_progress(path, [DockOutcome(compound_id="A", score=None, error="1回目は失敗")])
    append_progress(path, [DockOutcome(compound_id="A", score=-7.0)])
    assert load_progress(path)["A"].score == -7.0


def test_progress_missing_file(tmp_path: Path) -> None:
    assert load_progress(tmp_path / "absent.jsonl") == {}


def test_split_remaining_keeps_order() -> None:
    completed = {"B": DockOutcome(compound_id="B", score=-5.0)}
    remaining, done = split_remaining(["A", "B", "C"], completed)
    assert remaining == ["A", "C"]
    assert [o.compound_id for o in done] == ["B"]


def test_progress_is_valid_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "progress.jsonl"
    append_progress(
        path,
        [DockOutcome(compound_id="A", score=-7.0), DockOutcome(compound_id="B", score=-6.0)],
    )
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    for line in lines:
        json.loads(line)


def test_process_pool_does_not_use_fork() -> None:
    """スレッドがある状態での fork は子プロセスのデッドロックを招く。

    Python 3.12 はそれを DeprecationWarning で警告する。本ツールは OpenMP の
    スレッド数を設定して動くので、RDKit や numpy を触った後は必ずスレッドがある。
    """
    from ankyra.parallel.cpu import safe_context

    assert safe_context().get_start_method() in ("forkserver", "spawn")


def test_map_unordered_emits_no_fork_warning() -> None:
    import warnings

    import numpy  # noqa: F401 - スレッドを持つ状態を作るために読み込む
    from rdkit import Chem

    Chem.MolFromSmiles("CCO")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        map_unordered(_double, [(1,), (2,)], workers=2)
    messages = [str(w.message) for w in caught]
    assert not [m for m in messages if "fork()" in m], messages


def test_stop_drains_only_submitted_cpu_tasks() -> None:
    seen: list[int] = []
    results = map_unordered(
        _double,
        [(n,) for n in range(20)],
        workers=2,
        on_result=seen.append,
        stop_requested=lambda: bool(seen),
    )
    assert seen == results
    assert sorted(results) == [0, 2]


def test_single_worker_stops_before_advancing_the_input() -> None:
    from collections.abc import Iterator

    seen: list[int] = []

    def tasks() -> Iterator[tuple[int]]:
        yield (3,)
        pytest.fail("停止後の入力を前処理した")

    assert map_unordered(
        _double, tasks(), workers=1, on_result=seen.append, stop_requested=lambda: bool(seen)
    ) == [6]


@pytest.mark.parametrize("workers", [1, 2])
def test_cpu_rechecks_stop_after_preparing_the_next_input(workers: int) -> None:
    from collections.abc import Iterator

    stopped = False

    def tasks() -> Iterator[tuple[int]]:
        nonlocal stopped
        yield (3,)
        stopped = True
        yield (4,)
        pytest.fail("停止後の入力を前処理した")

    assert map_unordered(_double, tasks(), workers=workers, stop_requested=lambda: stopped) == [6]
