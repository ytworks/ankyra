"""能動学習の失敗率判定と、中断サイクルの再開を CLI から検査する。"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

from ankyra.al import loop
from ankyra.cli import main
from ankyra.engines import vina
from ankyra.engines.base import DockOutcome
from ankyra.errors import ExitCode
from ankyra.prep import ligand
from ankyra.schemas import AlResult

FIXTURES = Path(__file__).parent / "fixtures"


def al_args(tmp_path: Path, count: int, sample: int, cycles: int = 1) -> list[str]:
    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\n" + "".join(f"C{i},CCO\n" for i in range(count)))
    return [
        "al",
        "--libpath",
        str(library),
        "--pdb",
        str(FIXTURES / "receptor.prepared.pdbqt"),
        "--boxfile",
        str(FIXTURES / "box.csv"),
        "--resultpath",
        str(tmp_path / "out"),
        "--sample-num",
        str(sample),
        "--max-iter",
        str(cycles),
        "--workers",
        "1",
        "--seed",
        "42",
        "--nbits",
        "32",
        # 偽のスコアは範囲外にし、完了サイクルでも重い探索は行わない。
        "--min-score-cutoff",
        "-1",
        "--no-cache",
        "--json",
    ]


def mock_vina(monkeypatch: pytest.MonkeyPatch, fail_at: set[int]) -> list[str]:
    """Vina を呼ぶ順番で失敗を指定する。再開しても呼び出し履歴を保つ。"""
    calls: list[str] = []

    def dock(cid: str, *args: Any, **kwargs: Any) -> DockOutcome:
        calls.append(cid)
        if len(calls) in fail_at:
            return DockOutcome(cid, error="engine failure")
        return DockOutcome(cid, -3.0)

    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", dock)
    monkeypatch.setattr(ligand, "to_pdbqt", lambda item: "test")
    return calls


def partial_run(argv: list[str], *extra: str) -> AlResult:
    stdout = io.StringIO()
    assert main([*argv, *extra], stdout=stdout) == ExitCode.PARTIAL
    result = AlResult.model_validate_json(stdout.getvalue())
    assert result.n_cycles == len(result.cycles)
    assert result.n_failed == len(result.failed) == len({item.id for item in result.failed})
    return result


def progress_ids(out: Path) -> list[str]:
    rows = (out / "docking_progress.jsonl").read_text().splitlines()
    ids = [str(json.loads(row)["id"]) for row in rows]
    assert len(ids) == len(set(ids)), "再開で同じ ID の履歴が重複した"
    return ids


def assert_counts(
    result: AlResult, *, docked: int, scored: int, failed: int, undocked: int
) -> None:
    assert result.n_docked == docked
    assert result.n_scored == scored
    assert result.n_failed == failed
    assert result.n_undocked == undocked


def assert_interrupted(result: AlResult, out: Path, cycle: int, left: int) -> None:
    assert result.failure_rate_exceeded
    assert result.stopped_cycle == cycle
    assert result.n_unprocessed == left
    assert json.loads((out / "al_state.json").read_text())["cycle"] == cycle - 1
    for name in (
        "docked_library_iter_{}.csv",
        "chart_{}.csv",
        "model_result_{}.txt",
        "lgbm_model_{}.pkl",
    ):
        assert not (out / name.format(cycle)).exists()


def test_initial_fingerprint_failure_is_reported_but_does_not_stop_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = al_args(tmp_path, count=2, sample=2)
    with (tmp_path / "lib.csv").open("a") as handle:
        handle.write("bad,not_smiles\n")
    calls = mock_vina(monkeypatch, set())
    done = partial_run(argv, "--max-failure-rate", "0")
    assert_counts(done, docked=2, scored=2, failed=1, undocked=0)
    assert done.failed[0].reason == "unreadable_smiles"
    assert done.stopped_cycle is None and not done.failure_rate_exceeded
    assert len(calls) == 2 and progress_ids(tmp_path / "out") == calls


def test_selection_failure_stops_without_docking_or_duplicate_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = al_args(tmp_path, count=4, sample=3, cycles=2)
    library = tmp_path / "lib.csv"
    library.write_text(library.read_text().replace("CCO", "[Zn+2]"))
    out = tmp_path / "out"
    calls = mock_vina(monkeypatch, set())
    stopped = partial_run(argv, "--max-failure-rate", "0")
    assert_interrupted(stopped, out, cycle=1, left=2)
    assert stopped.n_cycles == 0
    assert_counts(stopped, docked=0, scored=0, failed=1, undocked=3)
    (excluded,) = progress_ids(out)
    assert stopped.failed[0].id == excluded and stopped.failed[0].reason == "disallowed_element"

    # 既定の上限 1.0 なら、全件が除外されてもサイクルは完了する。
    resumed = partial_run(argv, "--resume")
    assert resumed.resumed_from_cycle == 0 and resumed.n_cycles == 2
    assert resumed.stopped_cycle is None and not resumed.failure_rate_exceeded
    assert resumed.n_unprocessed == 0
    assert_counts(resumed, docked=0, scored=0, failed=4, undocked=0)
    assert [c.n_dropped_by_error_filter for c in resumed.cycles] == [3, 1]
    assert len(progress_ids(out)) == 4 and not calls


def test_conversion_failure_is_reused_and_restart_scores_do_not_dilute_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    restart = tmp_path / "restart.csv"
    restart.write_text("ID,SMILES,Docking\nR,CCN,-4.0\n")
    argv = [*al_args(tmp_path, count=4, sample=3, cycles=2), "--restart-path", str(restart)]
    out = tmp_path / "out"
    calls = mock_vina(monkeypatch, set())
    converted: list[str] = []

    def convert(item: ligand.PreparedLigand) -> str:
        converted.append(item.id)
        if len(converted) == 1:
            raise ValueError("test conversion failure")
        return "test"

    monkeypatch.setattr(ligand, "to_pdbqt", convert)
    stopped = partial_run(argv, "--max-failure-rate", "0.75", "--failure-rate-min-samples", "1")
    assert_interrupted(stopped, out, cycle=1, left=2)
    assert not calls and progress_ids(out) == [converted[0]]
    # 変換に失敗した化合物は計算済み一覧に残る。再開用 CSV の1件だけが成功済み。
    assert_counts(stopped, docked=2, scored=1, failed=1, undocked=3)
    assert stopped.failed[0].reason == ligand.DropReason.PDBQT_FAILED

    done = partial_run(argv, "--resume", "--max-failure-rate", "0")
    assert done.stopped_cycle is None and not done.failure_rate_exceeded
    assert_counts(done, docked=5, scored=4, failed=1, undocked=0)
    assert done.failed[0].id == converted[0] and converted.count(converted[0]) == 1
    assert len(calls) == 3 and progress_ids(out) == [converted[0], *calls]


def test_repeated_stops_reuse_partial_history_and_count_only_new_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 初回の対象は主リストから3件と初期リストの1件。再開でもこの枠を保つ。
    initial = tmp_path / "initial.csv"
    initial.write_text("ID,SMILES\nI,CCN\n")
    argv = [*al_args(tmp_path, count=6, sample=3, cycles=2), "--initial-libpath", str(initial)]
    out = tmp_path / "out"
    calls = mock_vina(monkeypatch, {2, 3})
    with monkeypatch.context() as patch:
        patch.setattr(loop, "training_subset", lambda *a, **kw: pytest.fail("未完のサイクルで学習"))
        first = partial_run(argv, "--max-failure-rate", "0")
    assert_interrupted(first, out, cycle=1, left=2)
    assert first.n_cycles == 0 and first.resumed_from_cycle is None
    assert_counts(first, docked=2, scored=1, failed=1, undocked=5)
    assert len(calls) == 2 and progress_ids(out) == calls
    assert calls[0] == "I" and first.n_initial_library == 1
    assert first.failed[0].id == calls[1]
    before = {p: p.stat().st_mtime_ns for p in out.iterdir()}
    preview = io.StringIO()
    assert main([*argv, "--resume", "--dry-run"], stdout=preview) == ExitCode.OK
    plan = json.loads(preview.getvalue())
    assert plan["n_targets"] == 5 and plan["n_first_cycle"] == 2
    assert {p: p.stat().st_mtime_ns for p in out.iterdir()} == before

    # 今回は1件中1件失敗。前回の2件まで母数に入れると 2/3 で止まらない。
    second = partial_run(
        argv, "--resume", "--max-failure-rate", "0.8", "--failure-rate-min-samples", "1"
    )
    assert_interrupted(second, out, cycle=1, left=1)
    assert second.n_cycles == 0 and second.resumed_from_cycle == 0
    assert_counts(second, docked=3, scored=1, failed=2, undocked=4)
    assert len(calls) == 3 and progress_ids(out) == calls

    # 過去の失敗は終了コードと集計に残るが、今回の判定には入らない。
    for expected_cycles in ([1, 2], []):
        done = partial_run(argv, "--resume", "--max-failure-rate", "0")
        assert [c.cycle for c in done.cycles] == expected_cycles
        assert done.stopped_cycle is None and not done.failure_rate_exceeded
        assert done.n_unprocessed == 0
        assert_counts(done, docked=7, scored=5, failed=2, undocked=0)
        assert {f.id for f in done.failed} == set(calls[1:3])
        assert len(calls) == 7 and progress_ids(out) == calls
    with (out / "docked_library_iter_2.csv").open() as handle:
        assert [row["ID"] for row in csv.DictReader(handle)] == calls


def test_limit_accumulates_across_cycles_but_resumes_at_last_complete_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = al_args(tmp_path, count=8, sample=3, cycles=3)
    out = tmp_path / "out"
    calls = mock_vina(monkeypatch, {1, 4})
    stopped = partial_run(argv, "--max-failure-rate", "0.3", "--failure-rate-min-samples", "5")
    assert_interrupted(stopped, out, cycle=2, left=1)
    assert [c.cycle for c in stopped.cycles] == [1]
    assert_counts(stopped, docked=5, scored=3, failed=2, undocked=3)
    assert len(calls) == 5 and progress_ids(out) == calls
    first = out / "docked_library_iter_1.csv"
    mtime = first.stat().st_mtime_ns
    before = {p: p.stat().st_mtime_ns for p in out.iterdir()}
    for extra in ([], ["--dry-run"]):
        # 第2サイクルの失敗がある。第1サイクルまでを正常終了として返してはいけない。
        assert main([*argv, "--resume", "--max-iter", "1", *extra]) == ExitCode.USAGE
    assert {p: p.stat().st_mtime_ns for p in out.iterdir()} == before

    done = partial_run(argv, "--resume", "--max-failure-rate", "0")
    assert done.resumed_from_cycle == 1
    assert [c.cycle for c in done.cycles] == [2, 3]
    assert done.stopped_cycle is None and not done.failure_rate_exceeded
    assert done.n_unprocessed == 0
    assert_counts(done, docked=8, scored=6, failed=2, undocked=0)
    assert len(calls) == 8 and progress_ids(out) == calls
    assert first.stat().st_mtime_ns == mtime


@pytest.mark.parametrize(
    ("count", "failures", "exceeded", "left"),
    [(21, 2, False, 0), (21, 3, True, 1), (4, 1, True, 0)],
)
def test_default_minimum_strict_threshold_and_final_ratio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    failures: int,
    exceeded: bool,
    left: int,
) -> None:
    argv = al_args(tmp_path, count=count, sample=count)
    calls = mock_vina(monkeypatch, set(range(1, failures + 1)))
    result = partial_run(argv, "--max-failure-rate", "0.1")
    assert result.n_docked == len(calls) == count - left
    assert result.n_failed == failures
    assert result.failure_rate_exceeded is exceeded
    assert result.n_unprocessed == result.n_undocked == left
    if left:
        assert_interrupted(result, tmp_path / "out", cycle=1, left=left)
    else:
        assert result.stopped_cycle is None and result.n_cycles == 1


def test_failure_on_last_compound_requires_resume_for_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = al_args(tmp_path, count=2, sample=2)
    calls = mock_vina(monkeypatch, {2})
    stopped = partial_run(argv, "--max-failure-rate", "0")
    assert_interrupted(stopped, tmp_path / "out", cycle=1, left=0)
    assert stopped.n_undocked == 0 and stopped.n_scored == 1
    resumed = partial_run(argv, "--resume", "--max-failure-rate", "0")
    assert resumed.stopped_cycle is None and resumed.n_cycles == 1
    assert not resumed.failure_rate_exceeded and resumed.engine_settings is None
    assert len(calls) == 2


def test_limit_options_are_validated_in_dry_run(tmp_path: Path) -> None:
    argv = [*al_args(tmp_path, count=2, sample=2), "--dry-run"]

    def settings(*extra: str) -> dict[str, Any]:
        stdout = io.StringIO()
        assert main([*argv, *extra], stdout=stdout) == ExitCode.OK
        return dict(json.loads(stdout.getvalue())["settings"])

    defaults = settings()
    assert defaults["max_failure_rate"] == 1.0 and defaults["failure_rate_min_samples"] == 20
    config = tmp_path / "limits.json"
    config.write_text('{"max_failure_rate":0.25,"failure_rate_min_samples":2}')
    selected = settings("--config", str(config), "--max_failure_rate", "0")
    assert selected["max_failure_rate"] == 0 and selected["failure_rate_min_samples"] == 2
    for flag, value in (
        ("--max-failure-rate", "nan"),
        ("--max-failure-rate", "1.1"),
        ("--failure_rate_min_samples", "0"),
        ("--sample-num", "-1"),
        ("--max-iter", "-1"),
    ):
        assert main([*argv, flag, value], stdout=io.StringIO()) == ExitCode.USAGE
    assert not (tmp_path / "out").exists()
