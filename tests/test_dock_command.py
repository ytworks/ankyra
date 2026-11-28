"""``ankyra dock`` の単体テスト（段階3）。

実際の vina が無い環境では自動で飛ばす（指示書9章）。
エンジンを使うテストは ``--exhaustiveness 1`` で短く済ませる
（探索の強さの正しさは測定で別に確かめている）。
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest

from ankyra.cli import main
from ankyra.errors import ExitCode

FIXTURES = Path(__file__).parent / "fixtures"
RECEPTOR = FIXTURES / "receptor.pdb"
BOXFILE = FIXTURES / "box.csv"

has_vina = shutil.which("vina") is not None
has_meeko = shutil.which("mk_prepare_receptor.py") is not None
can_dock = has_vina and has_meeko


def run(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    code = main(argv, stdout=out)
    return code, out.getvalue()


def small_library(tmp_path: Path, n: int = 2) -> Path:
    smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", "CCCCO", "CN1CCC[C@H]1c1cccnc1"]
    path = tmp_path / "lib.csv"
    rows = "\n".join(f"L{i:02d},{smiles[i % len(smiles)]}" for i in range(n))
    path.write_text(f"ID,SMILES\n{rows}\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# 引数の検証（エンジンを呼ばない）
# --------------------------------------------------------------------------
def test_dry_run_shows_the_plan(tmp_path: Path) -> None:
    code, stdout = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path, 3)),
            "--boxfile",
            str(BOXFILE),
            "--dry-run",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert code == ExitCode.OK
    assert payload["dry_run"] is True
    assert payload["n_targets"] == 3
    assert payload["settings"]["engine"] == "vina"
    assert payload["settings"]["box"]["center"] == [11.118, 1.68, -10.755]
    assert payload["estimated_seconds"] > 0
    command = payload["planned_commands"][0]
    assert command[0] == "vina"
    assert "--exhaustiveness" in command


def test_sf_name_is_accepted_as_an_alias(tmp_path: Path) -> None:
    """能動学習が使う --sf-name と同じ名前も受け付ける（PLAN.md 3.2）。"""
    _, stdout = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path)),
            "--boxfile",
            str(BOXFILE),
            "--sf-name",
            "unidock",
            "--dry-run",
            "--json",
        ]
    )
    assert json.loads(stdout)["settings"]["engine"] == "unidock2"


def test_retired_engine_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path)),
            "--boxfile",
            str(BOXFILE),
            "--engine",
            "smina",
            "--json",
        ]
    )
    assert code == ExitCode.USAGE
    error = json.loads(capsys.readouterr().err.strip())
    assert error["code"] == "retired_engine"


def test_template_sdf_with_vina_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Vina はテンプレートドッキングに対応していない（PLAN.md 7.2）。"""
    code, _ = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path)),
            "--boxfile",
            str(BOXFILE),
            "--engine",
            "vina",
            "--template-sdf",
            str(FIXTURES / "reference.sdf"),
            "--json",
        ]
    )
    assert code == ExitCode.USAGE
    error = json.loads(capsys.readouterr().err.strip())
    assert error["code"] == "conflicting_arguments"
    assert "unidock2" in error["hint"]


def test_box_is_required(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """サイズに既定値は与えない。箱は必ず明示させる。"""
    code, _ = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path)),
            "--json",
        ]
    )
    assert code == ExitCode.USAGE
    assert json.loads(capsys.readouterr().err.strip())["code"] == "missing_argument"


def test_both_box_sources_is_a_conflict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path)),
            "--boxfile",
            str(BOXFILE),
            "--center",
            "1",
            "2",
            "3",
            "--size",
            "20",
            "20",
            "20",
            "--json",
        ]
    )
    assert code == ExitCode.USAGE
    assert json.loads(capsys.readouterr().err.strip())["code"] == "conflicting_arguments"


def test_center_and_size_directly(tmp_path: Path) -> None:
    _, stdout = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path)),
            "--center",
            "1",
            "2",
            "3",
            "--size",
            "18",
            "19",
            "20",
            "--dry-run",
            "--json",
        ]
    )
    box = json.loads(stdout)["settings"]["box"]
    assert box == {"center": [1.0, 2.0, 3.0], "size": [18.0, 19.0, 20.0]}


# --------------------------------------------------------------------------
# 実際に走らせる
# --------------------------------------------------------------------------
@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_dock_runs_and_writes_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    code, stdout = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path, 2)),
            "--boxfile",
            str(BOXFILE),
            "--resultpath",
            str(tmp_path / "out"),
            "--exhaustiveness",
            "1",
            "--num-modes",
            "3",
            "--workers",
            "2",
            "--seed",
            "42",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert code == ExitCode.OK, payload.get("failed")
    assert payload["engine"] == "vina"
    assert payload["n_input"] == 2
    assert payload["n_docked"] == 2
    assert payload["n_failed"] == 0
    assert payload["summary"]["best_score"] is not None
    assert payload["summary"]["best_score"] < 0, "結合親和性は負の値になる"

    results = Path(payload["output"]["results_csv"])
    lines = results.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("ID,SMILES,Docking,")
    assert len(lines) == 3
    # 平均・最小・最大と分子内エネルギーが出る（PLAN.md 7.1）
    header = lines[0].split(",")
    for column in ("mean_score", "min_score", "max_score", "intra"):
        assert column in header


@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_resume_skips_completed_compounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--resume で完了分を再計算しない（PLAN.md 6.2）。"""
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    outdir = tmp_path / "out"
    common = [
        "dock",
        "--pdb",
        str(RECEPTOR),
        "--boxfile",
        str(BOXFILE),
        "--resultpath",
        str(outdir),
        "--exhaustiveness",
        "1",
        "--workers",
        "2",
        "--seed",
        "42",
        "--json",
    ]
    # 1件だけ流す
    run([*common, "--libpath", str(small_library(tmp_path, 1))])
    # 3件に増やして再開すると、1件目は飛ばされる
    _, stdout = run([*common, "--libpath", str(small_library(tmp_path, 3)), "--resume"])
    payload = json.loads(stdout)
    assert payload["n_resumed"] == 1
    assert payload["n_docked"] == 3


@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_failed_compounds_give_exit_code_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\nGOOD,CCO\nBAD,CI\n", encoding="utf-8")
    code, stdout = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(library),
            "--boxfile",
            str(BOXFILE),
            "--resultpath",
            str(tmp_path / "out"),
            "--exhaustiveness",
            "1",
            "--seed",
            "1",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert code == ExitCode.PARTIAL
    assert payload["n_docked"] == 1
    assert payload["n_failed"] == 1
    assert payload["failed"][0]["id"] == "BAD"


@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_is_dump_keeps_poses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    outdir = tmp_path / "out"
    _, stdout = run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path, 1)),
            "--boxfile",
            str(BOXFILE),
            "--resultpath",
            str(outdir),
            "--exhaustiveness",
            "1",
            "--is-dump",
            "--seed",
            "42",
            "--json",
        ]
    )
    json.loads(stdout)
    poses = list((outdir / "poses").glob("*.pdbqt"))
    assert len(poses) == 1
    assert "REMARK VINA RESULT" in poses[0].read_text(encoding="utf-8")


@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_without_is_dump_no_poses_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    outdir = tmp_path / "out"
    run(
        [
            "dock",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path, 1)),
            "--boxfile",
            str(BOXFILE),
            "--resultpath",
            str(outdir),
            "--exhaustiveness",
            "1",
            "--seed",
            "42",
            "--json",
        ]
    )
    assert not (outdir / "poses").exists()


@pytest.mark.slow
@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_resolved_engine_settings_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**解決後のエンジン設定を出力の JSON に載せる。**

    AI エージェントは標準出力の JSON しか読まない（ログは標準エラー出力に出る）。
    「何並列で走ったのか」「どの GPU を使ったのか」を知る手段がこれしかないので、
    実際に走った値を載せる。
    """
    monkeypatch.chdir(tmp_path)
    outdir = tmp_path / "out"
    code, stdout = run(
        [
            "dock",
            "--engine",
            "vina",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(small_library(tmp_path, 2)),
            "--boxfile",
            str(BOXFILE),
            "--resultpath",
            str(outdir),
            "--exhaustiveness",
            "1",
            "--workers",
            "2",
            "--json",
        ]
    )
    assert code == ExitCode.OK, stdout
    settings = json.loads(stdout)["engine_settings"]
    assert settings["engine"] == "vina"
    assert settings["exhaustiveness"] == 1, "指定した値がそのまま出る"
    assert settings["workers"] == 2, "実際に立てたワーカ数が出る"
    assert settings["cpu_per_worker"] == 1, "既定は1化合物1プロセスで --cpu 1"


def test_engine_settings_is_null_when_nothing_was_docked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """全件が再開で済んだときはエンジンを立てないので null になる。

    鍵は常にあり、値が無いことだけを表す（鍵の有無で場合分けさせない）。
    """
    monkeypatch.chdir(tmp_path)
    outdir = tmp_path / "out"
    outdir.mkdir()
    library = small_library(tmp_path, 1)
    # 1件だけの化合物リストに対して、その1件を完了済みとして記録しておく。
    # 記録の形は append_progress が書くものに合わせる
    import csv

    from ankyra.engines.base import DockOutcome
    from ankyra.io.results import append_progress

    with library.open(encoding="utf-8") as handle:
        compound_id = next(csv.DictReader(handle))["ID"]
    append_progress(
        outdir / "progress.jsonl",
        [DockOutcome(compound_id=compound_id, score=-5.0, intra=-1.0, elapsed_s=0.1)],
    )

    code, stdout = run(
        [
            "dock",
            "--engine",
            "vina",
            "--pdb",
            str(RECEPTOR),
            "--libpath",
            str(library),
            "--boxfile",
            str(BOXFILE),
            "--resultpath",
            str(outdir),
            "--resume",
            "--json",
        ]
    )
    assert code == ExitCode.OK, stdout
    payload = json.loads(stdout)
    assert payload["n_resumed"] == 1, "完了済みとして読めていない"
    assert payload["engine_settings"] is None, (
        f"エンジンを立てていないのに設定が入っている: {payload['engine_settings']}"
    )
