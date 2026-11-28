"""``ankyra prep`` の単体テスト（PLAN.md 段階2）。"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest

from ankyra.cli import main
from ankyra.errors import ExitCode
from ankyra.prep.commands import SECONDS_PER_LIGAND, run_prep_ligands

FIXTURES = Path(__file__).parent / "fixtures"
LIBRARY = FIXTURES / "compounds.csv"
RECEPTOR = FIXTURES / "receptor.pdb"

has_meeko = shutil.which("mk_prepare_receptor.py") is not None


def run(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    code = main(argv, stdout=out)
    return code, out.getvalue()


# --------------------------------------------------------------------------
# prep の入口
# --------------------------------------------------------------------------
def test_prep_without_kind_is_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    code, stdout = run(["prep"])
    assert code == ExitCode.USAGE
    assert stdout == ""
    error = json.loads(capsys.readouterr().err.strip())
    assert error["code"] == "missing_argument"
    assert "receptor" in error["hint"]


# --------------------------------------------------------------------------
# prep ligands
# --------------------------------------------------------------------------
def test_dry_run_outputs_plan_and_estimate() -> None:
    code, stdout = run(["prep", "ligands", "--libpath", str(LIBRARY), "--dry-run", "--json"])
    payload = json.loads(stdout)
    assert code == ExitCode.OK
    assert payload["dry_run"] is True
    assert payload["n_targets"] == 5
    assert payload["estimated_seconds"] == pytest.approx(5 * SECONDS_PER_LIGAND, abs=0.05)
    # 配位子の変換は外部コマンドを呼ばない（RDKit と Meeko をライブラリとして使う）
    assert payload["planned_commands"] == []
    assert payload["settings"]["idcol"] == "ID"


def test_pdbqt_output_maps_ids_to_files(tmp_path: Path) -> None:
    code, stdout = run(
        [
            "prep",
            "ligands",
            "--libpath",
            str(LIBRARY),
            "--outdir",
            str(tmp_path / "out"),
            "--seed",
            "42",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert code == ExitCode.OK
    assert payload["n_input"] == 5
    assert payload["n_prepared"] == 5
    assert payload["n_failed"] == 0
    assert payload["output"]["n_files"] == 5
    # ID からファイルへの対応が出る。結果を化合物に戻す鍵になる
    assert set(payload["output"]["paths"]) == {f"CMP-00{i}" for i in range(1, 6)}
    for path in payload["output"]["paths"].values():
        assert Path(path).is_file()


def test_sdf_output_is_one_file(tmp_path: Path) -> None:
    code, stdout = run(
        [
            "prep",
            "ligands",
            "--libpath",
            str(LIBRARY),
            "--outdir",
            str(tmp_path / "out"),
            "--format",
            "sdf",
            "--seed",
            "42",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert code == ExitCode.OK
    assert payload["output"]["n_molecules"] == 5
    sdf = Path(payload["output"]["sdf"])
    assert sdf.read_text(encoding="utf-8").count("$$$$") == 5


def test_failed_compounds_give_exit_code_three(tmp_path: Path) -> None:
    """化合物ごとの失敗は記録して続行し、終了コード3を返す（PLAN.md 6.2）。"""
    library = tmp_path / "lib.csv"
    library.write_text(
        "ID,SMILES\nGOOD,CCO\nBAD_ELEMENT,CI\nBAD_SMILES,broken((((\n", encoding="utf-8"
    )
    code, stdout = run(
        [
            "prep",
            "ligands",
            "--libpath",
            str(library),
            "--outdir",
            str(tmp_path / "out"),
            "--seed",
            "1",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert code == ExitCode.PARTIAL
    assert payload["n_input"] == 3
    assert payload["n_prepared"] == 1
    assert payload["n_failed"] == 2
    assert payload["failed_by_reason"] == {"disallowed_element": 1, "unparsable_smiles": 1}
    # 失敗した化合物は理由つきで出る
    assert {item["id"] for item in payload["failed"]} == {"BAD_ELEMENT", "BAD_SMILES"}
    for item in payload["failed"]:
        assert item["reason"] and item["detail"]
    # 残りは成功して出力済み
    assert payload["output"]["n_files"] == 1


def test_seed_makes_output_reproducible(tmp_path: Path) -> None:
    """--seed 指定時は結果が再現する（PLAN.md 6.2、§4.4 項目9）。"""
    first = tmp_path / "a"
    second = tmp_path / "b"
    for outdir in (first, second):
        run(
            [
                "prep",
                "ligands",
                "--libpath",
                str(LIBRARY),
                "--outdir",
                str(outdir),
                "--seed",
                "7",
                "--json",
            ]
        )
    # 実行の記録は出力先のパスと時刻を含むので、当然一致しない（結果ではない）
    from ankyra.manifest import MANIFEST_FILENAME

    compared = 0
    for name in sorted(p.name for p in first.iterdir()):
        if name == MANIFEST_FILENAME:
            continue
        assert (first / name).read_text(encoding="utf-8") == (second / name).read_text(
            encoding="utf-8"
        ), f"{name} が再現していない"
        compared += 1
    assert compared > 0, "比べるファイルが無い"


def test_unknown_format_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as caught:
        run(["prep", "ligands", "--libpath", str(LIBRARY), "--format", "mol2"])
    assert caught.value.code == ExitCode.USAGE


def test_unknown_format_at_the_api_level(tmp_path: Path) -> None:
    from ankyra.errors import AnkyraError

    with pytest.raises(AnkyraError) as caught:
        run_prep_ligands(libpath=LIBRARY, outdir=tmp_path, fmt="mol2")
    assert caught.value.code == "invalid_argument"


def test_missing_library_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run(["prep", "ligands", "--libpath", "/absent/lib.csv", "--json"])
    assert code == ExitCode.USAGE
    error = json.loads(capsys.readouterr().err.strip())
    assert error["code"] == "input_not_found"


# --------------------------------------------------------------------------
# prep receptor
# --------------------------------------------------------------------------
def test_receptor_dry_run_shows_the_command() -> None:
    code, stdout = run(["prep", "receptor", "--pdb", str(RECEPTOR), "--dry-run", "--json"])
    payload = json.loads(stdout)
    assert code == ExitCode.OK
    assert payload["n_targets"] == 1
    assert payload["planned_commands"][0][0] == "mk_prepare_receptor.py"
    assert payload["estimated_seconds"] > 0


def test_receptor_dry_run_for_dms() -> None:
    _, stdout = run(
        ["prep", "receptor", "--pdb", str(RECEPTOR), "--format", "dms", "--dry-run", "--json"]
    )
    payload = json.loads(stdout)
    assert payload["planned_commands"][0][:2] == ["unidock2", "protein_prep"]


@pytest.mark.skipif(not has_meeko, reason="Meeko が無い")
def test_receptor_conversion_uses_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    _, first = run(["prep", "receptor", "--pdb", str(RECEPTOR), "--json"])
    _, second = run(["prep", "receptor", "--pdb", str(RECEPTOR), "--json"])
    assert json.loads(first)["receptor"]["from_cache"] is False
    assert json.loads(second)["receptor"]["from_cache"] is True


@pytest.mark.skipif(not has_meeko, reason="Meeko が無い")
def test_receptor_no_cache(tmp_path: Path) -> None:
    source = tmp_path / "receptor.pdb"
    shutil.copyfile(RECEPTOR, source)
    code, stdout = run(["prep", "receptor", "--pdb", str(source), "--no-cache", "--json"])
    assert code == ExitCode.OK
    assert json.loads(stdout)["receptor"]["from_cache"] is False


def test_text_output_goes_to_stdout() -> None:
    code, stdout = run(["prep", "ligands", "--libpath", str(LIBRARY), "--dry-run"])
    assert code == ExitCode.OK
    assert "対象 5 件" in stdout
    assert "見積り" in stdout
