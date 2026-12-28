"""コマンドの境界で設定、進捗、結果が同じ実行を指すことを確かめる。"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ankyra import cli, doctor
from ankyra.engines.vina import parse_vina_output
from ankyra.logging_setup import get_logger
from ankyra.schemas import PrepLigandsResult

FIXTURES = Path(__file__).parent / "fixtures"


def run(*args: str) -> tuple[int, dict[str, Any]]:
    output = io.StringIO()
    code = cli.main([*args, "--json"], stdout=output)
    return code, json.loads(output.getvalue() or "{}")


def test_config_log_and_types(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "cfg.json"
    settings = {
        "json_output": True,
        "log_format": "json",
        "seed": None,
        "libpath": str(FIXTURES / "compounds.csv"),
        "template_sdf": None,
        "boxfile": str(FIXTURES / "box.csv"),
        "pdb": str(FIXTURES / "receptor.pdb"),
    }
    config.write_text(json.dumps(settings))
    output = io.StringIO()
    assert cli.main(["dock", "--dry-run", "--config", str(config)], stdout=output) == 0
    assert json.loads(output.getvalue())["settings"]["seed"] is None
    get_logger().warning("format check")
    assert json.loads(capsys.readouterr().err.strip().splitlines()[-1])["message"] == "format check"
    for command in ("dock", "al"):
        for key, value in (("idcol", True), ("pdb", 123)):
            config.write_text(json.dumps({**settings, key: value}))
            assert run(command, "--dry-run", "--config", str(config))[0] == 2


@pytest.mark.parametrize("fmt", ["pdbqt", "sdf"])
@pytest.mark.parametrize(("limit", "left"), [("0", 2), ("0.5", 0), ("1", 0)])
def test_prep_stops_only_above_limit(tmp_path: Path, fmt: str, limit: str, left: int) -> None:
    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\nA,CCO\nB,[Zn+2]\nC,CCC\nD,CCN\n")
    code, data = run(
        "prep",
        "ligands",
        "--libpath",
        str(library),
        "--format",
        fmt,
        "--outdir",
        str(tmp_path / "out"),
        "--max-failure-rate",
        limit,
    )
    assert code == 3
    PrepLigandsResult.model_validate(data)
    assert data["n_unprocessed"] == left and data["n_prepared"] == 3 - left
    assert data["failure_rate_exceeded"] == bool(left)
    if fmt == "sdf":
        assert Path(data["output"]["sdf"]).read_text().count("$$$$") == 3 - left


def test_vina_result_labels_belong_to_current_model() -> None:
    poses = parse_vina_output(
        "MODEL 1\nREMARK VINA RESULT: -1.25e+1 +0 0.0\nREMARK INTRA: +1e-5\nENDMDL\nMODEL 2\nREMARK INTRA: -5\n"
    )
    assert len(poses) == 1 and poses[0].affinity == -12.5 and poses[0].intra == 1e-5


def test_doctor_mask_and_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = doctor.GpuInfo(index=1, name="Test", memory_total_mib=100, memory_used_mib=10)
    monkeypatch.setattr(doctor, "_collect_gpus_via_nvml", lambda: ([gpu], None, None))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert doctor.collect_gpus()[0] == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    args = cli.build_parser().parse_args(["dock", "--engine", "unidock2"])
    args.used_gpu_ids = [1]
    cli.write_run_manifest(
        args, directory=str(tmp_path), started_at="2000-01-01T00:00:00+00:00", exit_code=0, argv=[]
    )
    data = json.loads((tmp_path / "run_manifest.json").read_text())
    assert data["started_at"] == "2000-01-01T00:00:00+00:00"
    assert data["gpus"][0]["index"] == 1


def test_doctor_requires_converter_and_optuna_lightgbm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(doctor, "_package_version", lambda _: "test")
    monkeypatch.setattr(
        doctor,
        "_import_failure",
        lambda name: "missing" if name == "optuna_integration.lightgbm" else None,
    )
    report = doctor.DoctorReport(
        program="ankyra", version="test", checks=doctor.check_ligand_preparation()
    )
    checks = {check.name: check for check in report.checks}
    assert checks["ligand_prep"].ok
    assert not checks["prepare_receptor"].ok
    assert not report.capabilities["vina"]
    packages = {check.name: check for check in doctor.check_python_packages()}
    assert packages["optuna-integration"].status == "error"
