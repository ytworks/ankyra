"""コマンドの境界で設定、進捗、結果が同じ実行を指すことを確かめる。"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ankyra import cli, doctor
from ankyra.engines.base import DockOutcome
from ankyra.engines.vina import parse_vina_output
from ankyra.io.results import load_progress
from ankyra.logging_setup import get_logger
from ankyra.schemas import DockResult, DryRunResult, PrepLigandsResult

FIXTURES = Path(__file__).parent / "fixtures"


def run(*args: str) -> tuple[int, dict[str, Any]]:
    output = io.StringIO()
    code = cli.main([*args, "--json"], stdout=output)
    return code, json.loads(output.getvalue() or "{}")


def dock_args(tmp_path: Path, rows: str = "A,CCO\nB,CCC\nC,CCN\n") -> list[str]:
    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\n" + rows)
    receptor = tmp_path / "test.pdbqt"
    receptor.write_text("fake receptor")
    return [
        "dock",
        "--pdb",
        str(receptor),
        "--libpath",
        str(library),
        "--boxfile",
        str(FIXTURES / "box.csv"),
        "--resultpath",
        str(tmp_path / "out"),
        "--workers",
        "1",
    ]


@pytest.mark.parametrize("command", ["dock", "al"])
def test_resolved_dry_run(tmp_path: Path, command: str) -> None:
    args = dock_args(tmp_path)
    args[0] = command
    code, data = run(*args, "--dry-run", "--num-modes", "3")
    assert code == 0
    plan = DryRunResult.model_validate(data)
    argv = plan.planned_commands[0]
    assert argv[argv.index("--num_modes") + 1] == "3"
    assert plan.settings["exhaustiveness"] == 8
    code, data = run(
        *args,
        "--dry-run",
        "--sf-name",
        "unidock",
        "--gpus",
        "0,1",
        "--batch-size",
        "8",
        "--vram-fraction",
        "0.7",
    )
    assert code == 0
    plan = DryRunResult.model_validate(data)
    assert plan.settings["exhaustiveness"] == 512
    assert plan.settings["num_modes"] == 10
    assert plan.settings["vram_fraction"] == 0.7
    assert plan.settings["gpus"] == "0,1"
    assert plan.settings["batch_size"] == 8
    assert plan.planned_commands[0][:2] == ["unidock2", "docking"]
    assert not (tmp_path / "out").exists()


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


def test_dock_stops_and_resumes_only_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.engines import vina

    args = dock_args(tmp_path)
    called: list[str] = []

    def fake(compound_id: str, *a: Any, **kw: Any) -> DockOutcome:
        called.append(compound_id)
        return (
            DockOutcome(compound_id, error="failed")
            if compound_id == "A"
            else DockOutcome(compound_id, -1.0)
        )

    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", fake)
    code, data = run(*args, "--max-failure-rate", "0.5", "--failure-rate-min-samples", "1")
    assert code == 3
    assert called == ["A"]
    DockResult.model_validate(data)
    assert data["failure_rate_exceeded"] and data["n_unprocessed"] == 2
    assert list(load_progress(data["output"]["progress"])) == ["A"]
    code, data = run(*args, "--max-failure-rate", "0.5", "--resume")
    assert code == 3 and data["n_resumed"] == 1 and data["n_failed"] == 1
    assert not data["failure_rate_exceeded"] and data["n_unprocessed"] == 0
    assert called == ["A", "B", "C"]
    assert run(*args, "--resume", "--is-dump")[0] == 2
    assert run(*args, "--resume", "--min-core-atoms", "7")[0] == 2
    assert run(*args, "--seed", "3", "--force")[0] == 3
    assert run(*args, "--seed", "3", "--resume")[1]["n_resumed"] == 3
    assert called == ["A", "B", "C"] * 2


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


def test_reject_bad_rate_or_seed(tmp_path: Path) -> None:
    for value in ("-0.1", "1.2", "nan", "inf"):
        assert run(*dock_args(tmp_path), "--dry-run", "--max-failure-rate", value)[0] == 2
    assert run(*dock_args(tmp_path), "--dry-run", "--seed", "-1")[0] == 2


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


@pytest.mark.parametrize("command", ["dock", "al"])
def test_gpu_config_and_validation_without_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    from ankyra.parallel import gpu

    monkeypatch.setattr(gpu, "discover_gpus", lambda: pytest.fail("dry-run tried to find GPUs"))
    args = dock_args(tmp_path)
    args[0] = command
    config = tmp_path / "gpu.yaml"
    config.write_text("gpus: 2\nbatch_size: 8\n")
    args += ["--dry-run", "--config", str(config), "--sf-name", "unidock2"]
    code, data = run(*args)
    assert code == 0
    assert data["settings"]["gpus"] == "2"
    assert data["settings"]["batch_size"] == 8
    assert data["estimated_seconds"] is not None
    for spec in ("0,0", "broken,0", "-1", ","):
        assert run(*args, "--gpus", spec)[0] == 2
    assert not (tmp_path / "out").exists()


def test_rate_limit_schedules_one_batch_per_selected_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.engines import unidock2
    from ankyra.parallel import gpu

    args = dock_args(tmp_path, "".join(f"ID{i},CCO\n" for i in range(8)))
    receptor = tmp_path / "test.dms"
    receptor.write_bytes(b"dms")
    args[args.index("--pdb") + 1] = str(receptor)
    devices = [gpu.GpuInfo(i, "Test", 96 * 1024) for i in range(4)]
    monkeypatch.setattr(gpu, "discover_gpus", lambda: devices)
    monkeypatch.setattr(unidock2, "unidock2_binary", lambda: "fake-unidock2")
    monkeypatch.setattr(unidock2, "_engine_version", lambda _: "0.6.3")
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {})
    monkeypatch.setattr(doctor, "collect_gpus", lambda: ([], None, None, None))

    def fail(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        return [DockOutcome(cid, error="failed") for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", fail)
    code, data = run(
        *args,
        "--engine",
        "unidock2",
        "--gpus",
        "all",
        "--batch-size",
        "1",
        "--max-failure-rate",
        "0",
        "--no-cache",
    )
    assert code == 3
    assert data["engine_settings"]["gpus"] == [0, 1, 2, 3]
    assert data["failure_rate_exceeded"]
    assert data["n_failed"] == data["n_unprocessed"] == 4
    assert len(load_progress(data["output"]["progress"])) == 4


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


def test_dock_refuses_legacy_progress_without_modifying_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = dock_args(tmp_path)
    path = tmp_path / "out" / "progress.jsonl"
    path.parent.mkdir()
    legacy = b'{"id":"A","score":-1,"input":{"compound":"old","settings":"old"}}\n'
    path.write_bytes(legacy)
    code, data = run(*args, "--resume")
    assert code == 2 and data == {}
    error = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert error["code"] == "resume_config_mismatch"
    assert "以前の版" in error["hint"] and "--resultpath" in error["hint"]
    assert path.read_bytes() == legacy


@pytest.mark.parametrize(
    ("command", "filename"),
    [("dock", "progress.jsonl"), ("al", "al_state.json"), ("al", "docking_progress.jsonl")],
)
@pytest.mark.parametrize("content", [b"", b"previous run"])
def test_progress_guard_precedes_any_output(
    tmp_path: Path, command: str, filename: str, content: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    args = dock_args(tmp_path)
    args[0] = command
    out = tmp_path / "out"
    out.mkdir()
    history = out / filename
    history.write_bytes(content)
    config = tmp_path / "settings.json"
    config.write_text('{"force":true}')
    for extra in ([], ["--dry-run"]):
        assert run(*args, *extra)[0] == 2
        err = capsys.readouterr().err
        assert all(flag in err for flag in ("--resume", "--force", "--resultpath"))
        assert run(*args, *extra, "--resume", "--config", str(config))[0] == 2
        assert "--force" in capsys.readouterr().err
    assert run(*args, "--force", "--dry-run")[0] == 0
    assert list(out.iterdir()) == [history]
    assert history.read_bytes() == content


@pytest.mark.parametrize("raw", [False, True])
def test_read_only_dock_resume_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: bool
) -> None:
    from ankyra.engines import commands, vina
    from ankyra.prep.receptor import PreparedReceptor

    args = dock_args(tmp_path)
    prepared = Path(args[2])
    source = prepared
    if raw:
        source = tmp_path / "source.pdb"
        source.write_text("source")
        args[2] = str(source)
        monkeypatch.setattr(
            commands,
            "prepare_receptor",
            lambda *a, **kw: PreparedReceptor(prepared, "pdbqt", source, "test", False),
        )
    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", lambda cid, *a, **kw: DockOutcome(cid, error="failed"))
    assert run(*args)[0] == 3
    out = tmp_path / "out"
    progress = out / "progress.jsonl"
    with progress.open("ab") as f:
        f.write(b'{"id":')

    def snapshot() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}

    before = snapshot()
    preview = [*args, "--resume", "--dry-run"]
    with monkeypatch.context() as guard:
        guard.setattr(commands, "prepare_receptor", lambda *a, **kw: pytest.fail("converted"))
        guard.setattr(commands, "_build_engine", lambda *a, **kw: pytest.fail("engine"))
        guard.setattr(cli, "_engine_versions", lambda *a, **kw: pytest.fail("versions"))
        code, plan = run(*preview)
        assert code == 0
        DryRunResult.model_validate(plan)
        assert plan["n_resumed"] == 3 and plan["n_targets"] == 0
        assert plan["planned_commands"] == [] and plan["estimated_seconds"] == 0
        assert plan["receptor_check"] == ("pending_conversion" if raw else "verified")
        text = io.StringIO()
        assert cli.main(preview, stdout=text) == 0
        assert ("暫定" in text.getvalue()) is raw
        assert run(*preview, "--seed", "123")[0] == 2
        Path(args[4]).write_text("ID,SMILES\nA,CCO\nD,CCO\n")
        code, plan = run(*preview)
        assert code == 0 and (plan["n_resumed"], plan["n_targets"]) == (1, 1)
        assert len(plan["planned_commands"]) == 1
        source.write_text("changed")
        assert run(*preview)[0] == 2
        assert snapshot() == before
    if raw:
        source.write_text("source")
        prepared.write_text("different conversion")
        assert run(*preview)[0] == 0
        assert run(*args, "--resume")[0] == 2
        assert progress.read_bytes() == before[progress]


@pytest.mark.parametrize("command", ["dock", "prep"])
@pytest.mark.parametrize(
    ("n", "failed", "exceeded", "left"),
    [(21, 1, False, 0), (21, 2, False, 0), (21, 3, True, 1), (4, 1, True, 0)],
)
def test_failure_minimum_and_final_ratio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    n: int,
    failed: int,
    exceeded: bool,
    left: int,
) -> None:
    from ankyra.engines import vina

    args = dock_args(
        tmp_path, "".join(f"ID{i},{'[Zn+2]' if i < failed else 'CCO'}\n" for i in range(n))
    )
    if command == "prep":
        args = [
            "prep",
            "ligands",
            "--format",
            "sdf",
            "--libpath",
            args[4],
            "--outdir",
            str(tmp_path / "prep"),
        ]
    monkeypatch.setattr(vina, "vina_binary", lambda: "fake")
    monkeypatch.setattr(vina, "dock_one", lambda cid, *a, **kw: DockOutcome(cid, -1.0))
    args.extend(["--max-failure-rate", "0.1"])
    assert run(*args, "--dry-run")[1]["settings"]["failure_rate_min_samples"] == 20
    assert run(*args, "--failure_rate_min_samples", "0", "--dry-run")[0] == 2
    config = tmp_path / "opts.json"
    config.write_text('{"failure_rate_min_samples":true}')
    assert run(*args, "--config", str(config), "--dry-run")[0] == 2
    config.write_text('{"failure_rate_min_samples":2}')
    assert (
        run(*args, "--config", str(config), "--dry-run")[1]["settings"]["failure_rate_min_samples"]
        == 2
    )
    code, data = run(*args)
    assert code == 3
    assert data["n_failed"] == failed
    assert data["failure_rate_exceeded"] is exceeded
    assert data["n_unprocessed"] == left


def test_dock_limit_does_not_restart_auto_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.engines import unidock2
    from ankyra.parallel import gpu

    args = dock_args(tmp_path, "".join(f"ID{i},CCO\n" for i in range(40)))
    receptor = tmp_path / "test.dms"
    receptor.write_bytes(b"dms")
    args[2] = str(receptor)
    monkeypatch.setattr(gpu, "discover_gpus", lambda: [gpu.GpuInfo(0, "Test", 96 * 1024)])
    monkeypatch.setattr(unidock2, "unidock2_binary", lambda: "fake")
    monkeypatch.setattr(unidock2, "_engine_version", lambda _: "test")
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {})
    monkeypatch.setattr(doctor, "collect_gpus", lambda: ([], None, None, None))
    batches = []

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        batches.append(len(batch))
        return [DockOutcome(cid, -1.0) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    code, data = run(*args, "--engine", "unidock2", "--max-failure-rate", "0.1", "--no-cache")
    assert code == 0 and data["n_docked"] == 40 and batches == [16, 24]


@pytest.mark.parametrize("batch_size", [2, 3])
def test_dock_records_gpu_submission_even_when_stopped_before_oom_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    """3件目の前処理で停止する。2件ずつなら GPU 0 に投入済み、3件なら未投入。"""
    from ankyra.engines import unidock2
    from ankyra.parallel import gpu

    args = dock_args(tmp_path, "A,CCO\nB,CCC\nC,invalid!\n")
    receptor = tmp_path / "test.dms"
    receptor.write_bytes(b"dms")
    args[args.index("--pdb") + 1] = str(receptor)
    devices = [gpu.GpuInfo(i, "Test", 96 * 1024) for i in range(2)]
    monkeypatch.setattr(gpu, "discover_gpus", lambda: devices)
    monkeypatch.setattr(unidock2, "unidock2_binary", lambda: "fake")
    monkeypatch.setattr(unidock2, "_engine_version", lambda _: "test")
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {})
    monkeypatch.setattr(doctor, "collect_gpus", lambda: ([], None, None, None))
    calls: list[tuple[int, list[str]]] = []

    def oom(
        batch: list[tuple[str, Path]], *, gpu_device_id: int, **kwargs: Any
    ) -> list[DockOutcome]:
        calls.append((gpu_device_id, [cid for cid, _ in batch]))
        return [DockOutcome(cid, error="CUDA out of memory") for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", oom)
    code, data = run(
        *args,
        "--engine",
        "unidock2",
        "--batch-size",
        str(batch_size),
        "--max-failure-rate",
        "0",
        "--no-cache",
    )
    assert code == 3 and data["failure_rate_exceeded"]
    assert data["n_unprocessed"] == 2 and data["n_failed"] == 1
    assert list(load_progress(data["output"]["progress"])) == ["C"]
    settings = data["engine_settings"]
    if batch_size == 2:
        assert calls == [(0, ["A", "B"])]
        assert settings is not None
        assert settings["gpus"] == [0]
        assert settings["initial_batch_size"] == 2
        assert settings["initial_batch_sizes"] == {"0": 2}
    else:
        assert calls == []
        assert settings is None


@pytest.mark.parametrize(
    ("command", "filename"),
    [("dock", "progress.jsonl"), ("al", "docking_progress.jsonl"), ("al", "al_state.json")],
)
def test_progress_created_during_preparation_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, filename: str
) -> None:
    from ankyra.engines import commands
    from ankyra.prep import receptor

    args = dock_args(tmp_path)
    args[0] = command
    out = tmp_path / "out"
    history = out / filename
    original = receptor.prepare_receptor

    def prepare(*a: Any, **kw: Any) -> receptor.PreparedReceptor:
        prepared = original(*a, **kw)
        out.mkdir(exist_ok=True)
        history.write_bytes(b"concurrent job")
        return prepared

    monkeypatch.setattr(commands if command == "dock" else receptor, "prepare_receptor", prepare)
    assert run(*args)[0] == 2
    assert history.read_bytes() == b"concurrent job"
    assert list(out.iterdir()) == [history]
