"""処理開始後の失敗と事前検証時の出力を区別する。"""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from ankyra import cli
from ankyra.engines import vina
from ankyra.engines.base import DockOutcome
from ankyra.errors import EnvironmentNotReady, ErrorCode, UsageError
from ankyra.io.run_guard import progress_session
from ankyra.manifest import FAILED_MANIFEST_FILENAME, MANIFEST_FILENAME, RunManifest
from ankyra.parallel import gpu
from ankyra.prep import commands, receptor

FIXTURES = Path(__file__).parent / "fixtures"


def unavailable(*args: Any, **kwargs: Any) -> None:
    raise EnvironmentNotReady(ErrorCode.ENGINE_NOT_FOUND, "test failure", "check the test engine")


def arguments(command: str, output: Path) -> list[str]:
    return [
        command,
        "--pdb",
        str(FIXTURES / "receptor.prepared.pdbqt"),
        "--libpath",
        str(FIXTURES / "compounds.csv"),
        "--boxfile",
        str(FIXTURES / "box.csv"),
        "--resultpath",
        str(output),
    ]


@pytest.mark.parametrize("command", ["al", "dock"])
def test_failure_after_dispatch_preserves_previous_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    previous = out / MANIFEST_FILENAME
    previous.write_bytes(b"old manifest")
    args = [*arguments(command, out), "--workers", "1", "--seed", "42", "--json"]
    library = tmp_path / "one.csv"
    library.write_text("ID,SMILES\nA,CCO\n")
    args[args.index("--libpath") + 1] = str(library)
    monkeypatch.setattr(vina, "vina_binary", unavailable)
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {})
    assert cli.main([*args, "--dry-run"], stdout=io.StringIO()) == 0
    assert cli.main([*args, "--seed", "-1"]) == 2
    assert list(out.iterdir()) == [previous]
    assert cli.main(args) == 4
    failed = out / FAILED_MANIFEST_FILENAME
    manifest = RunManifest.model_validate_json(failed.read_bytes())
    assert manifest.exit_code == 4 and manifest.finished_at and manifest.seed == 42
    assert manifest.settings["engine"] == "vina" and manifest.settings["exhaustiveness"] == 8
    assert len(manifest.inputs) == 3
    assert previous.read_bytes() == b"old manifest"
    assert not (out / "progress.jsonl").exists()
    assert not (out / "docking_progress.jsonl").exists()
    assert not (out / "al_state.json").exists()

    # 環境を直した後、同じ引数でやり直せる。成功後は通常の上書き保護に戻る。
    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", lambda cid, *args, **kwargs: DockOutcome(cid, -1))
    assert cli.main(args, stdout=io.StringIO()) == 0
    before = {p: p.read_bytes() for p in out.iterdir() if p.is_file()}
    assert cli.main(args) == 2
    assert {p: p.read_bytes() for p in out.iterdir() if p.is_file()} == before


@pytest.mark.parametrize("command", ["al", "dock"])
def test_no_gpu_discards_only_new_empty_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    out = tmp_path / "out"
    args = arguments(command, out)
    dms = tmp_path / "r.dms"
    dms.write_text("prepared")
    args[args.index("--pdb") + 1] = str(dms)
    args += ["--sf-name" if command == "al" else "--engine", "unidock2", "--json"]
    monkeypatch.setattr(gpu, "discover_gpus", lambda: [])
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {})
    assert cli.main(args) == 4
    assert not list(out.glob("*progress.jsonl")) and not (out / "al_state.json").exists()
    # 明示した初期化や再開では、空でも新規実行扱いにしない。
    assert cli.main([*args, "--force"]) == 4
    [progress] = out.glob("*progress.jsonl")
    assert progress.read_bytes() == b""
    assert cli.main([*args, "--resume"]) == 4
    assert progress.read_bytes() == b""
    assert cli.main(args) == 2


@pytest.mark.parametrize("command", ["al", "dock"])
@pytest.mark.parametrize("interrupt", [False, True])
def test_progress_survives_interruption_or_failure_after_one_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, interrupt: bool
) -> None:
    out = tmp_path / "out"
    args = [*arguments(command, out), "--workers", "1", "--json"]
    calls: list[str] = []

    def simulate(cid: str, *args: Any, **kwargs: Any) -> DockOutcome:
        if interrupt:
            raise KeyboardInterrupt
        if calls:
            unavailable()
        calls.append(cid)
        return DockOutcome(cid, error="failed")

    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", simulate)
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {})
    assert cli.main(args) == (1 if interrupt else 4)
    [progress] = out.glob("*progress.jsonl")
    assert [json.loads(line)["id"] for line in progress.read_bytes().splitlines()] == calls
    if command == "al":
        assert json.loads((out / "al_state.json").read_bytes())["cycle"] == 0
    assert cli.main(args) == 2


@pytest.mark.parametrize("command", ["al", "dock"])
@pytest.mark.parametrize("option", ["--force", "--resume"])
def test_output_lock_prevents_competing_replacement_and_tail_repair(
    tmp_path: Path, command: str, option: str, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    with progress_session(out / "progress.jsonl", resume=False, force=False):
        progress = out / ("docking_progress.jsonl" if command == "al" else "progress.jsonl")
        progress.write_bytes(b'{"id":')
        assert cli.main([*arguments(command, out), option, "--json"]) == 2
        error = json.loads(capsys.readouterr().err.splitlines()[-1])
        assert error["code"] == ErrorCode.CONFLICTING_ARGUMENTS
        assert progress.read_bytes() == b'{"id":'
        assert list(out.iterdir()) == [progress]


@pytest.mark.parametrize("change", ["replace_progress", "replace_state", "advance_state"])
def test_initial_cleanup_preserves_changed_files(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    progress = tmp_path / "docking_progress.jsonl"
    checkpoint = tmp_path / "al_state.json"
    with (
        pytest.raises(EnvironmentNotReady),
        progress_session(progress, checkpoint=checkpoint, resume=False, force=False) as session,
    ):
        session.reset()
        checkpoint.write_text('{"cycle":0}')
        session.track_initial_state(0)
        if change == "advance_state":
            # Linux の時刻精度内で同じサイズの更新が起きた場合を再現する。
            monkeypatch.setattr("ankyra.io.run_guard._unchanged", lambda path, created: True)
            checkpoint.write_text('{"cycle":1}')
        else:
            target = progress if change == "replace_progress" else checkpoint
            other = tmp_path / "other"
            other.write_bytes(target.read_bytes())
            other.replace(target)
        unavailable()
    assert progress.exists() and checkpoint.exists()


@pytest.mark.parametrize("command", ["al", "dock"])
@pytest.mark.parametrize("missing", [True, False])
def test_output_lock_held_until_manifest_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, missing: bool
) -> None:
    out = tmp_path / "out"
    args = [*arguments(command, out), "--workers", "1", "--json"]
    if command == "al":
        args.extend(["--min-score-cutoff", "-0.1"])
    monkeypatch.setattr(vina, "vina_binary", unavailable if missing else lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", lambda cid, *a, **kw: DockOutcome(cid, -1))
    checked = False

    def versions(_: Any) -> dict[str, str]:
        nonlocal checked
        with (
            pytest.raises(UsageError),
            progress_session(out / "progress.jsonl", resume=False, force=True),
        ):
            pytest.fail("マニフェスト書き込み中の出力先が初期化できてしまう")
        checked = True
        return {}

    monkeypatch.setattr(cli, "_engine_versions", versions)
    assert cli.main(args, stdout=io.StringIO()) == (4 if missing else 0)
    assert checked
    with progress_session(out / "progress.jsonl", resume=False, force=True):
        pass


def test_prep_failure_uses_actual_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(commands, "prepare_one", unavailable)
    assert cli.main(["prep", "ligands", "--libpath", str(FIXTURES / "compounds.csv")]) == 4
    data = RunManifest.model_validate_json(
        (tmp_path / "prepared" / FAILED_MANIFEST_FILENAME).read_bytes()
    )
    assert data.settings["outdir"] == "prepared"
    monkeypatch.setattr(receptor, "receptor_tool", lambda fmt: ("meeko", "test"))
    monkeypatch.setattr(receptor, "_tool_version", lambda *a: "test")
    monkeypatch.setattr(receptor, "_convert", unavailable)
    args = [
        "prep",
        "receptor",
        "--pdb",
        str(FIXTURES / "receptor.pdb"),
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    assert cli.main(args) == 4
    [failed] = (tmp_path / "cache").rglob(FAILED_MANIFEST_FILENAME)
    assert RunManifest.model_validate_json(failed.read_bytes()).exit_code == 4
    assert not (tmp_path / FAILED_MANIFEST_FILENAME).exists()


def test_config_application_log_uses_merged_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "args.json"
    config.write_text('{"debug": true, "log_format": "json"}')
    args = [*arguments("al", tmp_path / "out"), "--config", str(config), "--dry-run"]
    assert cli.main(args, stdout=io.StringIO()) == 0
    logs = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert logs[0]["applied"] == ["debug", "log_format"]
    assert not (tmp_path / "out").exists()
