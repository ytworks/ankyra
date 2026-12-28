"""処理開始後の失敗と事前検証時の出力を区別する。"""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from ankyra import cli
from ankyra.engines import vina
from ankyra.errors import EnvironmentNotReady, ErrorCode
from ankyra.manifest import FAILED_MANIFEST_FILENAME, MANIFEST_FILENAME, RunManifest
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
    args = arguments(command, out)
    monkeypatch.setattr(vina, "vina_binary", unavailable)
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {})
    assert cli.main([*args, "--dry-run"], stdout=io.StringIO()) == 0
    assert cli.main([*args, "--seed", "-1"]) == 2
    assert list(out.iterdir()) == [previous]
    assert cli.main([*args, "--seed", "42", "--json"]) == 4
    failed = out / FAILED_MANIFEST_FILENAME
    manifest = RunManifest.model_validate_json(failed.read_bytes())
    assert manifest.exit_code == 4 and manifest.finished_at and manifest.seed == 42
    assert manifest.settings["engine"] == "vina" and manifest.settings["exhaustiveness"] == 8
    assert len(manifest.inputs) == 3
    assert previous.read_bytes() == b"old manifest"
    before = failed.read_bytes()
    assert cli.main(args) == 2
    assert failed.read_bytes() == before and previous.read_bytes() == b"old manifest"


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
