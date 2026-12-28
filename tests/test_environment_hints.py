"""導入案内と変換実行時の依存関係を照合する。"""

import shutil
import subprocess
from pathlib import Path

import pytest

from ankyra import doctor
from ankyra.engines.unidock2 import unidock2_binary
from ankyra.errors import AnkyraError, EnvironmentNotReady
from ankyra.prep import receptor


def test_verified_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(EnvironmentNotReady) as error:
        unidock2_binary()
    for check in doctor.check_unidock2():
        assert check.hint == error.value.hint
        assert check.hint and "--target gpu" in check.hint
        assert "http://" not in check.hint


@pytest.mark.parametrize("script", ["mk_prepare_receptor.py", "mk_prepare_receptor", None])
def test_broken_meeko(monkeypatch: pytest.MonkeyPatch, script: str | None) -> None:
    monkeypatch.setattr(
        shutil, "which", lambda name: f"/bin/{name}" if name in (script, "obabel") else None
    )
    monkeypatch.setattr(doctor, "_package_version", lambda _: "0.8.0")
    monkeypatch.setattr(doctor, "_import_failure", lambda _: "missing gemmi")
    monkeypatch.setattr(doctor, "_run", lambda _: (0, "test"))
    checks = {c.name: c for c in doctor.check_ligand_preparation()}
    assert not checks["ligand_prep"].ok
    assert checks["prepare_receptor"].status == ("error" if script else "ok")
    assert checks["prepare_receptor"].path == f"/bin/{script or 'obabel'}"


def test_receptor_failure_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 1, "", "bad residue")
    )
    with pytest.raises(AnkyraError) as error:
        receptor._convert(tmp_path / "r.pdb", tmp_path, "pdbqt", "meeko", "fake", timeout_s=1)
    assert "非標準残基" in error.value.hint
    assert "必要に応じて" in error.value.hint
