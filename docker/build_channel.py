"""照合済みの書庫だけを載せたローカル conda チャンネルを作る。"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def build_channel(root: Path) -> None:
    # HTTP の repodata は読まない。依存関係も検証済みの書庫から取得する。
    linux = root / "linux-64"
    packages: dict[str, dict[str, Any]] = {"packages": {}, "packages.conda": {}}
    for line in (linux / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        archive = linux / name
        with tempfile.TemporaryDirectory() as dest:
            subprocess.run(["micromamba", "package", "extract", archive, dest], check=True)
            metadata = json.loads((Path(dest) / "info/index.json").read_text())
        section = "packages.conda" if name.endswith(".conda") else "packages"
        packages[section][name] = {**metadata, "sha256": digest, "size": archive.stat().st_size}

    for subdir in ("linux-64", "noarch"):
        directory = root / subdir
        directory.mkdir(exist_ok=True)
        index = {
            "info": {"subdir": subdir},
            "repodata_version": 1,
            **(packages if subdir == "linux-64" else {"packages": {}, "packages.conda": {}}),
        }
        (directory / "repodata.json").write_text(json.dumps(index))


if __name__ == "__main__":
    build_channel(Path.cwd())
