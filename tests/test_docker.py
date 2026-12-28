"""Docker と CI の設定の検査（PLAN.md 段階8）。

ここで守るのは**組まなくても確かめられること**だけである。イメージが実際に動くかは
実機で `docker build` して確かめるしかなく、それは CI と手作業で行う。
この一覧が守るのは、黙って腐る種類の約束である。

- 版が固定されているか（ベースイメージの digest、固定した sha256）
- 固定した sha256 の出典が `docs/engines.md` にあるか（根拠の無い定数を置かない）
- 段階8の受け入れ条件（`ENTRYPOINT`・`/work`・非root・`HEALTHCHECK`・OCI ラベル）
- CI が行動（action）をコミットで固定しているか
"""

from __future__ import annotations

import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import pytest
import yaml

ROOT: Final = Path(__file__).resolve().parent.parent
DOCKERFILE: Final = ROOT / "docker" / "Dockerfile"
COMPOSE: Final = ROOT / "docker" / "compose.yaml"
WORKFLOW: Final = ROOT / ".github" / "workflows" / "ci.yml"
ENGINES_DOC: Final = ROOT / "docs" / "engines.md"

#: 公式イメージの2つのターゲット。
TARGETS: Final = ("cpu", "gpu")


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


def without_comments(text: str) -> str:
    """注釈の行を落とす。実際に走る部分だけを検査するため。"""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def stage_body(text: str, target: str) -> str:
    """``--target <target>`` で組まれる段の本文を切り出す。"""
    starts = [
        (match.start(), match.group(1))
        for match in re.finditer(r"^FROM\s+\S+\s+AS\s+(\S+)\s*$", text, re.MULTILINE)
    ]
    names = [name for _, name in starts]
    assert target in names, f"{target} という段が無い（あるのは {names}）"
    index = names.index(target)
    begin = starts[index][0]
    end = starts[index + 1][0] if index + 1 < len(starts) else len(text)
    return text[begin:end]


# --------------------------------------------------------------------------
# 版の固定
# --------------------------------------------------------------------------
def test_every_base_image_is_pinned_by_digest(dockerfile: str) -> None:
    """``FROM`` と ``COPY --from`` のイメージはすべて digest で固定する。

    タグは差し替えられる。`python:3.12-slim-bookworm` を信じて組むと、
    同じ Dockerfile が別の中身のイメージを作る。
    """
    references = re.findall(r"^FROM\s+(\S+)", dockerfile, re.MULTILINE)
    references += re.findall(r"^COPY\s+--from=([^\s/]+\.[^\s]+)", dockerfile, re.MULTILINE)
    assert references, "FROM が1つも見つからない"
    for reference in references:
        assert "@sha256:" in reference, f"digest で固定されていない: {reference}"


def test_pinned_hashes_are_documented(dockerfile: str) -> None:
    """Dockerfile に書いた sha256 は `docs/engines.md` に出典がある。

    根拠の書かれていない 64 桁の16進数を置かない。上流が同じ版を差し替えたときに
    「この値はどこから来たのか」を調べられなくなる。
    """
    document = ENGINES_DOC.read_text(encoding="utf-8")
    hashes = set(re.findall(r"\b[0-9a-f]{64}\b", dockerfile))
    assert hashes, "固定した sha256 が1つも無い"
    missing = sorted(value for value in hashes if value not in document)
    assert not missing, f"docs/engines.md に出典が無い sha256: {missing}"


def test_vina_is_verified_before_use(dockerfile: str) -> None:
    """Vina は取得したあと必ず照合する。GitHub の API は digest を返さない。"""
    assert "vina_${VINA_VERSION}_linux_x86_64" in dockerfile
    assert "sha256sum -c -" in dockerfile
    # 静的リンクであることの確認も残す（動的リンクなら実行時依存が要る）
    assert "not a dynamic executable" in dockerfile


def test_python_dependencies_come_from_the_lock_file(dockerfile: str) -> None:
    """Python の依存は `uv.lock` のとおりに入れる。`--frozen` を落とさない。"""
    syncs = re.findall(r"uv sync[^\n;]*", dockerfile)
    assert syncs, "uv sync が無い"
    for sync in syncs:
        assert "--frozen" in sync, f"--frozen が無い: {sync}"


def test_gpu_installs_the_verified_archives(dockerfile: str) -> None:
    body = without_comments(stage_body(dockerfile, "gpu"))
    assert "micromamba-${MICROMAMBA_VERSION}-0.tar.bz2" in body
    verify = body.index("sha256sum -c SHA256SUMS")
    index = body.index("python3.12 /tmp/build_channel.py")
    install = body.index("micromamba create")
    cleanup = body.index("rm -rf /tmp/ud2-channel")
    assert verify < index < install < cleanup
    assert "UNIDOCK2_CHANNEL" not in body[verify:]
    assert "curl " not in body[verify:]
    for expected in (
        "--override-channels",
        "--strict-channel-priority",
        "-c file:///tmp/ud2-channel",
        "-c https://conda.anaconda.org/conda-forge",
        "unidock2=${UNIDOCK2_VERSION}=${UNIDOCK2_BUILD}",
        "ambertools_stable=22.5=py310hf0f9f84_0",
        "msys_viparr_lpsolve55=1.7.359=py310h1eb418a_4",
    ):
        assert expected in body[install:cleanup]


def test_channel_metadata_comes_only_from_verified_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def extract(command: list[str | Path], *, check: bool) -> None:
        assert check and command[:3] == ["micromamba", "package", "extract"]
        info = Path(command[4]) / "info"
        info.mkdir()
        (info / "index.json").write_text(json.dumps({"depends": ["dep >=1"]}))

    monkeypatch.setattr(subprocess, "run", extract)
    linux = tmp_path / "linux-64"
    linux.mkdir()
    (linux / "a.conda").write_bytes(b"a")
    (linux / "b.tar.bz2").write_bytes(b"bc")
    (linux / "unverified.conda").write_bytes(b"ignored")
    (linux / "SHA256SUMS").write_text("aaaa  a.conda\nbbbb  b.tar.bz2\n")
    runpy.run_path(str(ROOT / "docker/build_channel.py"))["build_channel"](tmp_path)
    index = json.loads((linux / "repodata.json").read_text())
    assert index["packages.conda"] == {
        "a.conda": {"depends": ["dep >=1"], "sha256": "aaaa", "size": 1}
    }
    assert index["packages"] == {"b.tar.bz2": {"depends": ["dep >=1"], "sha256": "bbbb", "size": 2}}
    noarch = json.loads((tmp_path / "noarch/repodata.json").read_text())
    assert noarch["packages"] == noarch["packages.conda"] == {}


# --------------------------------------------------------------------------
# 段階8の受け入れ条件
# --------------------------------------------------------------------------
@pytest.mark.parametrize("target", TARGETS)
def test_stage_has_the_required_settings(dockerfile: str, target: str) -> None:
    body = stage_body(dockerfile, target)
    assert 'ENTRYPOINT ["ankyra"]' in body, "入口は ankyra そのものにする"
    assert "WORKDIR /work" in body, "作業場所は /work"
    assert "USER ${UID}:${GID}" in body, "非 root で動かす"
    assert "HEALTHCHECK" in body and "doctor" in body, "健康診断は doctor を使う"
    for label in (
        "org.opencontainers.image.title",
        "org.opencontainers.image.description",
        "org.opencontainers.image.source",
        "org.opencontainers.image.licenses",
    ):
        assert label in body, f"OCI のラベルが無い: {label}"


@pytest.mark.parametrize("target", TARGETS)
def test_uid_and_gid_are_build_arguments(dockerfile: str, target: str) -> None:
    """マウント先の所有者に合わせられるようにする。

    既定の 1000 で組むと、別の UID の利用者が `-v "$PWD:/work"` で書いた出力を
    読めなくなる。
    """
    body = stage_body(dockerfile, target)
    assert "ARG UID=1000" in body
    assert "ARG GID=1000" in body


@pytest.mark.parametrize("target", TARGETS)
def test_user_is_created_without_deleting_groups(dockerfile: str, target: str) -> None:
    """利用者を先に消し、**グループは消さずに使い回す。**

    ubuntu のイメージには UID 1000 の `ubuntu` がいて、その主グループが GID 1000
    なので、グループを先に消そうとすると
    `groupdel: cannot remove the primary group of user 'ubuntu'` で止まる。
    既定の UID/GID で gpu イメージが組めなかった原因がこれで、CI でしか現れなかった
    （手元では常に別の UID で組んでいた）。
    """
    # 注釈は読まない。`groupdel` は「使わない理由」を説明する注釈に出てくるので、
    # 本文だけを見ないと自分の説明文に引っかかる
    body = without_comments(stage_body(dockerfile, target))
    assert "groupdel" not in body, "グループを消すと他の利用者の主グループを壊す"
    user_delete = body.index("userdel")
    group_create = body.index("groupadd")
    assert user_delete < group_create, "利用者を消すより先にグループを作ってはいけない"
    assert "if ! getent group" in body, "同じ GID のグループは作らずに使い回す"


@pytest.mark.parametrize("target", TARGETS)
def test_openmp_runtime_is_installed(dockerfile: str, target: str) -> None:
    """LightGBM の wheel は同梱していない OpenMP ランタイムを要求する。

    `libgomp1` が無いと import の時点で落ちる（docs/engines.md §3）。
    """
    assert "libgomp1" in stage_body(dockerfile, target)


def test_cache_is_not_placed_in_the_mounted_directory(dockerfile: str) -> None:
    """キャッシュを `/work` の中に置かない。

    マウント元が別の利用者のものだと書けない。実際にこれで落ちた
    （`ANKYRA_CACHE_DIR=/work/...` にしていたときの PermissionError）。
    """
    assert "ANKYRA_CACHE_DIR=/work" not in dockerfile
    assert "HOME=/home/ankyra" in dockerfile


def test_dockerignore_keeps_the_context_small() -> None:
    """ビルドの文脈に `.venv` や `.git` を送らない。"""
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "*" in ignore, "既定で全部除外し、必要なものだけ戻す形にする"
    for needed in ("!pyproject.toml", "!uv.lock", "!src", "!docker/build_channel.py"):
        assert needed in ignore, f"イメージに必要なものが戻されていない: {needed}"


# --------------------------------------------------------------------------
# compose
# --------------------------------------------------------------------------
def test_compose_covers_both_targets() -> None:
    compose: dict[str, Any] = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services) == set(TARGETS)
    for target in TARGETS:
        assert services[target]["build"]["target"] == target
        assert services[target]["working_dir"] == "/work"
    # GPU の割り当ては枚数を定数で書かない（PLAN.md 10章）
    reservation = services["gpu"]["deploy"]["resources"]["reservations"]["devices"][0]
    assert reservation["driver"] == "nvidia"
    assert reservation["count"] == "all"


# --------------------------------------------------------------------------
# CI
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def workflow() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return loaded


def test_ci_pins_every_action_by_commit(workflow: dict[str, Any]) -> None:
    """行動（action）は版のタグではなくコミットで固定する。タグは差し替えられる。"""
    for job_name, job in workflow["jobs"].items():
        for step in job["steps"]:
            uses = step.get("uses")
            if uses is None:
                continue
            assert "@" in uses, f"{job_name}: 固定されていない行動 {uses}"
            reference = uses.split("@", 1)[1]
            assert re.fullmatch(r"[0-9a-f]{40}", reference), (
                f"{job_name}: コミットで固定されていない行動 {uses}"
            )


def test_ci_runs_the_checks_that_protect_the_invariants(workflow: dict[str, Any]) -> None:
    """ruff / mypy / テスト一式が CI に入っている。"""
    commands = "\n".join(
        step.get("run", "") for step in workflow["jobs"]["test"]["steps"] if "run" in step
    )
    assert "ruff format --check" in commands
    assert "ruff check" in commands
    assert "mypy" in commands
    assert "pytest" in commands
    # GPU のテストは走らせ手に GPU が無いので外す
    assert "not gpu and not multigpu" in commands


def test_ci_installs_vina_so_the_real_path_tests_are_not_skipped(
    workflow: dict[str, Any],
) -> None:
    """Vina が無いと `slow` の3件が**黙って飛ばされる**。

    飛ばされたことは成功と区別できないので、CI では必ず入れる。
    """
    commands = "\n".join(
        step.get("run", "") for step in workflow["jobs"]["test"]["steps"] if "run" in step
    )
    assert "vina_1.2.7_linux_x86_64" in commands
    # 入れた Vina も照合する（Dockerfile と同じ値）
    dockerfile_hashes = set(re.findall(r"\b[0-9a-f]{64}\b", DOCKERFILE.read_text(encoding="utf-8")))
    workflow_hashes = set(re.findall(r"\b[0-9a-f]{64}\b", commands))
    assert workflow_hashes, "CI で入れる Vina が照合されていない"
    assert workflow_hashes <= dockerfile_hashes, (
        f"Dockerfile と違う値を使っている: {sorted(workflow_hashes - dockerfile_hashes)}"
    )


def test_ci_publishes_three_kinds_of_tags(workflow: dict[str, Any]) -> None:
    """GHCR には 最新 / 版 / コミットSHA の3種で押す（PLAN.md 段階8）。"""
    steps = workflow["jobs"]["image"]["steps"]
    meta = next(step for step in steps if "metadata-action" in str(step.get("uses", "")))
    tags = meta["with"]["tags"]
    assert (
        "value=${{ matrix.target }},enable=${{ steps.publish.outputs.channel == 'main' }}" in tags
    )
    assert (
        "value=${{ matrix.target }}-${{ steps.publish.outputs.version }},"
        "enable=${{ steps.publish.outputs.channel == 'release' }}" in tags
    )
    assert "{{sha}}" in tags, "コミットSHA のタグが無い"
    assert "value=latest" in tags, "latest が無い"
    assert workflow["jobs"]["image"]["strategy"]["matrix"]["target"] == list(TARGETS)


def test_ci_publishes_only_from_main_and_release_tags(workflow: dict[str, Any]) -> None:
    """**公開するのは main とリリースタグだけ。**

    当初は `github.event_name != 'pull_request'` にしていたため、開発分岐
    （`implementation`）への push がドラフトの版を `:cpu` と `:cpu-0.1.0` として
    GHCR に公開し、README どおりに pull した利用者に未マージの版が届いていた。
    """
    steps = workflow["jobs"]["image"]["steps"]
    decide = next(step for step in steps if step.get("id") == "publish")
    assert "refs/heads/main" in decide["run"]
    assert "refs/tags/v" in decide["run"]

    gate = "steps.publish.outputs.enabled"
    build = next(step for step in steps if "build-push-action" in str(step.get("uses", "")))
    assert gate in build["with"]["push"], "公開の条件が公開判定を見ていない"
    assert gate in build["with"]["load"], "公開しないときは手元に読み込む"
    login = next(step for step in steps if "login-action" in str(step.get("uses", "")))
    assert gate in login["if"], "公開しないなら GHCR に入らない"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="CI uses Python 3.11+ for tomllib")
@pytest.mark.parametrize(
    ("event", "ref", "channel"),
    [
        ("push", "refs/heads/main", "main"),
        ("push", "refs/heads/implementation", "none"),
        ("push", "refs/tags/v1.2.3", "release"),
        ("push", "refs/tags/v1.2.4", "error"),
        ("pull_request", "refs/pull/2/merge", "none"),
        ("workflow_dispatch", "refs/tags/v1.2.3", "none"),
    ],
)
def test_ci_checks_version_before_publish(
    workflow: dict[str, Any], tmp_path: Path, event: str, ref: str, channel: str
) -> None:
    """CI の判定スクリプトを一時ディレクトリで実行する。"""
    steps = workflow["jobs"]["image"]["steps"]
    decide = next(step for step in steps if step.get("id") == "publish")
    login = next(step for step in steps if "login-action" in str(step.get("uses", "")))
    assert steps.index(decide) < steps.index(login)
    output = tmp_path / "output"
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n')
    result = subprocess.run(
        ["bash", "-ec", decide["run"]],
        cwd=tmp_path,
        env={
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REF": ref,
            "GITHUB_OUTPUT": str(output),
        },
        check=False,
    )
    if channel == "error":
        assert result.returncode != 0 and not output.exists()
    else:
        assert result.returncode == 0
        assert output.read_text().splitlines() == [
            "version=1.2.3",
            f"channel={channel}",
            f"enabled={str(channel != 'none').lower()}",
        ]
