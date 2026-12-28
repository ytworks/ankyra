"""実行環境の検査（PLAN.md 6.3）。

検査するもの:

- ``vina`` バイナリの有無と版、``--version`` の実出力
- Meeko / Open Babel / ``prepare_receptor`` の有無
- ``unidock2`` と ``ud2`` の有無と版
- RDKit / LightGBM / Optuna の版
- CUDA の有無、ドライバ版、GPU の枚数・モデル名・メモリ量
- 書き込み可能な作業ディレクトリ

不足しているものには導入コマンドを ``hint`` に出す。

AIエージェントが本当に知りたいのは「結局どちらのエンジンが使えるのか」なので、
個々の検査結果に加えて ``capabilities`` でそれを直接答える。
"""

from __future__ import annotations

import contextlib
import importlib.metadata as metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

from ankyra import PROGRAM_NAME, __version__

#: 外部コマンドの ``--version`` を待つ上限（秒）。環境検査で固まらせない。
VERSION_TIMEOUT_S: Final[float] = 15.0

Status = Literal["ok", "missing", "error"]

#: 検査項目がどの機能に必要か。`required` が1つでも欠けたら終了コード4。
Requirement = Literal["required", "vina", "unidock2", "optional"]


class Check(BaseModel):
    """検査1件の結果。"""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="検査項目の名前")
    status: Status = Field(description="ok / missing / error")
    requirement: Requirement = Field(
        description="どの機能に必要か。required が1つでも欠けたら終了コード4"
    )
    detail: str = Field(description="人間向けの説明")
    version: str | None = Field(default=None, description="検出した版")
    path: str | None = Field(default=None, description="見つかった場所")
    hint: str | None = Field(default=None, description="不足しているときに次に取るべき操作")
    output: str | None = Field(
        default=None, description="--version などの実出力。推測ではなく事実を残すため"
    )

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class GpuInfo(BaseModel):
    """GPU 1枚の情報。"""

    model_config = ConfigDict(frozen=True)

    index: int = Field(description="GPU の番号")
    name: str = Field(description="モデル名")
    memory_total_mib: int = Field(description="搭載メモリ量（MiB）")
    memory_used_mib: int = Field(description="使用中のメモリ量（MiB）")


class DoctorReport(BaseModel):
    """``doctor`` の出力全体。"""

    program: str
    version: str
    checks: list[Check] = Field(default_factory=list)
    gpus: list[GpuInfo] = Field(default_factory=list)
    driver_version: str | None = None
    cuda_version: str | None = None
    host: dict[str, Any] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ok(self) -> bool:
        """`required` の検査がすべて通ったか。"""
        return all(check.ok for check in self.checks if check.requirement == "required")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def capabilities(self) -> dict[str, bool]:
        """結局どのエンジンが使えるのか。AIエージェントが本当に知りたいのはこれ。"""
        return {
            "vina": self._group_ok("vina"),
            "unidock2": self._group_ok("unidock2") and bool(self.gpus),
        }

    def _group_ok(self, requirement: Requirement) -> bool:
        group = [c for c in self.checks if c.requirement in ("required", requirement)]
        return all(check.ok for check in group)

    def to_dict(self) -> dict[str, Any]:
        """標準出力に出す1個の JSON オブジェクト。"""
        return self.model_dump(mode="json")

    def missing(self) -> list[Check]:
        """通らなかった検査。"""
        return [check for check in self.checks if not check.ok]


# --------------------------------------------------------------------------
# 下請け
# --------------------------------------------------------------------------
def _run(command: list[str]) -> tuple[int, str]:
    """外部コマンドを走らせ、終了コードと出力（stdout+stderr）を返す。"""
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, f"{type(exc).__name__}: {exc}"
    return completed.returncode, (completed.stdout + completed.stderr).strip()


def _package_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def find_ud2_binary(unidock2_path: str | None) -> Path | None:
    """``ud2``（計算本体）の場所を探す。

    ``ud2`` は PATH に出ない。実体は
    ``<prefix>/lib/python3.X/site-packages/unidock_engine/api/python/bin/ud2`` にある
    （docs/engines.md §2.2 で実測）。``unidock2`` の場所から prefix を割り出して探す。
    """
    direct = shutil.which("ud2")
    if direct:
        return Path(direct)
    if unidock2_path is None:
        return None
    prefix = Path(unidock2_path).resolve().parent.parent
    for candidate in sorted(
        prefix.glob("lib/python3.*/site-packages/unidock_engine/api/python/bin/ud2")
    ):
        if candidate.is_file():
            return candidate
    return None


# --------------------------------------------------------------------------
# 個々の検査
# --------------------------------------------------------------------------
def check_vina() -> Check:
    """``vina`` バイナリの有無と版。``--version`` の実出力も残す。"""
    path = shutil.which("vina")
    if path is None:
        return Check(
            name="vina",
            status="missing",
            requirement="vina",
            detail="vina バイナリが PATH に無い",
            hint=(
                "https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/"
                "vina_1.2.7_linux_x86_64 を取得し、chmod +x して PATH に置くこと"
            ),
        )
    code, output = _run([path, "--version"])
    if code != 0:
        return Check(
            name="vina",
            status="error",
            requirement="vina",
            detail="vina --version が失敗した",
            path=path,
            output=output,
            hint="バイナリが壊れている可能性がある。再取得すること",
        )
    # 実出力は "AutoDock Vina v1.2.7"
    version = output.split()[-1].lstrip("v") if output else None
    return Check(
        name="vina",
        status="ok",
        requirement="vina",
        detail="使用可能",
        version=version,
        path=path,
        output=output,
    )


def check_unidock2() -> tuple[Check, Check]:
    """``unidock2`` と ``ud2`` の有無と版。"""
    path = shutil.which("unidock2")
    install_hint = (
        "micromamba create -n ud2 -c http://quetz.dp.tech:8088/get/baymax -c conda-forge "
        "'unidock2=0.6.3=cuda13_py310_2' python=3.10 （Python 3.10 固定・要 NVIDIA GPU）"
    )
    if path is None:
        missing = Check(
            name="unidock2",
            status="missing",
            requirement="unidock2",
            detail="unidock2 が PATH に無い",
            hint=install_hint,
        )
        return missing, Check(
            name="ud2",
            status="missing",
            requirement="unidock2",
            detail="unidock2 が無いため ud2 も見つからない",
            hint=install_hint,
        )

    code, output = _run([path, "--version"])
    # 版は飾り文字（アスキーアート）の後ろに "unidock2 0.6.3" の形で出る
    version = None
    for line in reversed(output.splitlines()):
        token = line.strip()
        if token.startswith("unidock2 "):
            version = token.split()[-1]
            break
    engine_check = Check(
        name="unidock2",
        status="ok" if code == 0 else "error",
        requirement="unidock2",
        detail="使用可能" if code == 0 else "unidock2 --version が失敗した",
        version=version,
        path=path,
        output=output,
        hint=None if code == 0 else install_hint,
    )

    ud2_path = find_ud2_binary(path)
    if ud2_path is None:
        ud2_check = Check(
            name="ud2",
            status="missing",
            requirement="unidock2",
            detail="計算本体 ud2 が見つからない",
            hint=install_hint,
        )
    else:
        ud2_code, ud2_output = _run([str(ud2_path), "--version"])
        ud2_version = None
        for line in reversed(ud2_output.splitlines()):
            if "Engine Version" in line:
                ud2_version = line.split(":")[-1].strip()
                break
        ud2_check = Check(
            name="ud2",
            status="ok" if ud2_code == 0 else "error",
            requirement="unidock2",
            detail="使用可能" if ud2_code == 0 else "ud2 --version が失敗した",
            version=ud2_version,
            path=str(ud2_path),
            output=ud2_output,
            hint=None if ud2_code == 0 else install_hint,
        )
    return engine_check, ud2_check


def check_ligand_preparation() -> list[Check]:
    """配位子・受容体の PDBQT 化に使う道具。

    **配位子は Meeko だけ、受容体は Meeko か Open Babel。**
    `to_pdbqt()`（配位子）は Meeko を無条件に import するので、配位子側に
    Open Babel のフォールバックは無い。能力判定をこれに合わせる。
    ADFRsuite の ``prepare_receptor`` は conda-forge に無いため任意扱い
    （docs/engines.md §3）。
    """
    checks: list[Check] = []

    meeko_version = _package_version("meeko")
    meeko_scripts = {
        name: shutil.which(name) for name in ("mk_prepare_ligand.py", "mk_prepare_receptor.py")
    }
    found_scripts = {name: p for name, p in meeko_scripts.items() if p}
    # 版が取れるだけでは足りない。meeko 0.8.0 は Requires-Dist を1つも宣言していないのに
    # meeko/__init__.py が gemmi を import するため、gemmi が無いと import が失敗する。
    # LightGBM の OpenMP と同じ型の落とし穴なので、実際に import して確かめる。
    meeko_import_failure = _import_failure("meeko") if meeko_version is not None else None
    meeko_ok = meeko_version is not None and meeko_import_failure is None
    checks.append(
        Check(
            name="meeko",
            status=(
                "ok" if meeko_ok else ("error" if meeko_import_failure is not None else "missing")
            ),
            # 個々の道具は任意扱いにする。「配位子を PDBQT にできるか」は
            # 下の ligand_prep でまとめて判定する（どちらか一方あれば足りる）。
            requirement="optional",
            detail=(
                "配位子・受容体の PDBQT 化に使う（第一選択）。import できることも確認した"
                if meeko_ok
                else (
                    f"Meeko {meeko_version} は入っているが import できない"
                    if meeko_import_failure is not None
                    else "Meeko が無い。Open Babel にフォールバックする"
                )
            ),
            output=meeko_import_failure,
            version=meeko_version,
            path=", ".join(found_scripts.values()) or None,
            hint=(
                None
                if meeko_ok
                else (
                    "pip install gemmi を入れること（meeko は宣言していないが import で必要）"
                    if meeko_import_failure is not None
                    else "pip install meeko gemmi を入れること"
                )
            ),
        )
    )

    obabel = shutil.which("obabel")
    obabel_ok = False
    if obabel is None:
        checks.append(
            Check(
                name="openbabel",
                status="missing",
                requirement="optional",
                detail="Open Babel が無い（Meeko が使えるなら不要）",
                hint="micromamba install -c conda-forge openbabel",
            )
        )
    else:
        code, output = _run([obabel, "-V"])
        obabel_ok = code == 0
        checks.append(
            Check(
                name="openbabel",
                status="ok" if obabel_ok else "error",
                requirement="optional",
                detail="Meeko が使えないときのフォールバック",
                version=output.split()[-1] if obabel_ok and output else None,
                path=obabel,
                output=output or None,
            )
        )

    # Vina は PDBQT しか受け取らないので、SMILES から計算するには
    # Meeko か Open Babel のどちらかが必ず必要。両方無ければ vina は使えない。
    # （Uni-Dock2 は SDF を受け取るのでこの検査は要らない）
    # **実装に合わせる。** `prep/ligand.py` の `to_pdbqt()` は Meeko を無条件に
    # import する。配位子側に Open Babel の経路は**無い**（受容体側にはある）。
    # ここで `meeko or obabel` を可としていたため、Meeko が import できず
    # Open Babel がある環境で `capabilities.vina=true` と答えたあと、
    # 配位子の変換が全件失敗していた。能力判定は実装できていることだけを言う。
    checks.append(
        Check(
            name="ligand_prep",
            status="ok" if meeko_ok else "missing",
            requirement="vina",
            detail=(
                "配位子を PDBQT に変換できる（meeko）"
                if meeko_ok
                else (
                    "配位子を PDBQT に変換する手段が無い。Vina は PDBQT しか受け取らず、"
                    "配位子の変換は Meeko だけで行う"
                    + ("（Open Babel は受容体側のみで使う）" if obabel_ok else "")
                )
            ),
            hint=(
                None
                if meeko_ok
                else "pip install meeko を入れること（Open Babel では配位子の変換はできない）"
            ),
        )
    )

    prepare_receptor = shutil.which("prepare_receptor")
    checks.append(
        Check(
            name="prepare_receptor",
            status="ok" if prepare_receptor else "missing",
            requirement="optional",
            detail=(
                "ADFRsuite の受容体前処理（任意）"
                if prepare_receptor
                else "ADFRsuite が無い。受容体は Meeko で処理する"
            ),
            path=prepare_receptor,
            hint=(
                None
                if prepare_receptor
                else "必須ではない。ADFRsuite は conda-forge に無く、CCSB から別途入手する"
            ),
        )
    )
    return checks


#: 検査する Python パッケージ: 配布名 -> (import する名前, 導入コマンド)
_REQUIRED_PACKAGES: Final[dict[str, tuple[str, str]]] = {
    "rdkit": ("rdkit", "pip install rdkit"),
    "lightgbm": ("lightgbm", "pip install lightgbm"),
    "optuna": ("optuna", "pip install optuna"),
    "optuna-integration": (
        "optuna_integration",
        "pip install 'optuna-integration[lightgbm]'",
    ),
    "scikit-learn": ("sklearn", "pip install scikit-learn"),
    "numpy": ("numpy", "pip install numpy"),
    "pandas": ("pandas", "pip install pandas"),
}

#: OpenMP ランタイムが見つからないときの直し方。
_OPENMP_REMEDIATION: Final[dict[str, str]] = {
    "Linux": "apt-get install -y libgomp1   （または dnf install libgomp）",
    "Darwin": "brew install libomp",
}


def _looks_like_openmp_failure(message: str) -> bool:
    lowered = message.lower()
    return any(token in lowered for token in ("libomp", "libgomp", "omp.dll", "openmp"))


def check_python_packages() -> list[Check]:
    """RDKit / LightGBM / Optuna などの版。能動学習に必須のもの。

    **版が取れるだけでは足りないので、実際に import して確かめる。**
    LightGBM の wheel は同梱していない OpenMP ランタイム（Linux なら
    ``libgomp.so.1``）にリンクしており、pip / uv は何も言わずに入れる。
    失敗するのは最初の import のときで、しかも何をすればよいか分からない
    dlopen のエラーになる。``importlib.metadata`` だけを見ると
    「入っているのに動かない」状態を OK と報告してしまう。
    """
    checks: list[Check] = []
    for distribution, (module_name, install) in _REQUIRED_PACKAGES.items():
        version = _package_version(distribution)
        if version is None:
            checks.append(
                Check(
                    name=distribution,
                    status="missing",
                    requirement="required",
                    detail=f"{distribution} が入っていない",
                    hint=install,
                )
            )
            continue

        failure = _import_failure(module_name)
        if failure is None:
            checks.append(
                Check(
                    name=distribution,
                    status="ok",
                    requirement="required",
                    detail="能動学習に必要。import できることも確認した",
                    version=version,
                )
            )
            continue

        hint = install
        if _looks_like_openmp_failure(failure):
            hint = _OPENMP_REMEDIATION.get(
                platform.system(), "この環境向けの OpenMP ランタイムを入れること"
            )
        checks.append(
            Check(
                name=distribution,
                status="error",
                requirement="required",
                detail=f"{distribution} {version} は入っているが import できない",
                version=version,
                output=failure,
                hint=hint,
            )
        )
    return checks


def _import_failure(module_name: str) -> str | None:
    """``module_name`` を import してみて、失敗したらその理由を返す。"""
    import importlib

    try:
        importlib.import_module(module_name)
    except BaseException as exc:
        # native ライブラリの読み込み失敗は ImportError だけでなく OSError や
        # その他何でも起こりうるので、広く捕まえて理由をそのまま返す。
        return f"{type(exc).__name__}: {exc}"
    return None


def collect_gpus() -> tuple[list[GpuInfo], str | None, str | None, Check]:
    """GPU の枚数・モデル名・メモリ量と、ドライバ版・CUDA 版。

    pynvml（nvidia-ml-py）を先に試し、無ければ ``nvidia-smi`` の出力を使う。
    """
    gpus, driver, cuda = _collect_gpus_via_nvml()
    source = "pynvml"
    if not gpus:
        gpus, driver, cuda = _collect_gpus_via_smi()
        source = "nvidia-smi"

    from ankyra.errors import EnvironmentNotReady
    from ankyra.parallel.gpu import visible_device_mask

    try:
        allowed = visible_device_mask()
    except EnvironmentNotReady as exc:
        return (
            [],
            driver,
            cuda,
            Check(
                name="gpu",
                status="error",
                requirement="unidock2",
                detail=exc.message,
                hint=exc.hint,
            ),
        )
    if allowed is not None:
        gpus = [gpu for gpu in gpus if gpu.index in allowed]
    if gpus:
        check = Check(
            name="gpu",
            status="ok",
            requirement="unidock2",
            detail=f"{len(gpus)} 枚の GPU を検出（{source} 経由）",
            version=driver,
        )
    else:
        check = Check(
            name="gpu",
            status="missing",
            requirement="unidock2",
            detail="NVIDIA GPU を検出できない",
            hint="Uni-Dock2 には NVIDIA GPU と CUDA 13 系のドライバが必要。vina なら CPU だけで動く",
        )
    return gpus, driver, cuda, check


def _collect_gpus_via_nvml() -> tuple[list[GpuInfo], str | None, str | None]:
    try:
        import pynvml
    except ImportError:
        return [], None, None
    try:
        pynvml.nvmlInit()
    except Exception:
        return [], None, None
    try:
        driver = _nvml_text(pynvml.nvmlSystemGetDriverVersion())
        cuda = None
        try:
            raw = pynvml.nvmlSystemGetCudaDriverVersion()
            cuda = f"{raw // 1000}.{(raw % 1000) // 10}"
        except Exception:
            cuda = None
        gpus: list[GpuInfo] = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpus.append(
                GpuInfo(
                    index=index,
                    name=_nvml_text(pynvml.nvmlDeviceGetName(handle)),
                    memory_total_mib=int(memory.total) // (1024 * 1024),
                    memory_used_mib=int(memory.used) // (1024 * 1024),
                )
            )
        return gpus, driver, cuda
    except Exception:
        return [], None, None
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def _nvml_text(value: object) -> str:
    """pynvml は版によって str か bytes を返す。"""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _collect_gpus_via_smi() -> tuple[list[GpuInfo], str | None, str | None]:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return [], None, None
    code, output = _run(
        [
            smi,
            "--query-gpu=index,name,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if code != 0:
        return [], None, None
    gpus: list[GpuInfo] = []
    driver: str | None = None
    for line in output.splitlines():
        parts = [cell.strip() for cell in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append(
                GpuInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    memory_total_mib=int(float(parts[2])),
                    memory_used_mib=int(float(parts[3])),
                )
            )
        except ValueError:
            continue
        driver = parts[4]
    return gpus, driver, None


def check_workdir(path: str | Path | None = None) -> Check:
    """書き込み可能な作業ディレクトリがあるか。実際に書いて確かめる。"""
    target = Path(path) if path is not None else Path.cwd()
    try:
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target, prefix=f".{PROGRAM_NAME}-probe-"):
            pass
    except OSError as exc:
        return Check(
            name="workdir",
            status="error",
            requirement="required",
            detail=f"作業ディレクトリに書き込めない: {exc}",
            path=str(target),
            hint="書き込み可能なディレクトリで実行するか、--resultpath に書き込める場所を指定すること",
        )
    return Check(
        name="workdir",
        status="ok",
        requirement="required",
        detail="書き込み可能",
        path=str(target),
    )


# --------------------------------------------------------------------------
# まとめ
# --------------------------------------------------------------------------
def run_doctor(*, workdir: str | Path | None = None) -> DoctorReport:
    """すべての検査を走らせて1個の報告にまとめる。"""
    report = DoctorReport(program=PROGRAM_NAME, version=__version__)

    report.host = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_usable": _usable_cpu_count(),
    }

    report.checks.append(check_workdir(workdir))
    report.checks.extend(check_python_packages())
    report.checks.append(check_vina())
    report.checks.extend(check_ligand_preparation())
    engine_check, ud2_check = check_unidock2()
    report.checks.append(engine_check)
    report.checks.append(ud2_check)

    gpus, driver, cuda, gpu_check = collect_gpus()
    report.gpus = gpus
    report.driver_version = driver
    report.cuda_version = cuda
    report.checks.append(gpu_check)

    return report


def _usable_cpu_count() -> int:
    """このプロセスが実際に使えるCPU数。

    コンテナの CPU 制限を見るため、``os.process_cpu_count``（Python 3.13+）と
    ``os.sched_getaffinity`` を順に試し、どちらも無ければ ``os.cpu_count`` に落ちる。
    """
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        value = process_cpu_count()
        if value:
            return int(value)
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        return len(sched_getaffinity(0))
    return os.cpu_count() or 1


__all__ = [
    "Check",
    "DoctorReport",
    "GpuInfo",
    "check_vina",
    "check_workdir",
    "find_ud2_binary",
    "run_doctor",
]
