"""AutoDock Vina エンジン（CPU）。

**設計の要点（PLAN.md 7.1）：Vina は1プロセス内のスレッド並列の効率が頭打ちになる。**
大量の化合物を処理する場合、スループットが最大になるのは「1化合物1プロセス、
各プロセス ``--cpu 1``、プロセス数＝物理コア数」である。これを既定にする。

`exhaustiveness` / `num_modes` / `cpu` は**独立した引数**にする（既存実装では
これらが1つの引数に連動していたが、新実装では分ける）。

出力の読み方は実機で確認した書式に従う（docs/engines.md §1.5）。

```
MODEL 1
REMARK VINA RESULT:    -7.460      0.000      0.000
REMARK INTER + INTRA:         -10.163
REMARK INTER:                  -9.859
REMARK INTRA:                  -0.304
REMARK UNBOUND:                -0.304
ENDMDL
```
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from ankyra.engines.base import DockOutcome, DockRequest, PoseScore, order_by_input
from ankyra.errors import EnvironmentNotReady, ErrorCode
from ankyra.logging_setup import get_logger

log = get_logger("engines.vina")

#: Vina の既定値（実機の ``--help`` で確認。docs/engines.md §1.3）。
VINA_DEFAULT_EXHAUSTIVENESS: Final[int] = 8
VINA_DEFAULT_NUM_MODES: Final[int] = 9
VINA_DEFAULT_ENERGY_RANGE: Final[float] = 3.0

#: 1化合物を待つ上限（秒）。判断14 により1時間以上にする。
DEFAULT_LIGAND_TIMEOUT_S: Final[float] = 3600.0

_NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?=\s|$)"
_RESULT_RE = re.compile(rf"^REMARK\s+VINA\s+RESULT:\s*{_NUMBER}\s+{_NUMBER}\s+{_NUMBER}")
_LABELLED_RE = re.compile(rf"^REMARK\s+(INTER \+ INTRA|INTER|INTRA|UNBOUND):\s*{_NUMBER}")

_LABEL_TO_FIELD: Final[dict[str, str]] = {
    "INTER + INTRA": "inter_plus_intra",
    "INTER": "inter",
    "INTRA": "intra",
    "UNBOUND": "unbound",
}


def parse_vina_output(text: str) -> list[PoseScore]:
    """Vina が書いた PDBQT から各ポーズのスコアを読む。

    ``MODEL`` ごとに1ポーズとして読む。``REMARK VINA RESULT`` が無い ``MODEL`` は
    読み飛ばす（ポーズが無いという意味であり、エラーではない）。
    """
    poses: list[PoseScore] = []
    current: dict[str, float] | None = None

    for line in text.splitlines():
        if line.startswith(("MODEL", "ENDMDL")):
            current = None
            continue
        result = _RESULT_RE.match(line)
        if result is not None:
            current = {
                "affinity": float(result.group(1)),
                "rmsd_lb": float(result.group(2)),
                "rmsd_ub": float(result.group(3)),
            }
            poses.append(
                PoseScore(
                    affinity=current["affinity"],
                    rmsd_lb=current["rmsd_lb"],
                    rmsd_ub=current["rmsd_ub"],
                )
            )
            continue
        labelled = _LABELLED_RE.match(line)
        if labelled is not None and current is not None:
            field_name = _LABEL_TO_FIELD[labelled.group(1)]
            # PoseScore は凍結しているので、最後のポーズを作り直して差し替える
            last = poses[-1]
            poses[-1] = PoseScore(
                affinity=last.affinity,
                rmsd_lb=last.rmsd_lb,
                rmsd_ub=last.rmsd_ub,
                inter=float(labelled.group(2)) if field_name == "inter" else last.inter,
                intra=float(labelled.group(2)) if field_name == "intra" else last.intra,
                inter_plus_intra=(
                    float(labelled.group(2))
                    if field_name == "inter_plus_intra"
                    else last.inter_plus_intra
                ),
                unbound=(float(labelled.group(2)) if field_name == "unbound" else last.unbound),
            )
    return poses


@dataclass(frozen=True)
class VinaSettings:
    """Vina の設定。``exhaustiveness`` / ``num_modes`` / ``cpu`` は独立である。"""

    exhaustiveness: int = VINA_DEFAULT_EXHAUSTIVENESS
    num_modes: int = VINA_DEFAULT_NUM_MODES
    energy_range: float = VINA_DEFAULT_ENERGY_RANGE
    #: 1プロセスが使うスレッド数。プロセス並列と併用するので既定は1。
    cpu_per_worker: int = 1
    scoring: str = "vina"
    timeout_s: float = DEFAULT_LIGAND_TIMEOUT_S


def vina_binary() -> str:
    """``vina`` の場所。無ければ導入方法つきで投げる。"""
    found = shutil.which("vina")
    if found is None:
        raise EnvironmentNotReady(
            ErrorCode.ENGINE_NOT_FOUND,
            "vina が PATH に無い",
            "https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/"
            "vina_1.2.7_linux_x86_64 を取得し、chmod +x して PATH に置くこと",
        )
    return found


def build_command(
    *,
    binary: str,
    receptor: Path,
    ligand: Path,
    out: Path,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    settings: VinaSettings,
    seed: int | None,
) -> list[str]:
    """1化合物ぶんのコマンドを組み立てる。

    ``--dry-run`` でそのまま表示できるように、副作用を持たない関数にしている。
    """
    command = [
        binary,
        "--receptor",
        str(receptor),
        "--ligand",
        str(ligand),
        "--out",
        str(out),
        "--center_x",
        f"{center[0]}",
        "--center_y",
        f"{center[1]}",
        "--center_z",
        f"{center[2]}",
        "--size_x",
        f"{size[0]}",
        "--size_y",
        f"{size[1]}",
        "--size_z",
        f"{size[2]}",
        "--exhaustiveness",
        str(settings.exhaustiveness),
        "--num_modes",
        str(settings.num_modes),
        "--energy_range",
        f"{settings.energy_range}",
        "--cpu",
        str(settings.cpu_per_worker),
        "--scoring",
        settings.scoring,
        # 進捗の星印を出させない（標準エラー出力を汚さない）
        "--verbosity",
        "0",
    ]
    if seed is not None:
        command += ["--seed", str(seed)]
    return command


def dock_one(
    compound_id: str,
    ligand: Path,
    *,
    receptor: Path,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    outdir: Path,
    settings: VinaSettings,
    seed: int | None,
    keep_pose: bool,
    binary: str | None = None,
) -> DockOutcome:
    """1化合物をドッキングする。**この関数が並列実行の単位である。**

    別プロセスで走るので、外の状態に触らない。失敗は例外にせず
    :class:`DockOutcome` の ``error`` に入れて返す（1件の失敗で全体を止めない）。

    ``binary`` は呼ぶ側が一度だけ解決して渡す。ワーカごとに探し直さないため、
    そして**エンジンが無い場合は化合物ごとの失敗ではなく実行環境の不足として
    即座に失敗させる**ため（そうしないと同じ失敗が件数ぶん並ぶだけになる）。
    """
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{ligand.stem}_out.pdbqt"
    started = time.monotonic()
    try:
        resolved = binary if binary is not None else vina_binary()
        command = build_command(
            binary=resolved,
            receptor=receptor,
            ligand=ligand,
            out=out_path,
            center=center,
            size=size,
            settings=settings,
            seed=seed,
        )
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=settings.timeout_s,
            check=False,
        )
        elapsed = time.monotonic() - started
        if completed.returncode != 0:
            return DockOutcome(
                compound_id=compound_id,
                score=None,
                error=(
                    f"vina が終了コード {completed.returncode} で失敗した: "
                    f"{(completed.stdout + completed.stderr).strip()[-500:]}"
                ),
                elapsed_s=elapsed,
            )
        if not out_path.is_file():
            return DockOutcome(
                compound_id=compound_id,
                score=None,
                error="vina が出力ファイルを作らなかった",
                elapsed_s=elapsed,
            )
        poses = parse_vina_output(out_path.read_text(encoding="utf-8", errors="replace"))
        if not poses:
            return DockOutcome(
                compound_id=compound_id,
                score=None,
                error="出力に REMARK VINA RESULT が無かった（ポーズが得られなかった）",
                elapsed_s=elapsed,
            )
        pose_path: str | None = None
        if keep_pose:
            pose_path = str(out_path)
        else:
            out_path.unlink(missing_ok=True)
        return DockOutcome(
            compound_id=compound_id,
            score=min(pose.affinity for pose in poses),
            poses=poses,
            intra=poses[0].intra,
            pose_path=pose_path,
            elapsed_s=elapsed,
        )
    except subprocess.TimeoutExpired:
        return DockOutcome(
            compound_id=compound_id,
            score=None,
            error=f"vina が {settings.timeout_s:.0f} 秒を超えた",
            elapsed_s=time.monotonic() - started,
        )
    except Exception as exc:
        return DockOutcome(
            compound_id=compound_id,
            score=None,
            error=f"{type(exc).__name__}: {exc}",
            elapsed_s=time.monotonic() - started,
        )


@dataclass
class VinaEngine:
    """Vina エンジン。既定はプロセス並列（1化合物1プロセス、``--cpu 1``）。"""

    settings: VinaSettings = field(default_factory=VinaSettings)
    #: ワーカ数。``None`` なら使えるCPU数から決める。
    workers: int | None = None
    name: str = "vina"
    #: 実際に立てたワーカ数。``dock()`` が記録する。
    used_workers: int | None = None
    #: エンジンに渡したシード。``dock()`` が記録する。
    used_seed: int | None = None

    def describe(self) -> dict[str, Any]:
        """解決後の設定。``--json`` の出力に載せる。"""
        return {
            "engine": self.name,
            "exhaustiveness": self.settings.exhaustiveness,
            "num_modes": self.settings.num_modes,
            "cpu_per_worker": self.settings.cpu_per_worker,
            "workers": self.used_workers if self.used_workers is not None else self.workers,
            "seed": self.used_seed,
            # **Vina 1.2.7 が自動シードを使う条件は2つある。**
            # シードを渡さない場合（`--seed` 省略）と、`seed == 0` の場合
            # （内部で `auto_seed()` を呼ぶ）。どちらもその実行は再現しないので、
            # 機械が読める形で出す。0 を別の値に書き換えることはしない
            # （利用者が指定した種と実際の種が食い違うため）。
            "seed_is_auto": self.used_seed is None or self.used_seed == 0,
        }

    def dock(
        self,
        request: DockRequest,
        *,
        on_progress: Callable[[DockOutcome], None] | None = None,
    ) -> list[DockOutcome]:
        """依頼された化合物をドッキングし、入力順に結果を返す。"""
        from ankyra.parallel.cpu import default_workers, map_unordered

        # エンジンが無い場合はここで止める。化合物ごとの失敗として件数ぶん
        # 並べるのではなく、実行環境の不足（終了コード4）として返す。
        binary = vina_binary()
        kwargs = {
            "receptor": request.receptor,
            "center": request.center,
            "size": request.size,
            "outdir": request.workdir / "poses",
            "settings": self.settings,
            "seed": request.seed,
            "keep_pose": request.dump_poses,
            "binary": binary,
        }
        ids = [cid for cid, _ in request.compounds]

        def tasks() -> Iterator[tuple[Any, ...]]:
            for cid, path in request.compounds:
                yield cid, path, kwargs
            if request.remaining_compounds is not None:
                for cid, path, _ in request.remaining_compounds:
                    ids.append(cid)
                    yield cid, path, kwargs

        self.used_seed = request.seed
        if request.seed is None or request.seed == 0:
            log.warning(
                "この実行の Vina は自動シードを使うので再現しない（%s）。"
                "再現させたいなら 0 以外の整数を --seed に指定すること",
                "--seed を指定していない" if request.seed is None else "--seed 0 を指定した",
            )
        requested = self.workers if self.workers is not None else default_workers()
        if request.remaining_compounds is None:
            requested = min(requested, len(request.compounds))
        outcomes = map_unordered(
            dock_one,
            tasks(),
            workers=requested,
            on_result=on_progress,
            stop_requested=request.stop_requested,
        )
        self.used_workers = min(requested, len(outcomes))
        if request.stop_requested and request.stop_requested():
            done = {o.compound_id for o in outcomes}
            ids = [cid for cid in ids if cid in done]
        return order_by_input(ids, outcomes)


__all__ = [
    "DEFAULT_LIGAND_TIMEOUT_S",
    "VINA_DEFAULT_ENERGY_RANGE",
    "VINA_DEFAULT_EXHAUSTIVENESS",
    "VINA_DEFAULT_NUM_MODES",
    "VinaEngine",
    "VinaSettings",
    "build_command",
    "dock_one",
    "parse_vina_output",
    "vina_binary",
]
