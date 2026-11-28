"""Uni-Dock2 エンジン（GPU）。

実機で確認した仕様だけを使う（docs/engines.md §2）。要点を繰り返す。

- **設定は YAML 以外から渡せない。** 0.6.3 の ``unidock2 docking`` の引数は
  ``-r -l -lb -c -o -cf`` だけで、箱の大きさも乱数の種も GPU 番号も CLI に無い。
- **未知のキーは無言で捨てられる。** 公式 ``--help`` の例が示す ``Settings: size:``
  は実際のフィールド名 ``box_size`` と違い、そう書くと箱が既定の 30×30×30 のまま
  計算が走る。本ツールは**書き出す前に自分でキー名を検証する。**
- **``compute_center`` の既定が ``True``** で、拘束モードでは中心を再計算する。
  常に明示する。
- **中間ディレクトリは成功しても消えない。** ``temp_dir_name`` を指定して、
  本ツールが掃除する。
- **バッチ数の引数は無い。** 1回の呼び出しに渡す化合物の件数を自分で刻む。
- 出力 SDF のタグから結果を読む。``source_mol_idx`` と ``ud2_molecule_name`` で
  入力順に戻せる。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import yaml

from ankyra.engines.base import DockOutcome, DockRequest, PoseScore, order_by_input
from ankyra.errors import AnkyraError, EnvironmentNotReady, ErrorCode
from ankyra.io.atomic import atomic_write
from ankyra.logging_setup import get_logger

log = get_logger("engines.unidock2")

#: 1回の呼び出しを待つ上限（秒）。判断14 により1時間以上にする。
DEFAULT_BATCH_TIMEOUT_S: Final[float] = 3600.0

#: Uni-Dock2 0.6.3 の YAML の正式なキーと既定値（導入済みソースより実測）。
#: **ここに無いキーを書くと無言で捨てられる。** 書き出す前にこの表で検証する。
UNIDOCK2_CONFIG_SCHEMA: Final[dict[str, dict[str, Any]]] = {
    "Required": {
        "receptor": None,
        "ligand": None,
        "ligand_batch": None,
        "center": [0.0, 0.0, 0.0],
    },
    "Advanced": {
        "exhaustiveness": 512,
        "randomize": True,
        "mc_steps": 40,
        "opt_steps": -1,
        "refine_steps": 5,
        "num_pose": 10,
        "rmsd_limit": 1.0,
        "energy_range": 5.0,
        "seed": 1234567,
        "use_tor_lib": False,
        "energy_decomp": False,
    },
    "Hardware": {
        "n_cpu": None,
        "gpu_device_id": 0,
    },
    "Settings": {
        # 公式 --help の例は `size` と書いているが、実際のフィールド名はこちら
        "box_size": [30.0, 30.0, 30.0],
        "task": "screen",
        "search_mode": "balance",
    },
    "Preprocessing": {
        "construct_ff": False,
        "template_docking": False,
        "reference_sdf_file_name": None,
        "compute_center": True,
        "core_atom_mapping_dict_list": None,
        "covalent_ligand": False,
        "covalent_residue_atom_info_list": None,
        "preserve_receptor_hydrogen": False,
        "temp_dir_name": "/tmp",
        "engine_checkpoint": False,
        "output_receptor_dms_file_name": "receptor_parameterized.dms",
        "output_docking_pose_sdf_file_name": "unidock2_pose.sdf",
    },
}

#: 出力 SDF のタグ名（実測。docs/engines.md §2.10）。
TAG_SCORE: Final[str] = "vina_binding_free_energy"
TAG_INTRA: Final[str] = "vina_intra"
TAG_INTER: Final[str] = "vina_inter"
TAG_SOURCE_INDEX: Final[str] = "source_mol_idx"
TAG_MOLECULE_NAME: Final[str] = "ud2_molecule_name"


@dataclass(frozen=True)
class UniDock2Settings:
    """Uni-Dock2 の設定。YAML に書き出す値のうち、本ツールが決めるもの。"""

    exhaustiveness: int = 512
    num_pose: int = 10
    search_mode: str = "balance"
    energy_range: float = 5.0
    #: テンプレートドッキング（段階6）。
    template_docking: bool = False
    reference_sdf: str | None = None
    core_atom_mapping: list[dict[str, Any]] | None = None
    timeout_s: float = DEFAULT_BATCH_TIMEOUT_S


def unidock2_binary() -> str:
    """``unidock2`` の場所。無ければ導入方法つきで投げる。"""
    found = shutil.which("unidock2")
    if found is None:
        raise EnvironmentNotReady(
            ErrorCode.ENGINE_NOT_FOUND,
            "unidock2 が PATH に無い",
            "micromamba create -n ud2 -c http://quetz.dp.tech:8088/get/baymax "
            "-c conda-forge 'unidock2=0.6.3=cuda13_py310_2' python=3.10 で導入すること",
        )
    return found


def validate_config(config: dict[str, Any]) -> None:
    """YAML に書き出す前に、キー名を自分で検証する。

    Uni-Dock2 は未知のキーを**無言で捨てる**ので、綴りを間違えると
    エラーも警告も出ないまま既定値で計算が走る（docs/engines.md §2.6(a)）。
    同じ落とし穴を本ツールでは作らない。
    """
    unknown_sections = sorted(set(config) - set(UNIDOCK2_CONFIG_SCHEMA))
    if unknown_sections:
        raise AnkyraError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"Uni-Dock2 の設定に知らない区分がある: {', '.join(unknown_sections)}",
            f"使える区分は: {', '.join(UNIDOCK2_CONFIG_SCHEMA)}",
        )
    for section, values in config.items():
        known = UNIDOCK2_CONFIG_SCHEMA[section]
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise AnkyraError(
                ErrorCode.INVALID_CONFIG_FILE,
                f"Uni-Dock2 の設定 {section} に知らないキーがある: {', '.join(unknown)}",
                f"{section} で使えるキーは: {', '.join(sorted(known))}。"
                "Uni-Dock2 は未知のキーを無言で捨てるので、綴りを間違えると既定値で計算が走る",
                details={"section": section, "unknown": unknown, "known": sorted(known)},
            )


def build_config(
    *,
    receptor: Path,
    ligand_batch: Path,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    output_sdf: Path,
    temp_dir: Path,
    settings: UniDock2Settings,
    gpu_device_id: int = 0,
    seed: int | None = None,
) -> dict[str, Any]:
    """YAML に書き出す設定を**全項目明示で**組み立てる。

    「YAML に書かなかった項目は既定値が使われる」という仕様に対し、
    全項目を書き出すのが指示書5.2 の要求である。
    """
    config: dict[str, Any] = {
        section: dict(values) for section, values in UNIDOCK2_CONFIG_SCHEMA.items()
    }
    config["Required"].update(
        {
            "receptor": str(receptor),
            "ligand": None,
            "ligand_batch": str(ligand_batch),
            "center": [float(value) for value in center],
        }
    )
    config["Advanced"].update(
        {
            "exhaustiveness": settings.exhaustiveness,
            "num_pose": settings.num_pose,
            "energy_range": settings.energy_range,
            "seed": UNIDOCK2_CONFIG_SCHEMA["Advanced"]["seed"] if seed is None else int(seed),
        }
    )
    config["Hardware"].update({"gpu_device_id": int(gpu_device_id)})
    config["Settings"].update(
        {
            "box_size": [float(value) for value in size],
            "search_mode": settings.search_mode,
        }
    )
    config["Preprocessing"].update(
        {
            # 中心を勝手に再計算させない。明示した中心を使う
            "compute_center": False,
            "template_docking": settings.template_docking,
            "reference_sdf_file_name": settings.reference_sdf,
            "core_atom_mapping_dict_list": settings.core_atom_mapping,
            # 中間ディレクトリは成功しても消えないので、場所を指定して自分で掃除する
            "temp_dir_name": str(temp_dir),
            "output_docking_pose_sdf_file_name": str(output_sdf),
        }
    )
    validate_config(config)
    return config


def write_config(path: Path, config: dict[str, Any]) -> None:
    """設定を YAML に書く。原子的に差し替える。"""
    with atomic_write(path, newline="\n") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)


def write_ligand_batch(path: Path, ligands: list[Path]) -> None:
    """``-lb`` に渡す、1行1 SDF パスのテキストを書く。

    **バッチ数の引数が無いので、ここに書く件数が実質のバッチ数になる**
    （docs/engines.md §2.7）。
    """
    with atomic_write(path, newline="\n") as handle:
        for ligand in ligands:
            handle.write(f"{ligand.resolve()}\n")


def parse_pose_sdf(path: Path) -> dict[str, list[PoseScore]]:
    """出力 SDF を読み、``ud2_molecule_name`` の分子名ごとにポーズを集める。

    タグは実測で確認した名前を使う（docs/engines.md §2.10）。
    ``ud2_molecule_name`` は ``MOL_{添字}_unidock2_pose_{番号}`` の形なので、
    分子の区別には ``source_mol_idx`` を使う。
    """
    if not path.is_file():
        return {}

    poses_by_index: dict[str, list[PoseScore]] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    for block in text.split("$$$$"):
        if not block.strip():
            continue
        props = _sdf_properties(block)
        if TAG_SCORE not in props:
            continue
        index = props.get(TAG_SOURCE_INDEX, "")
        try:
            affinity = float(props[TAG_SCORE])
        except ValueError:
            continue
        pose = PoseScore(
            affinity=affinity,
            inter=_maybe_float(props.get(TAG_INTER)),
            intra=_maybe_float(props.get(TAG_INTRA)),
        )
        poses_by_index.setdefault(index, []).append(pose)
    return poses_by_index


def _sdf_properties(block: str) -> dict[str, str]:
    """SDF の1分子ぶんのタグを読む。"""
    props: dict[str, str] = {}
    lines = block.splitlines()
    position = 0
    while position < len(lines):
        line = lines[position].strip()
        if line.startswith(">") and "<" in line and ">" in line[1:]:
            name = line[line.index("<") + 1 : line.rindex(">")]
            value = lines[position + 1].strip() if position + 1 < len(lines) else ""
            props[name] = value
            position += 2
            continue
        position += 1
    return props


def _maybe_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def dock_batch(
    compounds: list[tuple[str, Path]],
    *,
    receptor: Path,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    workdir: Path,
    settings: UniDock2Settings,
    gpu_device_id: int,
    seed: int | None,
    keep_poses: bool,
    binary: str | None = None,
) -> list[DockOutcome]:
    """1バッチ（まとめて渡す化合物の組）をドッキングする。

    **この関数が GPU ワーカの実行単位である。** 作業ディレクトリは呼ぶ側が
    ワーカごとに分けて渡すので、``unidock2_temp`` が衝突しない。
    """
    if not compounds:
        return []

    resolved = binary if binary is not None else unidock2_binary()
    workdir.mkdir(parents=True, exist_ok=True)
    temp_dir = workdir / "ud2_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    batch_file = workdir / "ligand_batch.txt"
    output_sdf = workdir / "unidock2_pose.sdf"
    config_path = workdir / "config.yaml"

    write_ligand_batch(batch_file, [path for _, path in compounds])
    config = build_config(
        receptor=receptor,
        ligand_batch=batch_file,
        center=center,
        size=size,
        output_sdf=output_sdf,
        temp_dir=temp_dir,
        settings=settings,
        gpu_device_id=gpu_device_id,
        seed=seed,
    )
    write_config(config_path, config)

    # CUDA_VISIBLE_DEVICES でそのワーカが見る GPU を1枚に絞り、
    # あわせて gpu_device_id も指定する（PLAN.md 7.2）。
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_device_id)
    # 絞った後は見える GPU が1枚だけなので、設定側の番号は 0 にする
    config["Hardware"]["gpu_device_id"] = 0
    write_config(config_path, config)

    started = time.monotonic()
    try:
        completed = subprocess.run(
            [resolved, "docking", "-cf", str(config_path)],
            capture_output=True,
            text=True,
            timeout=settings.timeout_s,
            check=False,
            cwd=str(workdir),
            env=environment,
        )
    except subprocess.TimeoutExpired:
        return _all_failed(compounds, f"unidock2 が {settings.timeout_s:.0f} 秒を超えた", started)
    elapsed = time.monotonic() - started
    output = (completed.stdout + completed.stderr).strip()

    if completed.returncode != 0:
        return _all_failed(
            compounds,
            f"unidock2 が終了コード {completed.returncode} で失敗した: {output[-800:]}",
            started,
        )

    poses_by_index = parse_pose_sdf(output_sdf)
    outcomes: list[DockOutcome] = []
    for position, (compound_id, _) in enumerate(compounds):
        poses = poses_by_index.get(str(position), [])
        if not poses:
            outcomes.append(
                DockOutcome(
                    compound_id=compound_id,
                    score=None,
                    error="出力 SDF にこの化合物のポーズが無かった",
                    elapsed_s=elapsed / max(1, len(compounds)),
                )
            )
            continue
        outcomes.append(
            DockOutcome(
                compound_id=compound_id,
                score=min(pose.affinity for pose in poses),
                poses=poses,
                intra=poses[0].intra,
                pose_path=str(output_sdf) if keep_poses else None,
                elapsed_s=elapsed / max(1, len(compounds)),
            )
        )

    if not keep_poses:
        output_sdf.unlink(missing_ok=True)
    # 中間ディレクトリは成功しても消えないので、自分で掃除する
    shutil.rmtree(temp_dir, ignore_errors=True)
    return outcomes


def _all_failed(
    compounds: list[tuple[str, Path]], reason: str, started: float
) -> list[DockOutcome]:
    """バッチごと失敗したときの結果。呼ぶ側が分割して再実行できる。"""
    elapsed = time.monotonic() - started
    return [
        DockOutcome(
            compound_id=compound_id,
            score=None,
            error=reason,
            elapsed_s=elapsed / max(1, len(compounds)),
        )
        for compound_id, _ in compounds
    ]


@dataclass
class UniDock2Engine:
    """Uni-Dock2 エンジン。1GPU で、投入件数を刻んで回す。

    複数GPU は :mod:`ankyra.parallel.gpu` が受け持つ（段階5）。
    """

    settings: UniDock2Settings = field(default_factory=UniDock2Settings)
    #: 1回の呼び出しに渡す化合物の件数。``None`` なら自動調整に任せる。
    batch_size: int | None = None
    gpu_device_id: int = 0
    name: str = "unidock2"

    def dock(self, request: DockRequest) -> list[DockOutcome]:
        """依頼された化合物をドッキングし、入力順に結果を返す。"""
        from ankyra.parallel.gpu import run_batches

        binary = unidock2_binary()
        outcomes = run_batches(
            request.compounds,
            dock=lambda batch, workdir, gpu: dock_batch(
                batch,
                receptor=request.receptor,
                center=request.center,
                size=request.size,
                workdir=workdir,
                settings=self.settings,
                gpu_device_id=gpu,
                seed=request.seed,
                keep_poses=request.dump_poses,
                binary=binary,
            ),
            workdir=request.workdir,
            gpus=[self.gpu_device_id],
            batch_size=self.batch_size,
        )
        return order_by_input([cid for cid, _ in request.compounds], outcomes)


__all__ = [
    "DEFAULT_BATCH_TIMEOUT_S",
    "TAG_INTRA",
    "TAG_SCORE",
    "TAG_SOURCE_INDEX",
    "UNIDOCK2_CONFIG_SCHEMA",
    "UniDock2Engine",
    "UniDock2Settings",
    "build_config",
    "dock_batch",
    "parse_pose_sdf",
    "unidock2_binary",
    "validate_config",
    "write_config",
    "write_ligand_batch",
]
