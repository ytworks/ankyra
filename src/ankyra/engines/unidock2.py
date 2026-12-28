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
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import yaml

from ankyra.engines.base import DockOutcome, DockRequest, PoseScore, order_by_input
from ankyra.errors import UNIDOCK2_INSTALL_HINT, AnkyraError, EnvironmentNotReady, ErrorCode
from ankyra.io.atomic import atomic_write
from ankyra.logging_setup import get_logger
from ankyra.parallel.gpu import BATCH_TUNING_FILENAME, DEFAULT_MAX_BATCH, DEFAULT_VRAM_FRACTION
from ankyra.parallel.gpu_process import run_gpu_command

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
TAG_SOURCE_FILE: Final[str] = "source_sdf_file_name"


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
    #: **化合物 ID から原子対応への辞書。** 位置で持ってはいけない。
    #: Uni-Dock2 は `core_atom_mapping_dict_list` をその呼び出しの配位子の
    #: **並び順**で対応付けるので、一覧をそのまま全バッチに渡すと、バッチを分けた
    #: 時点で別の化合物の対応が適用される（`--batch-size 1` では2番目の化合物に
    #: 1番目の対応が当たる）。前処理での除外や OOM による再分割でも位置が変わる。
    core_atom_mapping: dict[str, Any] | None = None
    timeout_s: float = DEFAULT_BATCH_TIMEOUT_S


def unidock2_binary() -> str:
    """``unidock2`` の場所。無ければ導入方法つきで投げる。"""
    found = shutil.which("unidock2")
    if found is None:
        raise EnvironmentNotReady(
            ErrorCode.ENGINE_NOT_FOUND,
            "unidock2 が PATH に無い",
            UNIDOCK2_INSTALL_HINT,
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
    compound_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """YAML に書き出す設定を**全項目明示で**組み立てる。

    「YAML に書かなかった項目は既定値が使われる」という仕様に対し、
    全項目を書き出すのが指示書5.2 の要求である。

    **設定に入れるパスはすべて絶対パスにする。** ``unidock2 docking`` は
    作業ディレクトリを移して走らせるので、相対パスは作業ディレクトリ基準で
    解決されてしまう。実際にこれで参照化合物が見つからず
    ``OSError: File error: Bad input file <作業ディレクトリ>/tests/fixtures/reference.sdf``
    になった。
    """
    config: dict[str, Any] = {
        section: dict(values) for section, values in UNIDOCK2_CONFIG_SCHEMA.items()
    }
    config["Required"].update(
        {
            "receptor": str(Path(receptor).resolve()),
            "ligand": None,
            "ligand_batch": str(Path(ligand_batch).resolve()),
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
            "reference_sdf_file_name": (
                str(Path(settings.reference_sdf).resolve())
                if settings.reference_sdf is not None
                else None
            ),
            # **実際に渡す化合物の順**で組み立てる（上流は並び順で対応付ける）
            "core_atom_mapping_dict_list": _mapping_for(settings.core_atom_mapping, compound_ids),
            # 中間ディレクトリは成功しても消えないので、場所を指定して自分で掃除する
            "temp_dir_name": str(Path(temp_dir).resolve()),
            "output_docking_pose_sdf_file_name": str(Path(output_sdf).resolve()),
        }
    )
    validate_config(config)
    return config


def _mapping_for(
    mapping: dict[str, Any] | None, compound_ids: Sequence[str] | None
) -> list[Any] | None:
    """この呼び出しに渡す化合物の順で、原子対応の一覧を作る。

    Uni-Dock2 の `core_atom_mapping_dict_list` は**並び順**で配位子に対応付けられる
    （README は「配位子数より短ければ残りは自動計算」と書いている）。
    したがって一覧をそのまま全バッチに渡してはいけない。

    対応が指定されていない化合物は、その位置を `None` にして上流の自動計算に任せる。
    末尾が全部 `None` なら切り落とす（短い一覧は「残りは自動計算」と同じ意味）。
    """
    if mapping is None:
        return None
    if compound_ids is None:
        # 渡す化合物が分からない場合は対応を適用しない。位置がずれるより安全
        return None
    ordered: list[Any] = [mapping.get(compound_id) for compound_id in compound_ids]
    while ordered and ordered[-1] is None:
        ordered.pop()
    return ordered or None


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


def parse_pose_sdf(path: Path) -> dict[tuple[str, str], list[PoseScore]]:
    """出力 SDF を読み、``(入力SDFのパス, 入力SDF内の添字)`` ごとにポーズを集める。

    タグは実測で確認した名前を使う（docs/engines.md §2.10）。
    ``ud2_molecule_name`` は ``MOL_{添字}_unidock2_pose_{番号}`` の形で、ポーズ番号を
    含むので分子の鍵には使えない。``source_sdf_file_name`` と ``source_mol_idx`` の
    組を鍵にすると、化合物ごとに1ファイルでも1ファイルに複数分子でも一意に決まる。
    """
    if not path.is_file():
        return {}

    poses_by_key: dict[tuple[str, str], list[PoseScore]] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    for block in text.split("$$$$"):
        if not block.strip():
            continue
        props = _sdf_properties(block)
        if TAG_SCORE not in props:
            continue
        key = (props.get(TAG_SOURCE_FILE, ""), props.get(TAG_SOURCE_INDEX, "0"))
        try:
            affinity = float(props[TAG_SCORE])
        except ValueError:
            continue
        pose = PoseScore(
            affinity=affinity,
            inter=_maybe_float(props.get(TAG_INTER)),
            intra=_maybe_float(props.get(TAG_INTRA)),
        )
        poses_by_key.setdefault(key, []).append(pose)
    return poses_by_key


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
    cancelled: threading.Event | None = None,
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
    output_sdf.unlink(missing_ok=True)

    write_ligand_batch(batch_file, [path for _, path in compounds])
    config = build_config(
        receptor=receptor,
        ligand_batch=batch_file,
        center=center,
        size=size,
        output_sdf=output_sdf,
        temp_dir=temp_dir,
        settings=settings,
        # CUDA_VISIBLE_DEVICES で物理 GPU を1枚に絞るので、内部の番号は常に 0。
        gpu_device_id=0,
        seed=seed,
        # **このバッチに実際に渡す化合物の順**を伝える。原子対応の位置がずれないように
        compound_ids=[compound_id for compound_id, _ in compounds],
    )
    write_config(config_path, config)

    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_device_id)
    started = time.monotonic()
    try:
        completed = run_gpu_command(
            [resolved, "docking", "-cf", str(config_path.resolve())],
            timeout=settings.timeout_s,
            cwd=workdir,
            env=environment,
            cancelled=cancelled,
        )
    except subprocess.TimeoutExpired:
        return _all_failed(compounds, f"unidock2 が {settings.timeout_s:.0f} 秒を超えた", started)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    elapsed = time.monotonic() - started
    output = (completed.stdout + completed.stderr).strip()

    if completed.returncode != 0:
        return _all_failed(
            compounds,
            f"unidock2 が終了コード {completed.returncode} で失敗した: {output[-800:]}",
            started,
        )

    poses_by_key = parse_pose_sdf(output_sdf)
    outcomes: list[DockOutcome] = []
    for compound_id, ligand_path in compounds:
        # 化合物ごとに1つの SDF を渡すので、入力SDF内の添字は 0 である
        poses = poses_by_key.get((str(ligand_path.resolve()), "0"), [])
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
class MultiGpuUniDock2Engine:
    """Uni-Dock2 エンジン。**GPU の枚数をハードコードしない。**

    1枚でも8枚でも同じ経路を通る（``gpus`` の長さが変わるだけ）。
    Uni-Dock2 自体は複数GPU に対応していないので（docs/engines.md §2.8）、
    GPU1枚につき1ワーカを立て、動的なキューで分配する。
    投入件数は実測で調整し、学習した値をキャッシュする。
    """

    settings: UniDock2Settings = field(default_factory=UniDock2Settings)
    #: 使う GPU の番号。空なら見つかった全部。
    gpus: list[int] = field(default_factory=list)
    #: 1回の呼び出しに渡す化合物の件数。``None`` なら自動調整。
    batch_size: int | None = None
    max_batch_size: int = DEFAULT_MAX_BATCH
    vram_fraction: float = DEFAULT_VRAM_FRACTION
    cache_dir: str | Path | None = None
    use_cache: bool = True
    name: str = "unidock2"
    #: 実際に使った GPU の番号。``dock()`` が記録する。`--gpus` の解釈結果を
    #: 出力の JSON に載せるために持つ（`all` や件数指定を解決した後の値）。
    used_gpus: list[int] = field(default_factory=list)
    #: 実際に投げた初期の投入件数。自動調整の学習結果が入る。
    used_initial_batch: int | None = None
    initial_batches: dict[int, int] = field(default_factory=dict, init=False)

    def describe(self) -> dict[str, Any]:
        """解決後の設定。``--json`` の出力に載せる。

        AI エージェントが「本当に2枚使ったのか」「投入件数はいくつだったのか」を
        あとから知る手段がこれしかない（ログは標準エラー出力に出る）。
        """
        return {
            "engine": self.name,
            "exhaustiveness": self.settings.exhaustiveness,
            "num_pose": self.settings.num_pose,
            "search_mode": self.settings.search_mode,
            "template_docking": self.settings.template_docking,
            "gpus": list(self.used_gpus),
            "batch_size": self.batch_size,
            "initial_batch_size": self.used_initial_batch,
            "initial_batch_sizes": {str(gpu): size for gpu, size in self.initial_batches.items()},
            "max_batch_size": self.max_batch_size,
            "vram_fraction": self.vram_fraction,
        }

    def dock(
        self,
        request: DockRequest,
        *,
        on_progress: Callable[[DockOutcome], None] | None = None,
    ) -> list[DockOutcome]:
        """依頼された化合物をドッキングし、入力順に結果を返す。

        ``on_progress`` は**1バッチ終わるたび**にその分だけ呼ばれる
        （Uni-Dock2 の呼び出し単位がバッチなので、それより細かくはできない）。
        """
        from ankyra.parallel.gpu import (
            BatchTuner,
            discover_gpus,
            resolve_gpus,
            run_batches,
            visible_device_mask,
        )

        self.used_initial_batch = None
        self.used_gpus.clear()
        self.initial_batches.clear()
        if not request.compounds and request.remaining_compounds is None:
            return []
        if request.stop_requested and request.stop_requested():
            return []
        binary = unidock2_binary()
        gpus = list(self.gpus) if self.gpus else resolve_gpus(None)
        found = {gpu.index: gpu for gpu in discover_gpus()}
        # Python から GPU 番号を直接渡した場合も、親のマスクを子で広げない。
        if set(gpus).difference(found):
            allowed = visible_device_mask()
            if allowed is not None and set(gpus).difference(allowed):
                raise EnvironmentNotReady(
                    ErrorCode.NO_GPU,
                    "許可されていない GPU が指定された",
                    "CUDA_VISIBLE_DEVICES の範囲内で GPU を指定すること",
                )
        version = _engine_version(binary)
        cancelled = threading.Event()

        def new_tuner(gpu: int, bucket: str) -> BatchTuner:
            info = found.get(gpu)
            return BatchTuner(
                gpu_name=info.name if info else "unknown",
                gpu_memory_mib=info.memory_total_mib if info else 0,
                gpu_free_mib=info.memory_free_mib if info else None,
                search_mode=self.settings.search_mode,
                bucket=bucket,
                engine_version=version,
                vram_fraction=self.vram_fraction,
                max_batch_size=self.max_batch_size,
                use_cache=self.use_cache and self.batch_size is None,
                cache_path=(
                    Path(self.cache_dir) / BATCH_TUNING_FILENAME
                    if self.cache_dir is not None
                    else None
                ),
            )

        def run(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
            return dock_batch(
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
                cancelled=cancelled,
            )

        ids = [cid for cid, _ in request.compounds]

        def remaining() -> Iterator[tuple[str, Path, int | None]]:
            if request.remaining_compounds is not None:
                for item in request.remaining_compounds:
                    # GPU 別・大きさ別に振り分ける前に、元の順序を記録する。
                    ids.append(item[0])
                    yield item

        outcomes = run_batches(
            request.compounds,
            remaining_compounds=remaining() if request.remaining_compounds is not None else None,
            dock=run,
            workdir=request.workdir,
            gpus=gpus,
            batch_size=self.batch_size,
            tuner_factory=new_tuner,
            heavy_atoms_by_id=request.heavy_atoms_by_id,
            on_progress=on_progress,
            stop_requested=request.stop_requested,
            cancelled=cancelled,
            initial_batches=self.initial_batches,
        )
        self.used_gpus = list(self.initial_batches)
        self.used_initial_batch = next(iter(self.initial_batches.values()), None)
        # 失敗率で途中停止した場合、未投入の化合物を欠落した失敗結果で埋めない。
        if request.stop_requested is not None and request.stop_requested():
            completed = {o.compound_id for o in outcomes}
            ids = [cid for cid in ids if cid in completed]
        return order_by_input(ids, outcomes)


def _engine_version(binary: str) -> str:
    """``unidock2 --version`` の版。読めなければ ``unknown``。"""
    try:
        completed = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    for line in reversed(completed.stdout.splitlines()):
        token = line.strip()
        if token.startswith("unidock2 "):
            return token.split()[-1]
    return "unknown"


__all__ = [
    "DEFAULT_BATCH_TIMEOUT_S",
    "TAG_INTRA",
    "TAG_SCORE",
    "TAG_SOURCE_FILE",
    "TAG_SOURCE_INDEX",
    "UNIDOCK2_CONFIG_SCHEMA",
    "MultiGpuUniDock2Engine",
    "UniDock2Settings",
    "build_config",
    "dock_batch",
    "parse_pose_sdf",
    "unidock2_binary",
    "validate_config",
    "write_config",
    "write_ligand_batch",
]
