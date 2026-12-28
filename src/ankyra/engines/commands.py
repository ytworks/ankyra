"""``ankyra dock`` の処理。CLI は引数の定義だけを持ち、中身はここに置く。

流れは次のとおり。前処理（段階2）とエンジン（段階3以降）を組み合わせるだけで、
ここに計算の中身は書かない。

1. エンジン名を正規化し、ボックスを解決する
2. 受容体を、そのエンジンが受け取る形式にする（キャッシュを使う）
3. ``--resume`` なら、既に終わった化合物を照合し、前処理の対象から外す
4. 残りの化合物からエラー化合物を除き、入力ファイルを書く
5. エンジンを呼ぶ（結果は入力順に戻る）
6. 化合物1件ごとの状態を追記し、結果 CSV を原子的に書く
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

from ankyra.config import EngineName, normalize_engine, validate_seed
from ankyra.engines.base import DockingEngine, DockOutcome, DockRequest, summarize
from ankyra.errors import ErrorCode, ExitCode, InputError, UsageError
from ankyra.io.atomic import atomic_copy
from ankyra.io.box import Box, resolve_box
from ankyra.io.library import DEFAULT_ID_COLUMN, read_library
from ankyra.io.results import (
    DOCK_RESULT_FILENAME,
    PROGRESS_FILENAME,
    ProgressStamp,
    append_progress,
    check_progress_paths,
    load_progress,
    settings_fingerprint,
    write_dock_results,
)
from ankyra.io.run_guard import progress_session
from ankyra.logging_setup import get_logger
from ankyra.manifest import RunStarted
from ankyra.parallel.gpu import (
    DEFAULT_MAX_BATCH,
    DEFAULT_VRAM_FRACTION,
    parse_gpu_spec,
)
from ankyra.prep.cache import PrepCache, file_sha256
from ankyra.prep.commands import DEFAULT_FAILURE_RATE_MIN_SAMPLES, CommandResult, FailureLimit
from ankyra.prep.ligand import (
    DroppedCompound,
    PreparedLigand,
    prepare_one,
    write_pdbqt_files,
    write_sdf_files,
)
from ankyra.prep.receptor import ReceptorFormat, prepare_receptor
from ankyra.prep.template import ReferenceMolecule

log = get_logger("dock")

#: エンジンごとに要る受容体の形式（docs/engines.md）。
RECEPTOR_FORMAT: dict[str, ReceptorFormat] = {"vina": "pdbqt", "unidock2": "dms"}

#: 実行専用の作業ディレクトリ（出力先の下に作る）。**利用者のファイルと混ざらない
#: 名前にする。** ここに置いたものは本ツールのものなので、次の実行で置き換えてよい。
PRIVATE_WORK_DIRNAME: Final = ".ankyra-work"

#: エンジンごとに要る配位子の形式。
LIGAND_FORMAT: dict[str, str] = {"vina": "pdbqt", "unidock2": "sdf"}


def merge_engine_settings(settings_sink: dict[str, Any], settings: dict[str, Any]) -> None:
    """使用 GPU は全呼び出しの和集合、初期バッチは各 GPU の最初の実績にする。"""
    if "workers" in settings:
        settings["workers"] = max(settings_sink.get("workers", 0), settings["workers"])
    if "gpus" in settings:
        settings["gpus"] = list(dict.fromkeys([*settings_sink.get("gpus", []), *settings["gpus"]]))
        if "initial_batch_sizes" in settings:
            settings["initial_batch_sizes"] = {
                **settings["initial_batch_sizes"],
                **settings_sink.get("initial_batch_sizes", {}),
            }
        if "initial_batch_size" in settings_sink:
            settings["initial_batch_size"] = settings_sink["initial_batch_size"]
    settings_sink.update(settings)


def dispatch_ligands(
    ligands: Iterable[PreparedLigand],
    *,
    engine_name: EngineName,
    receptor: Path,
    box: Box,
    reference: ReferenceMolecule | None,
    min_core_atoms: int | None,
    seed: int | None,
    dump_poses: bool,
    limit: FailureLimit,
    record: Callable[[DockOutcome], None],
    create_engine: Callable[[], DockingEngine],
    engine_settings: dict[str, Any],
) -> None:
    """dock または AL の1サイクル分を同じプールで処理し、停止後も実行中の結果を拾う。"""
    from ankyra.prep.template import filter_by_common_core

    def prepared_inputs(workdir: Path) -> Iterator[tuple[str, Path, int | None]]:
        for ligand in ligands:
            if limit.exceeded:
                break
            cid = ligand.id
            if reference is not None:
                _, dropped = filter_by_common_core(
                    reference, [ligand], min_core_atoms=min_core_atoms
                )
                if dropped:
                    record(
                        DockOutcome(cid, error=dropped[0].detail, failure_reason=dropped[0].reason)
                    )
                    continue
            inputs = _write_ligand_inputs(engine_name, [ligand], workdir)
            if inputs.failures:
                failure = inputs.failures[0]
                record(DockOutcome(cid, error=failure["detail"], failure_reason=failure["reason"]))
                continue
            for compound_id, path in inputs.compounds:
                yield (
                    compound_id,
                    path,
                    ligand.heavy_atom_count if engine_name == "unidock2" else None,
                )

    with tempfile.TemporaryDirectory(prefix="ankyra-dock-") as work:
        workdir = Path(work)
        stream = prepared_inputs(workdir)
        # 制限時は最初の有効な入力でエンジンを起動し、以降は空き枠に応じて補充する。
        # 制限なしのときは従来どおり全件を渡して GPU のサイズ別グループを作れるようにする。
        compounds: list[tuple[str, Path]] = []
        atom_counts: dict[str, int] = {}
        for cid, path, count in stream:
            compounds.append((cid, path))
            if count is not None:
                atom_counts[cid] = count
            if limit.maximum < 1:
                break
        if compounds:
            impl = create_engine()
            request = DockRequest(
                compounds=compounds,
                remaining_compounds=stream if limit.maximum < 1 else None,
                receptor=receptor,
                center=box.center,
                size=box.size,
                workdir=workdir,
                dump_poses=dump_poses,
                seed=seed,
                heavy_atoms_by_id=atom_counts,
                stop_requested=limit.stopped,
            )
            outcomes = impl.dock(request, on_progress=record)
            for outcome in outcomes:
                record(outcome)
            # 停止後に一括 OOM が返ると、投入済みでも確定結果が無い場合がある。
            actual = impl.describe()
            if outcomes or actual.get("gpus"):
                merge_engine_settings(engine_settings, actual)


def run_dock(
    *,
    engine: str,
    pdb: str | Path,
    libpath: str | Path,
    center: list[float] | None = None,
    size: list[float] | None = None,
    boxfile: str | Path | None = None,
    resultpath: str | Path = ".",
    idcol: str = DEFAULT_ID_COLUMN,
    exhaustiveness: int | None = None,
    num_modes: int | None = None,
    workers: int | None = None,
    cpu_per_worker: int | None = None,
    seed: int | None = None,
    dump_poses: bool = False,
    max_failure_rate: float = 1.0,
    failure_rate_min_samples: int = DEFAULT_FAILURE_RATE_MIN_SAMPLES,
    resume: bool = False,
    force: bool = False,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    template_sdf: str | Path | None = None,
    core_atom_mapping: str | Path | None = None,
    min_core_atoms: int | None = None,
    gpus: str | None = None,
    batch_size: int | None = None,
    max_batch_size: int | None = None,
    vram_fraction: float | None = None,
    on_start: RunStarted | None = None,
    dry_run: bool = False,
    _output_stack: ExitStack | None = None,
) -> CommandResult:
    """ドッキングを1回走らせる。"""
    from ankyra.prep.template import (
        REASON_NO_COMMON_CORE,
        default_min_core_atoms,
        load_core_atom_mapping,
        load_reference,
        resolve_core_atom_mapping,
    )

    engine_name = normalize_engine(engine)
    outdir = Path(resultpath)
    progress_path = outdir / PROGRESS_FILENAME
    check_progress_paths(progress_path, resume=resume, force=force)
    options = resolve_engine_options(
        engine_name,
        exhaustiveness=exhaustiveness,
        num_modes=num_modes,
        workers=workers,
        cpu_per_worker=cpu_per_worker,
        seed=seed,
        gpus=gpus,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        vram_fraction=vram_fraction,
    )
    limit = FailureLimit(max_failure_rate, failure_rate_min_samples)
    box = resolve_box(center=center, size=size, boxfile=boxfile)
    check_template_engine(engine_name, template_sdf=template_sdf)
    library = read_library(libpath, idcol=idcol)
    ids = library.ids
    smiles_by_id = dict(zip(ids, library.smiles, strict=True))
    reference = load_reference(template_sdf, box=box) if template_sdf is not None else None
    if reference is not None and min_core_atoms is None:
        min_core_atoms = default_min_core_atoms(reference)
    mapping = (
        resolve_core_atom_mapping(load_core_atom_mapping(core_atom_mapping), ids)
        if core_atom_mapping is not None
        else None
    )
    settings = {
        **options,
        "engine": engine_name,
        "libpath": str(libpath),
        "idcol": idcol,
        "seed": seed,
        "dump_poses": dump_poses,
        "template_sdf": str(template_sdf) if template_sdf is not None else None,
        "core_atom_mapping": str(core_atom_mapping) if core_atom_mapping is not None else None,
        "min_core_atoms": min_core_atoms,
        "resultpath": str(outdir),
        "resume": resume,
        "force": force,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "use_cache": use_cache,
        "max_failure_rate": max_failure_rate,
        "failure_rate_min_samples": failure_rate_min_samples,
        "box": box.to_dict(),
    }
    source = Path(pdb)
    fmt = RECEPTOR_FORMAT[engine_name]
    needs_conversion = source.suffix.lower() != f".{fmt}"
    if not source.is_file():
        raise InputError(
            ErrorCode.INPUT_NOT_FOUND,
            f"受容体のファイルが無い: {source}",
            "--pdb に実在するファイルを与えること",
        )

    def fingerprint(prepared_sha256: str) -> str:
        # 既存の v2 履歴との互換性のため、変換前の指紋は設定と別に保存する。
        return settings_fingerprint(
            {
                **{
                    key: settings.get(key)
                    for key in (
                        "engine",
                        "box",
                        "exhaustiveness",
                        "num_modes",
                        "cpu_per_worker",
                        "seed",
                        "dump_poses",
                        "min_core_atoms",
                    )
                },
                "receptor": prepared_sha256,
                "receptor_format": fmt,
                "template_sdf": file_sha256(template_sdf) if template_sdf is not None else None,
                "core_atom_mapping": file_sha256(core_atom_mapping)
                if core_atom_mapping is not None
                else None,
            }
        )

    def make_stamp(prepared: Path | None) -> ProgressStamp:
        digest = file_sha256(prepared) if prepared is not None else None
        return ProgressStamp(
            smiles_by_id=smiles_by_id,
            extra_by_id=mapping or {},
            settings=fingerprint(digest) if digest is not None else "",
            receptor_source_sha256=file_sha256(source) if needs_conversion else None,
            receptor_prepared_sha256=digest if needs_conversion else None,
        )

    if dry_run:
        resumed = 0
        if resume:
            resumed = len(
                load_progress(
                    progress_path,
                    stamp=make_stamp(None if needs_conversion else source),
                    repair_tail=False,
                    settings_for_prepared=fingerprint if needs_conversion else None,
                )
            )
        payload = _dry_run_payload(
            engine_name=engine_name,
            pdb=source,
            box=box,
            n_targets=len(library) - resumed,
            settings=settings,
        )
        if resume:
            payload["n_resumed"] = resumed
            if resumed:
                payload["receptor_check"] = "pending_conversion" if needs_conversion else "verified"
        return CommandResult(payload=payload, exit_code=ExitCode.OK)

    with progress_session(
        progress_path, resume=resume, force=force, output_stack=_output_stack
    ) as session:
        if on_start is not None:
            on_start(outdir, settings)
        receptor = prepare_receptor(
            pdb,
            fmt=fmt,
            cache=PrepCache(cache_dir, kind="receptor") if use_cache else None,
            private_outdir=outdir / PRIVATE_WORK_DIRNAME,
        )
        stamp = make_stamp(receptor.path)
        if not resume:
            session.reset()
        results = load_progress(progress_path, stamp=stamp) if resume else {}
        n_resumed = len(results)
        store = PoseStore(outdir / "poses")

        def record(outcome: DockOutcome) -> None:
            if outcome.compound_id in results:
                return
            saved = store.keep(outcome) if dump_poses else outcome
            append_progress(progress_path, [saved], stamp=stamp)
            results[saved.compound_id] = saved
            limit.record(saved.ok)

        def prepared_ligands() -> Iterator[PreparedLigand]:
            for cid in ids:
                if limit.exceeded:
                    break
                if cid in results:
                    continue
                ligand = prepare_one(cid, smiles_by_id[cid], embed_seed=seed)
                if isinstance(ligand, DroppedCompound):
                    record(DockOutcome(cid, error=ligand.detail, failure_reason=ligand.reason))
                else:
                    yield ligand

        engine_settings: dict[str, Any] = {}
        dispatch_ligands(
            prepared_ligands(),
            engine_name=engine_name,
            receptor=receptor.path,
            box=box,
            reference=reference,
            min_core_atoms=min_core_atoms,
            seed=seed,
            dump_poses=dump_poses,
            limit=limit,
            record=record,
            create_engine=lambda: _build_engine(
                engine_name,
                **options,
                template_sdf=template_sdf,
                resolved_mapping=mapping,
                use_cache=use_cache,
                cache_dir=cache_dir,
            ),
            engine_settings=engine_settings,
        )

        ordered = [results[cid] for cid in ids if cid in results]
        result_path = outdir / DOCK_RESULT_FILENAME
        write_dock_results(result_path, ordered, smiles_by_id=smiles_by_id)
        failures = [
            {
                "id": o.compound_id,
                "smiles": smiles_by_id[o.compound_id],
                "reason": o.failure_reason or "engine_failed",
                "detail": o.error or "",
            }
            for o in ordered
            if not o.ok
        ]
        reference_info = None
        if reference is not None:
            reference_info = {
                **reference.to_dict(),
                "min_core_atoms": min_core_atoms,
                "n_dropped_by_core": sum(
                    o.failure_reason == REASON_NO_COMMON_CORE for o in ordered
                ),
            }
            if mapping is not None:
                reference_info["n_core_atom_mapping"] = len(mapping)
        return CommandResult(
            payload={
                "engine": engine_name,
                "engine_settings": engine_settings or None,
                "reference": reference_info,
                "receptor": receptor.to_dict(),
                "box": box.to_dict(),
                "n_input": len(ids),
                "n_docked": sum(o.ok for o in ordered),
                "n_failed": len(failures),
                "n_resumed": n_resumed,
                "n_unprocessed": len(ids) - len(ordered),
                "failure_rate_exceeded": limit.final_exceeded(),
                "summary": summarize(ordered),
                "failed": failures,
                "output": {"results_csv": str(result_path), "progress": str(progress_path)},
            },
            exit_code=ExitCode.PARTIAL if failures else ExitCode.OK,
            output_dir=str(outdir),
            resolved_settings=settings,
        )


class _LigandInputs:
    """エンジンに渡す配位子ファイルと、書けなかったものの記録。"""

    def __init__(self, compounds: list[tuple[str, Path]], failures: list[dict[str, str]]) -> None:
        self.compounds = compounds
        self.failures = failures


def _write_ligand_inputs(
    engine_name: EngineName, ligands: list[PreparedLigand], workdir: Path
) -> _LigandInputs:
    """エンジンが受け取る形式で配位子を書く。"""
    if LIGAND_FORMAT[engine_name] == "sdf":
        # 化合物ごとに1つの SDF にする。Uni-Dock2 の -lb は「1行1 SDF パス」なので、
        # これなら刻む単位がそのままファイルの並びになり、出力の
        # source_sdf_file_name で結果を化合物に戻せる。
        files = write_sdf_files(ligands, workdir / "ligands")
        return _LigandInputs(
            [(cid, path) for cid, path in files.paths.items()],
            [item.to_dict() for item in files.failed],
        )
    files = write_pdbqt_files(ligands, workdir / "ligands")
    return _LigandInputs(
        [(cid, path) for cid, path in files.paths.items()],
        [item.to_dict() for item in files.failed],
    )


def check_template_engine(
    engine_name: EngineName, *, template_sdf: str | Path | None, argument: str = "--template-sdf"
) -> None:
    """テンプレートドッキングと Vina の併用を拒否する。

    **`dock` と `al` の両方から呼ぶ。** `al` 側でこれを呼んでいなかったため、
    `al --template-sdf` を既定の Vina が**黙って無視**し、拘束が効かない
    通常のドッキング結果で学習が進んでいた（同じ条件には同じエラーを返す）。
    """
    if template_sdf is not None and engine_name == "vina":
        raise UsageError(
            ErrorCode.CONFLICTING_ARGUMENTS,
            "Vina はテンプレートドッキングに対応していない",
            f"{argument} を使うなら Uni-Dock2 を指定すること（--engine unidock2 / --sf-name unidock2）",
        )


def resolve_engine_options(
    engine_name: EngineName,
    *,
    exhaustiveness: int | None = None,
    num_modes: int | None = None,
    workers: int | None = None,
    cpu_per_worker: int | None = None,
    gpus: str | None = None,
    batch_size: int | None = None,
    max_batch_size: int | None = None,
    vram_fraction: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """エンジンを起動せず、CLI・API・履歴・実行予定の共通設定を決定する。"""
    from ankyra.engines.unidock2 import UniDock2Settings
    from ankyra.engines.vina import VinaSettings
    from ankyra.parallel.cpu import default_workers

    validate_seed(seed)
    for key, value in (
        ("exhaustiveness", exhaustiveness),
        ("num-modes", num_modes),
        ("workers", workers),
        ("cpu-per-worker", cpu_per_worker),
        ("batch-size", batch_size),
        ("max-batch-size", max_batch_size),
    ):
        if value is not None and value < 1:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                f"--{key} に {value} は使えない",
                "1 以上の整数を指定すること",
            )
    if vram_fraction is not None and not 0 < vram_fraction <= 1:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            "--vram-fraction が範囲外である",
            "0 より大きく 1 以下の割合を指定すること",
        )
    if engine_name == "vina":
        cpu = VinaSettings()
        return {
            "exhaustiveness": exhaustiveness or cpu.exhaustiveness,
            "num_modes": num_modes or cpu.num_modes,
            "workers": workers or default_workers(),
            "cpu_per_worker": cpu_per_worker or cpu.cpu_per_worker,
        }
    parse_gpu_spec(gpus)
    gpu = UniDock2Settings()
    return {
        "exhaustiveness": exhaustiveness or gpu.exhaustiveness,
        "num_modes": num_modes or gpu.num_pose,
        "gpus": "all" if gpus is None else gpus,
        "batch_size": batch_size,
        "max_batch_size": max_batch_size or DEFAULT_MAX_BATCH,
        "vram_fraction": vram_fraction or DEFAULT_VRAM_FRACTION,
    }


def _build_engine(
    engine_name: EngineName,
    *,
    exhaustiveness: int,
    num_modes: int,
    workers: int | None = None,
    cpu_per_worker: int = 1,
    gpus: str | None = None,
    batch_size: int | None = None,
    max_batch_size: int = DEFAULT_MAX_BATCH,
    vram_fraction: float = DEFAULT_VRAM_FRACTION,
    template_sdf: str | Path | None = None,
    resolved_mapping: dict[str, Any] | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
) -> DockingEngine:
    if engine_name == "unidock2":
        from ankyra.engines.unidock2 import MultiGpuUniDock2Engine, UniDock2Settings
        from ankyra.parallel.gpu import resolve_gpus

        return MultiGpuUniDock2Engine(
            settings=UniDock2Settings(
                exhaustiveness=exhaustiveness,
                num_pose=num_modes,
                template_docking=template_sdf is not None,
                reference_sdf=str(template_sdf) if template_sdf is not None else None,
                core_atom_mapping=resolved_mapping,
            ),
            gpus=resolve_gpus(gpus),
            batch_size=batch_size,
            max_batch_size=max_batch_size,
            vram_fraction=vram_fraction,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )
    from ankyra.engines.vina import VinaEngine, VinaSettings

    return VinaEngine(
        settings=VinaSettings(
            exhaustiveness=exhaustiveness, num_modes=num_modes, cpu_per_worker=cpu_per_worker
        ),
        workers=workers,
    )


@dataclass
class PoseStore:
    """バッチの共有SDFは1回だけ保存し、各履歴行に同じ最終パスを記録する。"""

    directory: Path
    saved: dict[Path, Path] = field(default_factory=dict)

    def keep(self, outcome: DockOutcome) -> DockOutcome:
        if outcome.pose_path is None:
            return outcome
        source = Path(outcome.pose_path)
        if source not in self.saved:
            if not source.is_file():
                return replace(outcome, pose_path=None)
            self.directory.mkdir(parents=True, exist_ok=True)
            target = self.directory / source.name
            atomic_copy(source, target)
            self.saved[source] = target
        return replace(outcome, pose_path=str(self.saved[source]))


def _dry_run_payload(
    *,
    engine_name: EngineName,
    pdb: Path,
    box: Box,
    n_targets: int,
    settings: dict[str, Any],
    estimate_count: int | None = None,
) -> dict[str, Any]:
    """実行時と同じ設定でコマンド例を作る。GPU 未搭載の端末でも検査できる。"""
    from ankyra.engines.vina import VinaSettings, build_command

    if not pdb.is_file():
        raise InputError(
            ErrorCode.INPUT_NOT_FOUND,
            f"受容体のファイルが無い: {pdb}",
            "--pdb に実在するファイルを与えること",
        )
    count = n_targets if estimate_count is None else estimate_count
    seconds: float | None = None
    if engine_name == "unidock2":
        command = ["unidock2", "docking", "-cf", "<書き出す config.yaml>"]
        spec = parse_gpu_spec(settings["gpus"])
        gpu_count = len(spec) if isinstance(spec, list) else spec
        # docs/engines.md §2.12。計測した条件だけを参考値として使う。
        if (
            gpu_count in (1, 2)
            and settings["batch_size"] == 8
            and settings["max_batch_size"] >= 8
            and settings["exhaustiveness"] == 512
            and settings["num_modes"] == 10
            and not settings.get("template_sdf")
        ):
            seconds = round(count / 32 * (25.49 if gpu_count == 1 else 15.43), 1)
    else:
        vina = VinaSettings(
            exhaustiveness=settings["exhaustiveness"],
            num_modes=settings["num_modes"],
            cpu_per_worker=settings["cpu_per_worker"],
        )
        command = build_command(
            binary="vina",
            receptor=Path("<受容体の PDBQT>"),
            ligand=Path("<化合物の PDBQT>"),
            out=Path("<出力の PDBQT>"),
            center=box.center,
            size=box.size,
            settings=vina,
            seed=settings.get("seed"),
        )
        seconds = round(
            (count + settings["workers"] - 1)
            // settings["workers"]
            * 15.0
            * vina.exhaustiveness
            / 8,
            1,
        )
    if count == 0:
        seconds = 0.0
    return {
        "dry_run": True,
        "settings": {**settings, "engine": engine_name, "pdb": str(pdb), "box": box.to_dict()},
        "planned_commands": [command] if count else [],
        "n_targets": n_targets,
        "estimated_seconds": seconds,
        "estimate_reason": "このGPU構成と投入条件の実測値がない"
        if seconds is None
        else "ドッキング部分の実測値から概算",
    }


__all__ = ["LIGAND_FORMAT", "RECEPTOR_FORMAT", "run_dock"]
