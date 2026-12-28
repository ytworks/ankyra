"""``ankyra al`` の処理。CLI は引数の定義だけを持ち、中身はここに置く。

ドッキングと予測モデルを組み立てて :func:`ankyra.al.loop.run_active_learning` に渡す。
**3章の不変条件に関わる判断はここに書かない**（すべて `al/` の各モジュールにある）。

``--n-repeat`` と Vina の ``--exhaustiveness`` の対応:

既存実装では ``exhaustiveness`` と ``--cpu`` と ``num_modes`` が1つの引数
（``n_repeat``）に連動していた。新実装では独立させたうえで、
**能動学習から呼ぶときは ``--n-repeat`` を ``--exhaustiveness`` に対応させる**
（従来と同じ値になるように）。``--cpu`` と ``num_modes`` は連動させない。
"""

from __future__ import annotations

import logging
import math
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from ankyra.al.checkpoint import load_state, read_checkpoint, save_state, state_path
from ankyra.al.compound import Compound
from ankyra.al.library import (
    Featurizer,
    LibraryGroups,
    drop_unfeaturizable,
    is_skip,
    load_initial_library,
    load_main_library,
    load_restart_library,
    read_groups,
    restart_scores,
)
from ankyra.al.loop import ALState, CycleReport, Deps, DockFunction, run_active_learning
from ankyra.al.model import DEFAULT_TIME_BUDGET_S, EnsembleSurrogate, OptunaLGBMFoldTrainer
from ankyra.al.rng import rand_array
from ankyra.al.rng import seed as seed_global
from ankyra.al.sampling import ErrorFilter
from ankyra.config import EngineName, normalize_engine
from ankyra.engines.base import DockOutcome, DockRequest
from ankyra.errors import ErrorCode, ExitCode, UsageError
from ankyra.io.box import Box, resolve_box
from ankyra.io.results import (
    ProgressStamp,
    append_progress,
    check_progress_paths,
    load_progress,
    settings_fingerprint,
)
from ankyra.io.run_guard import progress_session
from ankyra.logging_setup import configure_logging
from ankyra.manifest import RunStarted
from ankyra.prep.commands import CommandResult
from ankyra.prep.ligand import DropReason, PreparedLigand
from ankyra.prep.template import REASON_NO_COMMON_CORE, ReferenceMolecule
from ankyra.report import LOG_FILENAME, output_path, stats_to_dict

#: 能動学習のドッキング結果の履歴。サイクルの途中で中断しても使える。
AL_DOCKING_PROGRESS: Final = "docking_progress.jsonl"


def _content_key(path: str | Path | None) -> str | None:
    """ファイルを**内容**で識別する鍵。再開の可否の比較に使う。

    パスで比べると、同じパスの中身を差し替えて再開したときに素通りする。
    ファイルが無い場合はパスをそのまま返す（存在しない入力は後段で弾かれる）。
    """
    if path is None:
        return None
    from ankyra.prep.cache import file_sha256

    target = Path(str(path))
    if not target.is_file():
        return str(path)
    return f"{target.name}:{file_sha256(target)[:16]}"


@dataclass
class _CycleInputs:
    """選択とドッキングで共有する前処理結果。初期リストと通常枠の両方を受け取る。"""

    prepared: dict[str, PreparedLigand] = field(default_factory=dict)
    completed: dict[str, DockOutcome] = field(default_factory=dict)
    record: Callable[[DockOutcome], None] | None = None


def build_error_filter(
    *,
    embed_seed: int | None,
    excluded: list[dict[str, str]] | None = None,
    inputs: _CycleInputs | None = None,
) -> ErrorFilter:
    """選択時の除外を実施し、通過した3D構造をそのまま次の手順で使う。"""
    from ankyra.prep.ligand import remove_error_compounds

    def filter_compounds(library: list[Compound]) -> list[Compound]:
        completed = inputs.completed if inputs is not None else {}
        kept: set[str] = set()
        todo: list[tuple[str, str]] = []
        for item in library:
            cid = item["ID"]
            previous = completed.get(cid)
            if previous is None:
                todo.append((cid, item["SMILES"]))
            elif previous.failure_reason in (
                DropReason.UNPARSABLE,
                DropReason.DISALLOWED_ELEMENT,
                DropReason.EMBED_FAILED,
                DropReason.EXCEPTION,
            ):
                if excluded is not None:
                    excluded.append(
                        {
                            "id": cid,
                            "smiles": item["SMILES"],
                            "reason": str(previous.failure_reason),
                            "detail": previous.error or "",
                        }
                    )
            else:
                kept.add(cid)
        if todo:
            result = remove_error_compounds(todo, embed_seed=embed_seed)
            kept.update(ligand.id for ligand in result.prepared)
            if inputs is not None:
                inputs.prepared.update((ligand.id, ligand) for ligand in result.prepared)
                if inputs.record is not None:
                    for drop in result.dropped:
                        inputs.record(
                            DockOutcome(drop.id, error=drop.detail, failure_reason=drop.reason)
                        )
            if excluded is not None:
                excluded.extend(item.to_dict() for item in result.dropped)
        return [item for item in library if item["ID"] in kept]

    return filter_compounds


def build_dock_function(
    *,
    engine: EngineName,
    pdb: str,
    box: Box,
    resultpath: str,
    seed: int | None,
    is_dump: bool,
    state: ALState,
    inputs: _CycleInputs,
    settings_sink: dict[str, Any],
    options: dict[str, Any],
    reference: ReferenceMolecule | None,
    min_core_atoms: int | None,
    resolved_mapping: dict[str, Any] | None,
    use_cache: bool,
    cache_dir: str | None,
    resume: bool,
) -> DockFunction:
    """受容体変換と履歴の照合は実行全体で1回だけ行う。"""
    from ankyra.engines.commands import (
        PRIVATE_WORK_DIRNAME,
        RECEPTOR_FORMAT,
        PoseStore,
        _build_engine,
        _write_ligand_inputs,
        merge_engine_settings,
    )
    from ankyra.prep.cache import PrepCache, file_sha256
    from ankyra.prep.receptor import prepare_receptor
    from ankyra.prep.template import filter_by_common_core

    outdir = Path(resultpath)
    receptor = prepare_receptor(
        pdb,
        fmt=RECEPTOR_FORMAT[engine],
        cache=PrepCache(cache_dir, kind="receptor") if use_cache else None,
        private_outdir=outdir / PRIVATE_WORK_DIRNAME,
    )
    progress_path = outdir / AL_DOCKING_PROGRESS
    stamp = ProgressStamp(
        smiles_by_id={
            item["ID"]: item["SMILES"] for group in (state.docked, state.undocked) for item in group
        },
        extra_by_id=resolved_mapping or {},
        settings=settings_fingerprint(
            {
                "engine": engine,
                "receptor": file_sha256(receptor.path),
                "center": list(box.center),
                "size": list(box.size),
                "n_repeat": options["exhaustiveness"],
                "num_modes": options["num_modes"],
                "cpu_per_worker": options.get("cpu_per_worker"),
                "seed": seed,
                "dump_poses": is_dump,
                "template_sdf": file_sha256(reference.path) if reference is not None else None,
                "min_core_atoms": min_core_atoms,
            }
        ),
    )
    if resume:
        inputs.completed = load_progress(progress_path, stamp=stamp)

    def record(outcome: DockOutcome) -> None:
        append_progress(progress_path, [outcome], stamp=stamp)

    inputs.record = record

    def exclude(failure: dict[str, str]) -> None:
        record(
            DockOutcome(failure["id"], error=failure["detail"], failure_reason=failure["reason"])
        )
        state.excluded.append(failure)

    def dispatch(prepared: list[PreparedLigand], outcomes: dict[str, DockOutcome]) -> None:
        with tempfile.TemporaryDirectory(prefix="ankyra-al-") as work:
            workdir = Path(work)
            files = _write_ligand_inputs(engine, prepared, workdir)
            for failure in files.failures:
                exclude(failure)
            if not files.compounds:
                return
            impl = _build_engine(
                engine,
                **options,
                template_sdf=str(reference.path) if reference is not None else None,
                resolved_mapping=resolved_mapping,
                cache_dir=cache_dir,
                use_cache=use_cache,
            )
            poses = PoseStore(outdir / "poses") if is_dump else None

            def on_progress(outcome: DockOutcome) -> None:
                if poses is not None:
                    outcome = poses.keep(outcome)
                record(outcome)
                outcomes[outcome.compound_id] = outcome

            fresh = impl.dock(
                DockRequest(
                    compounds=files.compounds,
                    receptor=receptor.path,
                    center=box.center,
                    size=box.size,
                    workdir=workdir,
                    dump_poses=is_dump,
                    seed=seed,
                    heavy_atoms_by_id={lig.id: lig.heavy_atom_count for lig in prepared}
                    if engine == "unidock2"
                    else {},
                ),
                on_progress=on_progress,
            )
            for outcome in fresh:
                if outcome.compound_id not in outcomes:
                    on_progress(outcome)
            merge_engine_settings(settings_sink, impl.describe())

    def dock(compounds: Sequence[Compound]) -> dict[str, float]:
        # 入力順を保つ。再開で完了していたものは選択時の3D生成も飛ばしている。
        prepared: list[PreparedLigand] = []
        outcomes: dict[str, DockOutcome] = {}
        for compound in compounds:
            cid = compound["ID"]
            if cid in inputs.completed:
                outcomes[cid] = inputs.completed[cid]
            else:
                prepared.append(inputs.prepared.pop(cid))

        if prepared and reference is not None:
            prepared, rejected = filter_by_common_core(
                reference, prepared, min_core_atoms=min_core_atoms
            )
            for drop in rejected:
                exclude(drop.to_dict())

        if prepared:
            dispatch(prepared, outcomes)

        for item in compounds:
            result = outcomes.get(item["ID"])
            if result is None or result.ok:
                continue
            failure = {
                "id": item["ID"],
                "reason": result.failure_reason or "engine_failed",
                "detail": result.error or "",
                "smiles": item["SMILES"],
            }
            if failure["reason"] in (
                REASON_NO_COMMON_CORE,
                DropReason.PDBQT_FAILED,
                DropReason.SDF_FAILED,
            ):
                state.excluded.append(failure)
            else:
                state.failures.append(failure)
        return {cid: outcome.docking_value for cid, outcome in outcomes.items()}

    return dock


def _initial_state(groups: LibraryGroups, featurizer: Featurizer) -> ALState:
    # 主リストの全行に乱数を一度に割り当て、そのあとで重複・読めない行を外す。
    main = load_main_library(groups.main, featurizer=featurizer, rand=rand_array)
    initial = (
        load_initial_library(groups.initial, featurizer=featurizer)
        if groups.initial is not None
        else []
    )
    restart = (
        load_restart_library(groups.restart, featurizer=featurizer)
        if groups.restart is not None
        else []
    )
    if groups.initial_ids or groups.restart_ids:
        main = [
            c
            for c in main
            if c["ID"] not in groups.initial_ids and c["ID"] not in groups.restart_ids
        ]
        initial = [c for c in initial if c["ID"] in groups.initial_ids]

    main, dropped_main = drop_unfeaturizable(main, libname=groups.main.path.stem)
    initial, dropped_initial = drop_unfeaturizable(initial, libname="initial")
    restart, dropped_restart = drop_unfeaturizable(restart, libname="restart")
    return ALState(
        docked=restart,
        undocked=[*initial, *main],
        n_initial_library=len(initial),
        n_restart=len(restart),
        excluded=[*dropped_initial, *dropped_main, *dropped_restart],
    )


def run_al(
    *,
    libpath: str,
    pdb: str,
    center: list[float] | None = None,
    size: list[float] | None = None,
    boxfile: str | None = None,
    initial_libpath: str | None = None,
    restart_path: str | None = "Skip",
    n_repeat: int | None = None,
    gpus: str | None = None,
    batch_size: int | None = None,
    max_batch_size: int | None = None,
    vram_fraction: float | None = None,
    workers: int | None = None,
    cpu_per_worker: int | None = None,
    num_modes: int | None = None,
    core_atom_mapping: str | None = None,
    cache_dir: str | None = None,
    use_cache: bool = True,
    sample_num: int = 100,
    max_iter: int = 10,
    max_score_cutoff: float = 0.0,
    min_score_cutoff: float = -20.0,
    min_core_atoms: int | None = None,
    debug: bool = False,
    degrees: int = 2,
    nbits: int = 2048,
    resultpath: str = ".",
    sf_name: str = "vina",
    idcol: str = "ID",
    is_dump: bool = False,
    seed: int | None = None,
    template_sdf: str | None = None,
    log_format: str = "text",
    quiet: bool = False,
    on_start: RunStarted | None = None,
    dry_run: bool = False,
    resume: bool = False,
    force: bool = False,
) -> CommandResult:
    """能動学習を回す。引数名は PLAN.md 3.2 の表のとおり。"""
    engine: EngineName = normalize_engine(sf_name)
    outdir = Path(resultpath)
    check_progress_paths(
        state_path(outdir), outdir / AL_DOCKING_PROGRESS, resume=resume, force=force
    )

    from ankyra.engines.commands import (
        _dry_run_payload,
        check_template_engine,
        resolve_engine_options,
    )
    from ankyra.prep.template import (
        default_min_core_atoms,
        load_core_atom_mapping,
        load_reference,
        resolve_core_atom_mapping,
    )

    check_template_engine(engine, template_sdf=template_sdf)
    if min_score_cutoff >= max_score_cutoff or not all(
        map(math.isfinite, (min_score_cutoff, max_score_cutoff))
    ):
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--min-score-cutoff ({min_score_cutoff}) と --max-score-cutoff ({max_score_cutoff}) が不正である",
            "下限と上限には有限な値を指定し、下限より上限を大きくすること",
        )
    options = resolve_engine_options(
        engine,
        exhaustiveness=n_repeat,
        num_modes=num_modes,
        workers=workers,
        cpu_per_worker=cpu_per_worker,
        gpus=gpus,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        vram_fraction=vram_fraction,
        seed=seed,
    )
    box = resolve_box(center=center, size=size, boxfile=boxfile)
    reference = load_reference(template_sdf, box=box) if template_sdf is not None else None
    if min_core_atoms is None and reference is not None:
        min_core_atoms = default_min_core_atoms(reference)
    settings = {
        **options,
        "engine": engine,
        "libpath": libpath,
        "pdb": pdb,
        "idcol": idcol,
        "initial_libpath": initial_libpath,
        "restart_path": restart_path,
        "box": box.to_dict(),
        "n_repeat": options["exhaustiveness"],
        "sample_num": sample_num,
        "max_iter": max_iter,
        "degrees": degrees,
        "nbits": nbits,
        "resultpath": resultpath,
        "min_score_cutoff": min_score_cutoff,
        "max_score_cutoff": max_score_cutoff,
        "template_sdf": template_sdf,
        "core_atom_mapping": core_atom_mapping,
        "min_core_atoms": min_core_atoms,
        "is_dump": is_dump,
        "seed": seed,
        "resume": resume,
        "force": force,
        "cache_dir": cache_dir,
        "use_cache": use_cache,
    }

    # 位置で指定した原子対応は、除外や並べ替えが起きる前の主 CSV の順序で解決する。
    groups = None
    if not resume or core_atom_mapping is not None:
        groups = read_groups(libpath, initial_libpath, restart_path, idcol=idcol)
    resolved_mapping = None
    if core_atom_mapping is not None and groups is not None:
        mapping = load_core_atom_mapping(core_atom_mapping)
        resolved_mapping = resolve_core_atom_mapping(
            mapping, groups.mapping_ids(by_id=isinstance(mapping, dict))
        )

    resume_values = {
        **settings,
        "sf_name": engine,
        "center": list(box.center),
        "size": list(box.size),
        "boxfile": _content_key(boxfile),
        "libpath": _content_key(libpath),
        "initial_libpath": _content_key(initial_libpath),
        "restart_path": None if is_skip(restart_path) else _content_key(restart_path),
        "pdb": _content_key(pdb),
        "template_sdf": _content_key(template_sdf),
        "core_atom_mapping": _content_key(core_atom_mapping),
    }

    if dry_run:
        if resume:
            saved = read_checkpoint(resultpath, settings=resume_values)
            cycle = int(saved["cycle"])
            n_targets = len(saved["undocked"])
            initial_count = int(saved["n_initial_library"])
            restart_count = int(saved["n_restart"])
        else:
            assert groups is not None
            if groups.restart is not None:
                restart_scores(groups.restart)
            cycle = 0
            n_targets = groups.n_targets
            initial_count = len(groups.initial_ids)
            restart_count = len(groups.restart_ids)
        cycles_left = max(0, max_iter - cycle)
        forced = initial_count if cycle == 0 and cycles_left else 0
        planned = min(n_targets, cycles_left * sample_num + forced)
        payload = _dry_run_payload(
            engine_name=engine,
            pdb=Path(pdb),
            box=box,
            n_targets=n_targets,
            settings=settings,
            estimate_count=planned,
        )
        payload.update(
            {
                "n_initial_library": initial_count,
                "n_restart": restart_count,
                "resumed_from_cycle": cycle if resume else None,
                "n_first_cycle": min(planned, sample_num + forced),
            }
        )
        return CommandResult(payload=payload, exit_code=ExitCode.OK)

    with progress_session(
        outdir / AL_DOCKING_PROGRESS, resume=resume, force=force, checkpoint=state_path(outdir)
    ) as session:
        featurizer = Featurizer(radius=degrees, nbits=nbits)
        if resume:
            state = load_state(resultpath, settings=resume_values, featurize=featurizer)
        else:
            assert groups is not None
            seed_global(seed)
            state = _initial_state(groups, featurizer)
        del groups
        if on_start is not None:
            on_start(outdir, settings)
        engine_settings: dict[str, Any] = {}
        inputs = _CycleInputs()
        dock = build_dock_function(
            engine=engine,
            pdb=pdb,
            box=box,
            resultpath=resultpath,
            seed=seed,
            is_dump=is_dump,
            reference=reference,
            min_core_atoms=min_core_atoms,
            options=options,
            resolved_mapping=resolved_mapping,
            use_cache=use_cache,
            cache_dir=cache_dir,
            state=state,
            inputs=inputs,
            settings_sink=engine_settings,
            resume=resume,
        )

        if not resume:
            session.reset()
        configure_logging(
            log_format="json" if log_format == "json" else "text",
            level=logging.DEBUG if debug else logging.INFO,
            quiet=quiet,
            logfile=output_path(resultpath, LOG_FILENAME),
        )
        if not resume:
            # 最初の選択に使う乱数状態も保存する。1サイクル目の中断も通常の再開と同じ。
            save_state(resultpath, state, settings=resume_values)
            session.track_initial_state(state.cycle)

        def surrogate_factory() -> EnsembleSurrogate:
            return EnsembleSurrogate(
                trainer=OptunaLGBMFoldTrainer(seed=seed, time_budget_s=DEFAULT_TIME_BUDGET_S)
            )

        deps = Deps(
            dock=dock,
            surrogate_factory=surrogate_factory,
            # 落とした化合物の ID と理由を状態に積む（再開後も残り、結果に出る）
            error_filter=build_error_filter(
                embed_seed=seed, excluded=state.excluded, inputs=inputs
            ),
        )

        resumed_from_cycle = state.cycle if resume else None

        def checkpoint(current: ALState, report: CycleReport) -> None:
            """1サイクルが完全に終わってから状態を書く（PLAN.md §7.1）。"""
            save_state(resultpath, current, settings=resume_values)

        reports = run_active_learning(
            state,
            deps,
            sample_num=sample_num,
            max_iter=max_iter,
            min_score_cutoff=min_score_cutoff,
            max_score_cutoff=max_score_cutoff,
            resultpath=resultpath,
            on_cycle_end=checkpoint,
        )

    # ドッキングが失敗した化合物は `Docking` が NaN のまま計算済み一覧に残る
    # （PLAN.md §4.4-5 の判断。これは維持する）。だが**終了コードを常に0にすると、
    # 成功したスコアが0件でも呼び出し側は次の工程に進んでしまう。**
    # 失敗した化合物を数え、1件でもあれば共通の部分失敗コード3を返す。
    # 前処理や共通骨格で落ちた化合物は、エンジンに渡っていないので
    # 「エンジンの失敗」として**二重に数えない**（理由が2つ並ぶと件数が合わない）
    excluded_ids = {str(item.get("id", "")) for item in state.excluded}
    failures_by_id = {failure["id"]: failure for failure in state.failures}
    failed = [
        {
            "id": item["ID"],
            "reason": "engine_failed",
            "cycle_libname": item["Libname"],
            **failures_by_id.get(item["ID"], {}),
        }
        for item in state.docked
        if not math.isfinite(item["Docking"]) and item["ID"] not in excluded_ids
    ]
    n_scored = len(state.docked) - len(failed) - len(excluded_ids & {c["ID"] for c in state.docked})
    # **前処理や共通骨格で落ちた分も失敗として数える。** 計算に投げられなかった
    # 化合物を数えないと、1件のライブラリが全件除外されても終了0・失敗0件に
    # 見えてしまう（`A,[Zn+2]` だけのリストで実際にそうなっていた）。
    # 同じ化合物が複数サイクルで落ちることは無いが、念のため ID で重複を除く。
    seen_excluded: set[str] = set()
    excluded_unique: list[dict[str, str]] = []
    for item in state.excluded:
        key = str(item.get("id", ""))
        if key in seen_excluded:
            continue
        seen_excluded.add(key)
        excluded_unique.append(item)

    return CommandResult(
        payload={
            "engine": engine,
            # 解決後のエンジン設定。`dock` と同じ鍵が入る。
            # `seed_is_auto` が真なら、その実行の Vina は自動シードを使っている
            # （`--seed` 省略または `--seed 0`）ので再現しない。
            # 1件も計算しなかった場合は null
            "engine_settings": engine_settings or None,
            "n_cycles": len(reports),
            "n_docked": len(state.docked),
            # 実際にスコアが付いた件数。`n_docked` には失敗も入っているので
            # 「成功したか」はこちらで判断する
            "n_scored": n_scored,
            # `excluded_unique` に読めなかった SMILES も入っている（状態に積むため）
            "n_failed": len(failed) + len(excluded_unique),
            # 落とした化合物（読めない SMILES・禁止元素・共通骨格）とエンジンの失敗
            "failed": [*excluded_unique, *failed],
            "n_undocked": len(state.undocked),
            "n_initial_library": state.n_initial_library,
            "n_restart": state.n_restart,
            "resumed_from_cycle": resumed_from_cycle,
            "cycles": [
                {
                    "cycle": report.cycle,
                    "n_docked_now": report.n_docked_now,
                    "n_trained_on": report.n_trained_on,
                    "n_dropped_by_error_filter": report.partition.n_dropped,
                    "trained": report.trained,
                    "training_failures": report.training_failures,
                    "trials_per_fold": report.trials_per_fold,
                    # 真なら探索が打ち切られた疑いがある。数値の出方が機械の
                    # 速さに依存するので、再現性を判断する材料として出す
                    "budget_fired": report.budget_fired,
                    "train": stats_to_dict(report.train_stats),
                    "test": stats_to_dict(report.test_stats),
                    "outputs": report.outputs,
                }
                for report in reports
            ],
        },
        exit_code=(ExitCode.OK if not (failed or excluded_unique) else ExitCode.PARTIAL),
        output_dir=str(outdir),
        resolved_settings=settings,
    )


__all__ = ["build_dock_function", "build_error_filter", "run_al"]
