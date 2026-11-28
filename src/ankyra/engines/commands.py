"""``ankyra dock`` の処理。CLI は引数の定義だけを持ち、中身はここに置く。

流れは次のとおり。前処理（段階2）とエンジン（段階3以降）を組み合わせるだけで、
ここに計算の中身は書かない。

1. エンジン名を正規化し、ボックスを解決する
2. 受容体を、そのエンジンが受け取る形式にする（キャッシュを使う）
3. 化合物リストを読み、エラー化合物を除き、入力ファイルを書く
4. ``--resume`` なら、既に終わった化合物を飛ばす
5. エンジンを呼ぶ（結果は入力順に戻る）
6. 化合物1件ごとの状態を追記し、結果 CSV を原子的に書く
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

from ankyra.config import EngineName, normalize_engine
from ankyra.engines.base import DockOutcome, DockRequest, summarize
from ankyra.errors import ErrorCode, ExitCode, UsageError
from ankyra.io.box import Box, resolve_box
from ankyra.io.library import DEFAULT_ID_COLUMN, read_library
from ankyra.io.results import (
    DOCK_RESULT_FILENAME,
    PROGRESS_FILENAME,
    ProgressStamp,
    append_progress,
    load_progress,
    settings_fingerprint,
    split_remaining,
    write_dock_results,
)
from ankyra.logging_setup import get_logger
from ankyra.prep.cache import PrepCache, file_sha256
from ankyra.prep.commands import CommandResult
from ankyra.prep.ligand import (
    remove_error_compounds,
    write_pdbqt_files,
    write_sdf_files,
)
from ankyra.prep.receptor import ReceptorFormat, prepare_receptor

log = get_logger("dock")

#: エンジンごとに要る受容体の形式（docs/engines.md）。
RECEPTOR_FORMAT: dict[str, ReceptorFormat] = {"vina": "pdbqt", "unidock2": "dms"}

#: 実行専用の作業ディレクトリ（出力先の下に作る）。**利用者のファイルと混ざらない
#: 名前にする。** ここに置いたものは本ツールのものなので、次の実行で置き換えてよい。
PRIVATE_WORK_DIRNAME: Final = ".ankyra-work"

#: エンジンごとに要る配位子の形式。
LIGAND_FORMAT: dict[str, str] = {"vina": "pdbqt", "unidock2": "sdf"}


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
    resume: bool = False,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    template_sdf: str | Path | None = None,
    core_atom_mapping: str | Path | None = None,
    min_core_atoms: int | None = None,
    gpus: str | None = None,
    batch_size: int | None = None,
    max_batch_size: int | None = None,
    dry_run: bool = False,
) -> CommandResult:
    """ドッキングを1回走らせる。"""
    engine_name: EngineName = normalize_engine(engine)
    box = resolve_box(center=center, size=size, boxfile=boxfile)

    check_template_engine(engine_name, template_sdf=template_sdf)

    outdir = Path(resultpath)
    library = read_library(libpath, idcol=idcol)

    if dry_run:
        return CommandResult(
            payload=_dry_run_payload(
                engine_name=engine_name,
                pdb=Path(pdb),
                box=box,
                n_targets=len(library),
                settings={
                    "engine": engine_name,
                    "exhaustiveness": exhaustiveness,
                    "num_modes": num_modes,
                    "workers": workers,
                    "cpu_per_worker": cpu_per_worker,
                    "seed": seed,
                    "dump_poses": dump_poses,
                    "resultpath": str(outdir),
                    "resume": resume,
                },
            ),
            exit_code=ExitCode.OK,
        )

    # **入力の検証は、環境に依存する処理より前に行う。**
    # 受容体の変換は外部エンジンを呼ぶので、参照化合物の不備より先に
    # 「エンジンが無い」で落ちると、利用者に最も有用なエラーが隠れてしまう。
    reference = None
    if template_sdf is not None:
        from ankyra.prep.template import load_reference

        reference = load_reference(template_sdf, box=box)

    outdir.mkdir(parents=True, exist_ok=True)
    cache = PrepCache(cache_dir, kind="receptor") if use_cache else None
    # `--no-cache` のときの中間受容体は**実行専用のディレクトリ**に置く。
    # 入力の隣に置くと利用者のファイルと衝突し、出力先の直下に置くと
    # `--resultpath` を省略したときにカレント（利用者のディレクトリ）の
    # 既存ファイルを上書きしてしまう。名前に本ツールの印を付けて、
    # 利用者のものと混ざらないようにする。
    receptor = prepare_receptor(
        pdb,
        fmt=RECEPTOR_FORMAT[engine_name],
        cache=cache,
        private_outdir=outdir / PRIVATE_WORK_DIRNAME,
    )

    # 化合物の前処理。エラー化合物は理由つきで落とす（3.3.4）
    compounds = list(zip(library.ids, library.smiles, strict=True))
    prepared = remove_error_compounds(compounds, embed_seed=seed)
    failures: list[dict[str, str]] = [item.to_dict() for item in prepared.dropped]

    # 共通骨格の絞り込み（参照化合物は上で既に検証してある）
    reference_info: dict[str, Any] | None = None
    if reference is not None:
        from ankyra.prep.template import (
            default_min_core_atoms,
            filter_by_common_core,
            load_core_atom_mapping,
        )

        threshold = default_min_core_atoms(reference) if min_core_atoms is None else min_core_atoms
        kept, dropped_by_core = filter_by_common_core(
            reference, prepared.prepared, min_core_atoms=threshold
        )
        prepared = replace(prepared, prepared=kept)
        failures.extend(item.to_dict() for item in dropped_by_core)
        reference_info = {
            **reference.to_dict(),
            "min_core_atoms": threshold,
            "n_dropped_by_core": len(dropped_by_core),
        }
        if core_atom_mapping is not None:
            reference_info["n_core_atom_mapping"] = len(load_core_atom_mapping(core_atom_mapping))

    # 再開: 既に終わった化合物を飛ばす。
    # **ID だけで突き合わせない。** その結果がどの入力から出たのかを一緒に記録し、
    # 合わなければ止める（同じ ID で中身を差し替えた場合、受容体やボックスや
    # 探索の強さを変えた場合）。
    progress_path = outdir / PROGRESS_FILENAME
    # 原子対応は化合物ごとに違い、**どの対応が当たったか**で結果が変わる。
    # ファイルのハッシュだけでは、CSV の並びを変えて別の対応が当たった場合を
    # 捕まえられない（ID も SMILES も同じままなので）
    resolved_mapping: dict[str, Any] = {}
    if core_atom_mapping is not None:
        from ankyra.prep.template import load_core_atom_mapping, resolve_core_atom_mapping

        resolved_mapping = resolve_core_atom_mapping(
            load_core_atom_mapping(core_atom_mapping), list(library.ids)
        )

    stamp = ProgressStamp(
        smiles_by_id=dict(zip(library.ids, library.smiles, strict=True)),
        extra_by_id={compound_id: resolved_mapping.get(compound_id) for compound_id in library.ids},
        settings=settings_fingerprint(
            {
                "engine": engine_name,
                # 受容体はパスではなく**内容**で見る。同じパスの別構造を捕まえる
                "receptor": file_sha256(receptor.path),
                "receptor_format": receptor.format,
                "center": list(box.center),
                "size": list(box.size),
                "exhaustiveness": exhaustiveness,
                "num_modes": num_modes,
                "cpu_per_worker": cpu_per_worker,
                "seed": seed,
                "template_sdf": (file_sha256(template_sdf) if template_sdf is not None else None),
                "core_atom_mapping": (
                    file_sha256(core_atom_mapping) if core_atom_mapping is not None else None
                ),
            }
        ),
    )
    completed = load_progress(progress_path, stamp=stamp) if resume else {}
    prepared_ids = [lig.id for lig in prepared.prepared]
    remaining_ids, already_done = split_remaining(prepared_ids, completed)
    if completed:
        log.info(
            "再開: %d 件は完了済みなので飛ばす（残り %d 件）",
            len(already_done),
            len(remaining_ids),
            extra={"n_completed": len(already_done), "n_remaining": len(remaining_ids)},
        )

    # 集合はループの**前で一度だけ**作る。内包表記の中に書くと化合物ごとに
    # 作り直され、10万件なら約100億件の挿入をしてからドッキングに進む
    remaining = set(remaining_ids)
    to_dock = [lig for lig in prepared.prepared if lig.id in remaining]
    outcomes: list[DockOutcome] = []
    # 解決後のエンジン設定。実際にドッキングした場合だけ入る（再開で全件が
    # 済んでいればエンジンを立てないので null）。
    engine_settings: dict[str, Any] | None = None
    if to_dock:
        with tempfile.TemporaryDirectory(prefix="ankyra-dock-") as work:
            workdir = Path(work)
            ligand_files = _write_ligand_inputs(engine_name, to_dock, workdir)
            failures.extend(ligand_files.failures)
            request = DockRequest(
                compounds=ligand_files.compounds,
                receptor=receptor.path,
                center=box.center,
                size=box.size,
                workdir=workdir,
                dump_poses=dump_poses,
                seed=seed,
            )
            engine_impl = _build_engine(
                engine_name,
                exhaustiveness=exhaustiveness,
                num_modes=num_modes,
                workers=workers,
                cpu_per_worker=cpu_per_worker,
                gpus=gpus,
                batch_size=batch_size,
                max_batch_size=max_batch_size,
                template_sdf=template_sdf,
                core_atom_mapping=core_atom_mapping,
                # **元の化合物リストの ID**に結び付ける（前処理での除外より前）。
                # 除外後の並びで結び付けると、落ちた化合物の分だけ位置がずれて
                # 別の化合物に別の対応が当たる
                compound_ids=list(library.ids),
            )

            # **1件（GPU ならバッチ）終わるたびに履歴へ書く。** 全件の完了を
            # 待ってから書くと、終了直前に中断したときにそれまでの完了分が
            # 次回の `--resume` で再計算される。追記だけなので壊れない。
            def record(outcome: DockOutcome) -> None:
                # **ポーズも完了時点で移す。** 履歴に一時ファイルのパスを書くと、
                # 再開したときにその行が消えた場所を指す（終了0のまま）
                if dump_poses:
                    outcome = _keep_poses([outcome], outdir / "poses")[0]
                append_progress(progress_path, [outcome], stamp=stamp)

            outcomes = engine_impl.dock(request, on_progress=record)
            # dock() のあとに取る。GPU の番号やワーカ数は走ってから確定する
            engine_settings = engine_impl.describe()
            if dump_poses:
                outcomes = _keep_poses(outcomes, outdir / "poses")

    # 入力順に並べ直して書く（完了済みと今回の結果を合わせる）
    by_id = {o.compound_id: o for o in [*already_done, *outcomes]}
    ordered = [by_id[cid] for cid in prepared_ids if cid in by_id]
    smiles_by_id = dict(zip(library.ids, library.smiles, strict=True))
    result_path = outdir / DOCK_RESULT_FILENAME
    write_dock_results(result_path, ordered, smiles_by_id=smiles_by_id)

    engine_failures = [
        {"id": o.compound_id, "reason": "engine_failed", "detail": o.error or ""}
        for o in ordered
        if not o.ok
    ]
    failures.extend(engine_failures)

    n_total = len(library)
    n_failed = len(failures)
    payload: dict[str, Any] = {
        "engine": engine_name,
        "engine_settings": engine_settings,
        "reference": reference_info,
        "receptor": receptor.to_dict(),
        "box": box.to_dict(),
        "n_input": n_total,
        "n_docked": sum(1 for o in ordered if o.ok),
        "n_failed": n_failed,
        "n_resumed": len(already_done),
        "summary": summarize(ordered),
        "failed": failures,
        "output": {"results_csv": str(result_path), "progress": str(progress_path)},
    }
    if n_failed == 0:
        return CommandResult(payload=payload, exit_code=ExitCode.OK, output_dir=str(outdir))
    rate = n_failed / n_total if n_total else 1.0
    if rate > max_failure_rate:
        log.error(
            "失敗した割合 %.3f が上限 %.3f を超えた",
            rate,
            max_failure_rate,
            extra={"failure_rate": rate, "max_failure_rate": max_failure_rate},
        )
    return CommandResult(payload=payload, exit_code=ExitCode.PARTIAL, output_dir=str(outdir))


class _LigandInputs:
    """エンジンに渡す配位子ファイルと、書けなかったものの記録。"""

    def __init__(self, compounds: list[tuple[str, Path]], failures: list[dict[str, str]]) -> None:
        self.compounds = compounds
        self.failures = failures


def _write_ligand_inputs(
    engine_name: EngineName, ligands: list[Any], workdir: Path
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


def _build_engine(
    engine_name: EngineName,
    *,
    exhaustiveness: int | None,
    num_modes: int | None,
    workers: int | None,
    cpu_per_worker: int | None,
    gpus: str | None = None,
    batch_size: int | None = None,
    max_batch_size: int | None = None,
    template_sdf: str | Path | None = None,
    core_atom_mapping: str | Path | None = None,
    compound_ids: Sequence[str] | None = None,
) -> Any:
    """エンジンの実体を作る。

    ``compound_ids`` は原子対応を化合物 ID に結び付けるために使う
    （位置で持つとバッチ分割で別の化合物に当たる）。
    """
    if engine_name == "unidock2":
        from ankyra.engines.unidock2 import MultiGpuUniDock2Engine, UniDock2Settings
        from ankyra.parallel.gpu import DEFAULT_MAX_BATCH, resolve_gpus
        from ankyra.prep.template import load_core_atom_mapping, resolve_core_atom_mapping

        settings = UniDock2Settings(
            exhaustiveness=exhaustiveness if exhaustiveness is not None else 512,
            num_pose=num_modes if num_modes is not None else 10,
            template_docking=template_sdf is not None,
            reference_sdf=str(template_sdf) if template_sdf is not None else None,
            # **ID に結び付けてから渡す。** 位置で持つと、バッチを分けた時点で
            # 別の化合物に別の対応が当たる
            core_atom_mapping=(
                resolve_core_atom_mapping(
                    load_core_atom_mapping(core_atom_mapping), compound_ids or []
                )
                if core_atom_mapping is not None
                else None
            ),
        )
        return MultiGpuUniDock2Engine(
            settings=settings,
            gpus=resolve_gpus(gpus),
            batch_size=batch_size,
            max_batch_size=(max_batch_size if max_batch_size is not None else DEFAULT_MAX_BATCH),
        )

    from ankyra.engines.vina import (
        VINA_DEFAULT_EXHAUSTIVENESS,
        VINA_DEFAULT_NUM_MODES,
        VinaEngine,
        VinaSettings,
    )

    settings_vina = VinaSettings(
        exhaustiveness=(
            exhaustiveness if exhaustiveness is not None else VINA_DEFAULT_EXHAUSTIVENESS
        ),
        num_modes=num_modes if num_modes is not None else VINA_DEFAULT_NUM_MODES,
        cpu_per_worker=cpu_per_worker if cpu_per_worker is not None else 1,
    )
    return VinaEngine(settings=settings_vina, workers=workers)


def _keep_poses(outcomes: list[DockOutcome], posedir: Path) -> list[DockOutcome]:
    """ポーズファイルを作業ディレクトリから出力先へ移す。"""
    from dataclasses import replace

    posedir.mkdir(parents=True, exist_ok=True)
    kept: list[DockOutcome] = []
    for outcome in outcomes:
        if outcome.pose_path is None:
            kept.append(outcome)
            continue
        source = Path(outcome.pose_path)
        if not source.is_file():
            kept.append(replace(outcome, pose_path=None))
            continue
        target = posedir / source.name
        shutil.copyfile(source, target)
        kept.append(replace(outcome, pose_path=str(target)))
    return kept


def _dry_run_payload(
    *,
    engine_name: EngineName,
    pdb: Path,
    box: Box,
    n_targets: int,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """``--dry-run`` の出力。実行予定の外部コマンドを1件分だけ例示する。"""
    from ankyra.engines.vina import VINA_DEFAULT_EXHAUSTIVENESS, VinaSettings, build_command

    planned: list[list[str]] = []
    if engine_name == "unidock2":
        # 設定は YAML 以外から渡せないので、実行予定のコマンドはこれだけになる
        planned.append(["unidock2", "docking", "-cf", "<書き出す config.yaml>"])
    elif engine_name == "vina":
        planned.append(
            build_command(
                binary="vina",
                receptor=Path("<受容体の PDBQT>"),
                ligand=Path("<化合物の PDBQT>"),
                out=Path("<出力の PDBQT>"),
                center=box.center,
                size=box.size,
                settings=VinaSettings(
                    exhaustiveness=settings.get("exhaustiveness") or VINA_DEFAULT_EXHAUSTIVENESS,
                    cpu_per_worker=settings.get("cpu_per_worker") or 1,
                ),
                seed=settings.get("seed"),
            )
        )
    # 1化合物あたりの実測値（exhaustiveness 8、901原子の受容体、--cpu 1）
    seconds_per_ligand = 15.0
    workers = settings.get("workers")
    if workers is None:
        from ankyra.parallel.cpu import default_workers

        workers = default_workers()
    return {
        "dry_run": True,
        "settings": {**settings, "pdb": str(pdb), "box": box.to_dict(), "workers": workers},
        "planned_commands": planned,
        "n_targets": n_targets,
        "estimated_seconds": round(n_targets / max(1, workers) * seconds_per_ligand, 1),
    }


__all__ = ["LIGAND_FORMAT", "RECEPTOR_FORMAT", "run_dock"]
