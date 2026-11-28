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
from pathlib import Path
from typing import Any, Final

from ankyra.al.checkpoint import load_state, save_state, state_path
from ankyra.al.compound import Compound
from ankyra.al.library import (
    Featurizer,
    check_id_collisions,
    drop_unfeaturizable,
    is_skip,
    load_initial_library,
    load_main_library,
    load_restart_library,
)
from ankyra.al.loop import ALState, CycleReport, Deps, run_active_learning
from ankyra.al.model import DEFAULT_TIME_BUDGET_S, EnsembleSurrogate, OptunaLGBMFoldTrainer
from ankyra.al.rng import rand_array
from ankyra.al.rng import seed as seed_global
from ankyra.al.sampling import ErrorFilter
from ankyra.config import EngineName, normalize_engine
from ankyra.errors import ErrorCode, ExitCode, UsageError
from ankyra.io.box import resolve_box
from ankyra.logging_setup import configure_logging, get_logger
from ankyra.prep.commands import CommandResult
from ankyra.report import LOG_FILENAME, output_path, stats_to_dict

log = get_logger("al")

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


def build_error_filter(
    *, embed_seed: int | None, excluded: list[dict[str, str]] | None = None
) -> ErrorFilter:
    """エラー化合物の除去（PLAN.md 3.3.4）を選択に差し込む形にする。

    ``excluded`` を渡すと、**落とした化合物の ID と理由を積む**。
    件数だけだと、全件が除外されても「失敗0件・終了0」に見えてしまう
    （`A,[Zn+2]` だけのリストで実際にそうなっていた）。
    """
    from ankyra.prep.ligand import remove_error_compounds

    def filter_compounds(library: list[Compound]) -> list[Compound]:
        if not library:
            return library
        result = remove_error_compounds(
            [(item["ID"], item["SMILES"]) for item in library], embed_seed=embed_seed
        )
        kept = {ligand.id for ligand in result.prepared}
        if excluded is not None:
            excluded.extend(item.to_dict() for item in result.dropped)
        return [item for item in library if item["ID"] in kept]

    return filter_compounds


def build_dock_function(
    *,
    engine: EngineName,
    pdb: str,
    center: list[float] | None,
    size: list[float] | None,
    boxfile: str | None,
    n_repeat: int,
    resultpath: str,
    idcol: str,
    seed: int | None,
    is_dump: bool,
    smiles_by_id: dict[str, str],
    excluded: list[dict[str, str]],
    settings_sink: dict[str, Any],
    template_sdf: str | None = None,
    min_core_atoms: int | None = None,
) -> Any:
    """ドッキングを行う関数を作る。

    ``--n-repeat`` を ``--exhaustiveness`` に対応させる（モジュールの docstring 参照）。
    """
    import tempfile

    from ankyra.engines.base import DockOutcome, DockRequest
    from ankyra.engines.commands import (
        RECEPTOR_FORMAT,
        _build_engine,
        _keep_poses,
        _write_ligand_inputs,
    )
    from ankyra.io.results import (
        ProgressStamp,
        append_progress,
        load_progress,
        settings_fingerprint,
    )
    from ankyra.prep.cache import PrepCache, file_sha256
    from ankyra.prep.ligand import remove_error_compounds
    from ankyra.prep.receptor import prepare_receptor

    box = resolve_box(center=center, size=size, boxfile=boxfile)

    # **テンプレートの検証と共通骨格の絞り込みを `dock` と同じにする。**
    # ここで行っていなかったため、同じ参照 SDF と同じ化合物でも
    # `dock` は共通骨格が足りない化合物を除外するのに、`al` はそれを
    # エンジンまで渡して学習に使っていた（同じ入力で計算条件が違っていた）。
    # 検証は受容体の変換（外部エンジンを呼ぶ）より前に行う。
    reference = None
    if template_sdf is not None:
        from ankyra.prep.template import load_reference

        reference = load_reference(template_sdf, box=box)
    from ankyra.prep.template import default_min_core_atoms

    receptor = prepare_receptor(pdb, fmt=RECEPTOR_FORMAT[engine], cache=PrepCache(kind="receptor"))

    # 化合物1件ごとのドッキング結果を残す。**サイクルの途中で中断しても、
    # 次回そのサイクルをやり直すときに完了分を再計算しない。**
    # 以前は一時ディレクトリにしか置かなかったので、学習中に中断すると
    # そのサイクルの全件をやり直していた。
    progress_path = Path(resultpath) / AL_DOCKING_PROGRESS
    score_settings = settings_fingerprint(
        {
            "engine": engine,
            "receptor": file_sha256(receptor.path),
            "center": list(box.center),
            "size": list(box.size),
            "n_repeat": n_repeat,
            "seed": seed,
            "template_sdf": (file_sha256(template_sdf) if template_sdf is not None else None),
            # **解決後の下限**を入れる。これで誰が計算対象になるかが決まるので、
            # 変えたらドッキングの履歴も使い回してはいけない
            "min_core_atoms": (
                default_min_core_atoms(reference)
                if (reference is not None and min_core_atoms is None)
                else min_core_atoms
            ),
        }
    )

    # **履歴の照合には全化合物の対応表を使う。** そのサイクル分だけを渡すと、
    # 前のサイクルで書いた行の ID が表に無く、照合が「別の化合物」と判定して
    # 再開を拒否してしまう（履歴は実行をまたいで積み上がる）。
    stamp = ProgressStamp(smiles_by_id=dict(smiles_by_id), settings=score_settings)

    def dock(compounds: Any) -> dict[str, float]:
        if not compounds:
            return {}
        wanted = {str(item["ID"]) for item in compounds}
        completed = load_progress(progress_path, stamp=stamp)
        done = {cid: completed[cid] for cid in wanted if cid in completed}
        if done:
            log.info(
                "完了済みのドッキング %d 件を履歴から使う（残り %d 件）",
                len(done),
                len(wanted) - len(done),
                extra={"n_reused": len(done), "n_remaining": len(wanted) - len(done)},
            )
        todo = [item for item in compounds if str(item["ID"]) not in done]
        outcomes: list[DockOutcome] = list(done.values())

        if todo:
            prepared = remove_error_compounds(
                [(item["ID"], item["SMILES"]) for item in todo], embed_seed=seed
            )
            dropped: list[dict[str, str]] = [item.to_dict() for item in prepared.dropped]
            if reference is not None:
                from dataclasses import replace as _replace

                from ankyra.prep.template import default_min_core_atoms, filter_by_common_core

                threshold = (
                    default_min_core_atoms(reference) if min_core_atoms is None else min_core_atoms
                )
                kept, dropped_by_core = filter_by_common_core(
                    reference, prepared.prepared, min_core_atoms=threshold
                )
                prepared = _replace(prepared, prepared=kept)
                dropped.extend(item.to_dict() for item in dropped_by_core)
            excluded.extend(dropped)
            with tempfile.TemporaryDirectory(prefix="ankyra-al-") as work:
                workdir = Path(work)
                inputs = _write_ligand_inputs(engine, prepared.prepared, workdir)
                if not inputs.compounds:
                    # **エンジンを作らない。** `todo` があっても、前処理や共通骨格で
                    # 全件落ちると渡す化合物が無くなる。それでもエンジンを作ると
                    # `engine_settings` に GPU 番号や投入件数が入り、**実際には
                    # 一度も計算していないのに使ったように見える**。
                    # 呼び出し側が「GPU を使ったか」を JSON から判別できるように、
                    # 生成・実行・設定の更新をまとめて飛ばす。
                    log.info(
                        "渡す化合物が無いのでエンジンを呼ばない（%d 件すべて落ちた）",
                        len(todo),
                        extra={"n_dropped": len(todo)},
                    )
                    return {o.compound_id: o.docking_value for o in outcomes}
                impl = _build_engine(
                    engine,
                    exhaustiveness=n_repeat,
                    num_modes=None,
                    workers=None,
                    cpu_per_worker=None,
                    template_sdf=template_sdf,
                    compound_ids=[compound_id for compound_id, _ in inputs.compounds],
                )

                def record(outcome: DockOutcome) -> None:
                    # **ポーズも完了時点で移す。** 履歴に一時ファイルのパスを
                    # 書いてしまうと、再開したときに消えた場所を指す
                    if is_dump:
                        outcome = _keep_poses([outcome], Path(resultpath) / "poses")[0]
                    append_progress(progress_path, [outcome], stamp=stamp)

                fresh = impl.dock(
                    DockRequest(
                        compounds=inputs.compounds,
                        receptor=receptor.path,
                        center=box.center,
                        size=box.size,
                        workdir=workdir,
                        dump_poses=is_dump,
                        seed=seed,
                    ),
                    on_progress=record,
                )
                # **dock() のあとに取る。** シードやワーカ数は走ってから確定する
                # （`dock` コマンドと同じ順序）。自動シードかどうかはここで分かる
                settings_sink.update(impl.describe())
                if is_dump:
                    fresh = _keep_poses(fresh, Path(resultpath) / "poses")
            outcomes.extend(fresh)
        return {o.compound_id: o.docking_value for o in outcomes}

    return dock


def run_al(
    *,
    libpath: str,
    pdb: str,
    center: list[float] | None = None,
    size: list[float] | None = None,
    boxfile: str | None = None,
    initial_libpath: str | None = None,
    restart_path: str | None = "Skip",
    n_repeat: int = 8,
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
    dry_run: bool = False,
    resume: bool = False,
) -> CommandResult:
    """能動学習を回す。引数名は PLAN.md 3.2 の表のとおり。"""
    engine: EngineName = normalize_engine(sf_name)

    # Vina とテンプレートドッキングの併用を拒否する。`dock` と同じ条件に同じエラー。
    # ここで見ていなかったため、`al --template-sdf` を既定の Vina が黙って無視し、
    # 拘束が効かないドッキング結果で学習が進んでいた
    from ankyra.engines.commands import check_template_engine

    check_template_engine(engine, template_sdf=template_sdf)

    if min_score_cutoff >= max_score_cutoff:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--min-score-cutoff ({min_score_cutoff}) が "
            f"--max-score-cutoff ({max_score_cutoff}) 以上である",
            "下限より上限を大きくすること。学習に使うスコアの範囲が空になる",
        )

    outdir = Path(resultpath)
    outdir.mkdir(parents=True, exist_ok=True)
    # 3.3.8 の出力一覧にある activelearning.log をここで立てる
    configure_logging(
        log_format="json" if log_format == "json" else "text",
        level=logging.DEBUG if debug else logging.INFO,
        quiet=quiet,
        logfile=output_path(resultpath, LOG_FILENAME),
    )

    # 乱数のシードは、化合物リストを読む前に適用する
    seed_global(seed)
    featurizer = Featurizer(radius=degrees, nbits=nbits)

    # 再開の可否に効く設定。状態ファイルに入れて次回と突き合わせる。
    # **ファイルはパスではなく内容で見る。** 同じパスの受容体を別の構造に、
    # 同じパスの化合物リストを別の中身に差し替えて再開した場合も捕まえる必要がある
    # （パスだけ比べていると通ってしまい、別の条件の結果が混ざる）。
    resume_values = {
        "libpath": _content_key(libpath),
        "initial_libpath": _content_key(initial_libpath),
        "restart_path": None if is_skip(restart_path) else _content_key(restart_path),
        "pdb": _content_key(pdb),
        "center": center,
        "size": size,
        "boxfile": _content_key(boxfile),
        "sf_name": engine,
        "idcol": idcol,
        "degrees": degrees,
        "nbits": nbits,
        "sample_num": sample_num,
        "min_score_cutoff": min_score_cutoff,
        "max_score_cutoff": max_score_cutoff,
        "n_repeat": n_repeat,
        "template_sdf": _content_key(template_sdf),
        # 共通骨格の下限は**どの化合物が計算されるか**を変えるので、
        # 再開の可否に効く（下限を変えて再開すると旧条件の結果が混ざる）
        "min_core_atoms": min_core_atoms,
        "seed": seed,
    }

    if resume and not state_path(resultpath).is_file():
        # **1サイクル目の途中で落ちた場合は状態ファイルがまだ無い。**
        # そこで拒否すると、せっかく残っているドッキングの履歴が使えない。
        # 最初から回しつつ、ドッキングは履歴から返す（`docking_progress.jsonl`）。
        log.warning(
            "状態ファイルが無いので最初のサイクルから始める"
            "（完了済みのドッキングは履歴から使う）: %s",
            state_path(resultpath),
            extra={"state": str(state_path(resultpath))},
        )
        resume = False

    if resume:
        # 状態ファイルから戻す。化合物リストは読み直さない（状態ファイルが
        # 計算済み・未計算の両方を持っている）。乱数状態もここで戻る。
        state = load_state(resultpath, settings=resume_values, featurize=featurizer)
        initial_count = state.n_initial_library
        restart_count = 0
        # 再開時は状態ファイルの化合物を使うので、読み込み時の検査は済んでいる。
        # 読めなかった SMILES は `state.excluded` に入って戻ってくる
        unreadable = []
    else:
        # 3.3.1 の初期値。主リストだけが乱数を使う
        main = load_main_library(libpath, idcol=idcol, featurizer=featurizer, rand=rand_array)
        initial = (
            load_initial_library(initial_libpath, idcol=idcol, featurizer=featurizer)
            if initial_libpath
            else []
        )
        restart = (
            []
            if is_skip(restart_path)
            else load_restart_library(str(restart_path), idcol=idcol, featurizer=featurizer)
        )

        # **ID の衝突を3つのリストを横断して調べる。** 計算結果は ID をキーにした
        # 辞書で化合物に戻すので、別のファイルの別の化合物が同じ ID を持っていると
        # 片方のスコアが両方に書かれる。計算を始める前に止める。
        check_id_collisions(
            [
                (Path(libpath).stem, main),
                (Path(initial_libpath).stem if initial_libpath else "initial", initial),
                (Path(str(restart_path)).stem if not is_skip(restart_path) else "restart", restart),
            ]
        )

        # SMILES が読めずフィンガープリントを作れない行を落とす。
        # **乱数を割り当てた後に落とす**ので、残る行の初期値は変わらない（3.3.1）。
        main, dropped_main = drop_unfeaturizable(main, libname=Path(libpath).stem)
        initial, dropped_initial = drop_unfeaturizable(initial, libname="initial")
        restart, dropped_restart = drop_unfeaturizable(restart, libname="restart")
        unreadable = [*dropped_initial, *dropped_main, *dropped_restart]

        undocked: list[Compound] = [*initial, *main]
        state = ALState(
            docked=list(restart),
            undocked=undocked,
            n_initial_library=len(initial),
            # **読めなかった SMILES も状態に積む。** チェックポイントに入るので
            # 再開しても同じ累積結果に同じ失敗が出る（以前は再開で消えていた）。
            excluded=list(unreadable),
        )
        initial_count = len(initial)
        restart_count = len(restart)

    if dry_run:
        return CommandResult(
            payload={
                "dry_run": True,
                "settings": {
                    "engine": engine,
                    "libpath": libpath,
                    "pdb": pdb,
                    "n_repeat": n_repeat,
                    "sample_num": sample_num,
                    "max_iter": max_iter,
                    "degrees": degrees,
                    "nbits": nbits,
                    "resultpath": resultpath,
                    "min_score_cutoff": min_score_cutoff,
                    "max_score_cutoff": max_score_cutoff,
                    "is_dump": is_dump,
                    "seed": seed,
                    "resume": resume,
                },
                "n_targets": len(state.undocked),
                "n_initial_library": initial_count,
                "n_restart": restart_count,
                "resumed_from_cycle": state.cycle if resume else None,
                # 1サイクル目は sample_num + 初期化合物リストの件数
                "n_first_cycle": sample_num + initial_count,
                "planned_commands": [],
                "estimated_seconds": None,
            },
            exit_code=ExitCode.OK,
        )

    # エンジンを立てたあとに埋まる（`--seed 0` が自動シードかどうかなど）
    engine_settings: dict[str, Any] = {}

    dock = build_dock_function(
        engine=engine,
        pdb=pdb,
        center=center,
        size=size,
        boxfile=boxfile,
        n_repeat=n_repeat,
        resultpath=resultpath,
        idcol=idcol,
        seed=seed,
        is_dump=is_dump,
        template_sdf=template_sdf,
        min_core_atoms=min_core_atoms,
        # 前処理や共通骨格で落ちた化合物をここに集めて、結果に出す
        # 状態に直接積む。チェックポイントに入るので再開後も件数が残る
        excluded=state.excluded,
        # 解決後のエンジン設定をここに受け取って、結果に出す
        settings_sink=engine_settings,
        # 履歴の照合用。計算済みも未計算も含めた全化合物
        smiles_by_id={
            str(item["ID"]): str(item["SMILES"]) for item in [*state.docked, *state.undocked]
        },
    )

    def surrogate_factory() -> EnsembleSurrogate:
        return EnsembleSurrogate(
            trainer=OptunaLGBMFoldTrainer(seed=seed, time_budget_s=DEFAULT_TIME_BUDGET_S)
        )

    deps = Deps(
        dock=dock,
        surrogate_factory=surrogate_factory,
        # 落とした化合物の ID と理由を状態に積む（再開後も残り、結果に出る）
        error_filter=build_error_filter(embed_seed=seed, excluded=state.excluded),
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
    failed = [
        {"id": item["ID"], "reason": "engine_failed", "cycle_libname": item["Libname"]}
        for item in state.docked
        if math.isnan(item["Docking"]) and item["ID"] not in excluded_ids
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
            "n_initial_library": initial_count,
            "n_restart": restart_count,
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
    )


__all__ = ["build_dock_function", "build_error_filter", "run_al"]
