"""`al` が呼び出し側に返すものの検査（レビュー [6][7][8][9] の再発防止）。

ここで守るのは**出力の約束**である。どれもレビューで実際に踏まれた不具合で、
共通しているのは「終了コード0で、誤った結果や読めない出力を返していた」点である。
自動運用では次の工程に誤りがそのまま渡るので、個別に固定する。
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ankyra.cli import main
from ankyra.errors import ExitCode

FIXTURES = Path(__file__).parent / "fixtures"
RECEPTOR = FIXTURES / "receptor.pdb"
BOXFILE = FIXTURES / "box.csv"

# 実物の Vina を使うテストは、無い環境では飛ばす（指示書9章）
can_dock = shutil.which("vina") is not None and shutil.which("mk_prepare_receptor.py") is not None


def write_library(path: Path, rows: list[tuple[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "SMILES"])
        writer.writerows(rows)
    return path


def run(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    code = main(argv, stdout=out)
    return code, out.getvalue()


def al_argv(library: Path, resultpath: Path, **extra: str) -> list[str]:
    argv = [
        "al",
        "--libpath",
        str(library),
        "--pdb",
        str(RECEPTOR),
        "--boxfile",
        str(BOXFILE),
        "--sf-name",
        "vina",
        "--resultpath",
        str(resultpath),
        "--json",
    ]
    for key, value in extra.items():
        argv += [f"--{key.replace('_', '-')}", value]
    return argv


# --------------------------------------------------------------------------
# [8] 標準出力は厳密な JSON でなければならない
# --------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_json_output_has_no_bare_nan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """**未定義の統計を裸の `NaN` で出さない。**

    Python の `json` は既定で `NaN` という JSON に無い語を書く。終了コード0でも
    `JSON.parse` 相当が失敗し、エージェントが結果を受け取れない。
    1化合物1サイクルだと相関係数などが未定義になるので、実際に出てくる。
    """
    monkeypatch.chdir(tmp_path)
    library = write_library(tmp_path / "lib.csv", [("A", "CCO"), ("B", "CCC")])
    code, stdout = run(
        al_argv(library, tmp_path / "out", sample_num="1", max_iter="1", n_repeat="1", seed="1")
    )
    assert code in (ExitCode.OK, ExitCode.PARTIAL), stdout
    assert "NaN" not in stdout, "裸の NaN が出ている"
    assert "Infinity" not in stdout, "裸の Infinity が出ている"

    # 厳密なパーサ（JSON の規格どおり）で読めることを確かめる
    def reject(constant: str) -> object:
        raise AssertionError(f"JSON に無い語が出ている: {constant}")

    payload = json.loads(stdout, parse_constant=reject)
    assert payload["engine"] == "vina"


@pytest.mark.slow
@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_undefined_statistics_become_null(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """未定義の統計は `null` になる（0 や空文字ではない）。"""
    monkeypatch.chdir(tmp_path)
    library = write_library(tmp_path / "lib.csv", [("A", "CCO"), ("B", "CCC")])
    _, stdout = run(
        al_argv(library, tmp_path / "out", sample_num="1", max_iter="1", n_repeat="1", seed="1")
    )
    cycles = json.loads(stdout)["cycles"]
    assert cycles, "サイクルの記録が無い"
    stats = cycles[0]["train"]
    # 1件では相関係数が定義できないので null になる。0.0 だと「無相関」と読めてしまう
    for key, value in stats.items():
        assert value is None or isinstance(value, (int, float)), f"{key} が数でも null でもない"


# --------------------------------------------------------------------------
# [9] 全件失敗で成功を返さない
# --------------------------------------------------------------------------
def test_all_docking_failures_give_exit_code_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**ドッキングが全件失敗したら部分失敗コード3を返す。**

    失敗した化合物を計算済み一覧に残す §4.4-5 の判断は維持したまま、
    「スコアが付いた件数」を別に数えて終了コードに反映する。
    エンジンが無い環境では終了コード4になるので、ここでは偽のエンジンで失敗させる。
    """
    monkeypatch.chdir(tmp_path)
    library = write_library(tmp_path / "lib.csv", [("A", "CCO"), ("B", "CCC"), ("C", "CCN")])

    import ankyra.al.commands as commands

    def failing_dock_factory(**_: object) -> object:
        def dock(compounds: list[dict[str, object]]) -> dict[str, float]:
            # エンジンの失敗は NaN として返ってくる（engines/base.py の約束）
            return {str(c["ID"]): float("nan") for c in compounds}

        return dock

    monkeypatch.setattr(commands, "build_dock_function", failing_dock_factory)
    code, stdout = run(al_argv(library, tmp_path / "out", sample_num="2", max_iter="1", seed="1"))
    payload = json.loads(stdout)
    assert payload["n_scored"] == 0, "スコアが付いた件数が0でない"
    assert payload["n_failed"] >= 2, payload
    assert code == ExitCode.PARTIAL, f"終了コードが3でなく {code}"
    # 失敗した化合物は計算済み一覧に残る（§4.4-5 の判断は変えない）
    assert payload["n_docked"] >= 2


# --------------------------------------------------------------------------
# [6] リストをまたいだ ID の衝突
# --------------------------------------------------------------------------
def test_same_id_for_different_compounds_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**主リストと初期リストで同じ ID が別の化合物を指していたら計算前に止める。**

    結果は `{ID: スコア}` の辞書で化合物に戻すので、放っておくと片方のスコアが
    両方の行に書かれる（レビューで終了コード0のまま再現した）。
    """
    monkeypatch.chdir(tmp_path)
    main_lib = write_library(tmp_path / "main.csv", [("x", "CCO")])
    initial = write_library(tmp_path / "initial.csv", [("x", "CCN")])
    code, stdout = run(
        [
            *al_argv(main_lib, tmp_path / "out", sample_num="1", max_iter="1"),
            "--initial-libpath",
            str(initial),
        ]
    )
    assert code == ExitCode.USAGE, stdout


def test_same_id_for_the_same_compound_is_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同じ ID で SMILES も同じなら止めない（スコアが同じなので結果は壊れない）。"""
    monkeypatch.chdir(tmp_path)
    main_lib = write_library(tmp_path / "main.csv", [("x", "CCO"), ("y", "CCC")])
    initial = write_library(tmp_path / "initial.csv", [("x", "CCO")])
    code, stdout = run(
        [
            *al_argv(main_lib, tmp_path / "out", sample_num="1", max_iter="1"),
            "--initial-libpath",
            str(initial),
            "--dry-run",
        ]
    )
    assert code == ExitCode.OK, stdout


# --------------------------------------------------------------------------
# [7] 選ばれなかった不正な SMILES で全体が落ちない
# --------------------------------------------------------------------------
def test_unreadable_smiles_does_not_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**読めない SMILES の行があっても、正常な化合物の計算は完走する。**

    レビューでは、選ばれなかった行の `FP=None` が予測の `np.stack` に混ざって
    能動学習全体が落ち、初回の結果もチェックポイントも保存されなかった。
    落とした件数と理由は出力に残す。
    """
    monkeypatch.chdir(tmp_path)
    rows = [(f"C{index:02d}", "CCO") for index in range(6)]
    rows[2] = ("C02", "?")  # 読めない行を真ん中に置く
    library = write_library(tmp_path / "lib.csv", rows)

    import ankyra.al.commands as commands

    def dock_factory(**_: object) -> object:
        def dock(compounds: list[dict[str, object]]) -> dict[str, float]:
            return {str(c["ID"]): -5.0 for c in compounds}

        return dock

    monkeypatch.setattr(commands, "build_dock_function", dock_factory)
    outdir = tmp_path / "out"
    code, stdout = run(al_argv(library, outdir, sample_num="2", max_iter="2", seed="4"))
    payload = json.loads(stdout)

    assert code == ExitCode.PARTIAL, f"落とした行があるので3を期待したが {code}"
    unreadable = [item for item in payload["failed"] if item["reason"] == "unreadable_smiles"]
    assert [item["id"] for item in unreadable] == ["C02"], payload["failed"]
    assert payload["n_cycles"] == 2, "サイクルが完走していない"
    assert payload["n_scored"] >= 4, payload
    # 出力とチェックポイントが残っている
    assert (outdir / "docked_library_iter_1.csv").is_file()
    assert (outdir / "al_state.json").is_file()


def test_dropping_unreadable_rows_does_not_shift_the_random_values(tmp_path: Path) -> None:
    """**読めない行を落としても、残る行の初期値は変わらない。**

    3.3.1 は「化合物リストの行数ぶんの乱数を一度に生成」すると決めている。
    読み込む前に行を減らすと乱数列全体がずれて、不正な行の有無で選択が変わる。
    割り当ててから落とすので、そうならない。
    """
    from ankyra.al.library import Featurizer, drop_unfeaturizable, load_main_library
    from ankyra.al.rng import rand_array
    from ankyra.al.rng import seed as seed_global

    featurizer = Featurizer(radius=2, nbits=64)
    good = write_library(
        tmp_path / "good.csv", [("A", "CCO"), ("B", "CCC"), ("C", "CCN"), ("D", "CCF")]
    )
    # 3行目だけ読めない。他の行は同じ
    mixed = write_library(
        tmp_path / "mixed.csv", [("A", "CCO"), ("B", "CCC"), ("C", "?"), ("D", "CCF")]
    )

    seed_global(7)
    from_good = load_main_library(good, featurizer=featurizer, rand=rand_array)
    seed_global(7)
    from_mixed, dropped = drop_unfeaturizable(
        load_main_library(mixed, featurizer=featurizer, rand=rand_array), libname="mixed"
    )

    assert [item["id"] for item in dropped] == ["C"]
    kept_values = {c["ID"]: c["Docking"] for c in from_mixed}
    all_values = {c["ID"]: c["Docking"] for c in from_good}
    for compound_id, value in kept_values.items():
        assert value == all_values[compound_id], f"{compound_id} の初期値がずれた"


# --------------------------------------------------------------------------
# [17] 初期化合物リストは1サイクル目に全件計算する
# --------------------------------------------------------------------------
def test_initial_library_is_fully_docked_in_the_first_cycle(tmp_path: Path) -> None:
    """**`--initial-libpath` の化合物は初回に必ず全件計算する。**

    レビューで報告された条件: 主リスト12件・初期8件・`--sample-num 2`。
    以前は 3.3.3 の選択式に任せていたため、初期化合物が5件しか入らなかった。
    主リストの予測が初期リストの `-3.0` より低いと、確信度順の枠を主リストが
    取ってしまう（ここではそれを再現するため、主リストの予測を -9.0 にする）。

    オーナーの決定により「初回に必ず全件」を契約とし、初期リストは選択式を
    通さずに無条件で含める。選択式そのものは変えない。
    """
    import numpy as np

    from ankyra.al import rng
    from ankyra.al.compound import make_compound
    from ankyra.al.loop import ALState, Deps, run_cycle
    from fakes import allow_all, fake_dock, fake_surrogate_factory

    def compound(name: str, value: float, libname: str) -> Any:
        return make_compound(
            compound_id=name,
            smiles="CCO",
            fingerprint=np.zeros(8, dtype=np.float32),
            docking=value,
            predict=value,
            confidence=value,
            libname=libname,
        )

    # 初期リストは 3.3.1 のとおり3つの値すべてが -3.0、主リストはそれより低い予測
    initial = [compound(f"I{index:02d}", -3.0, "initial") for index in range(8)]
    main = [compound(f"M{index:02d}", -9.0, "main") for index in range(12)]

    state = ALState(undocked=[*initial, *main], n_initial_library=len(initial))
    deps = Deps(dock=fake_dock, surrogate_factory=fake_surrogate_factory, error_filter=allow_all)
    rng.seed(2)
    report = run_cycle(
        state,
        deps,
        cycle=1,
        sample_num=2,
        min_score_cutoff=-20.0,
        max_score_cutoff=0.0,
        resultpath=str(tmp_path),
    )

    chosen = [c["ID"] for c in report.partition.library]
    initial_ids = [c["ID"] for c in initial]
    assert [c for c in chosen if c.startswith("I")] == initial_ids, (
        f"初期化合物が全件入っていない: {chosen}"
    )
    assert len(chosen) == len(initial) + 2, f"件数が 初期8 + sample_num 2 でない: {chosen}"
    # 初期リストは選択結果の前に並ぶ（計算の順序を決める）
    assert chosen[: len(initial)] == initial_ids


def test_second_cycle_uses_only_sample_num(tmp_path: Path) -> None:
    """2サイクル目以降は `--sample-num` 件だけで、初期リストの扱いは特別でない。"""
    import numpy as np

    from ankyra.al import rng
    from ankyra.al.compound import make_compound
    from ankyra.al.loop import ALState, Deps, run_cycle
    from fakes import allow_all, fake_dock, fake_surrogate_factory

    compounds = [
        make_compound(
            compound_id=f"M{index:02d}",
            smiles="CCO",
            fingerprint=np.zeros(8, dtype=np.float32),
            docking=-5.0,
            predict=-5.0 - index * 0.1,
            confidence=0.1,
            libname="main",
        )
        for index in range(10)
    ]
    state = ALState(undocked=compounds, n_initial_library=8, cycle=1)
    deps = Deps(dock=fake_dock, surrogate_factory=fake_surrogate_factory, error_filter=allow_all)
    rng.seed(2)
    report = run_cycle(
        state,
        deps,
        cycle=2,
        sample_num=3,
        min_score_cutoff=-20.0,
        max_score_cutoff=0.0,
        resultpath=str(tmp_path),
    )
    assert len(report.partition.library) == 3, "2サイクル目は sample_num 件だけ"


# --------------------------------------------------------------------------
# [15] 完了単位で永続化する
# --------------------------------------------------------------------------
def test_docking_results_persist_per_compound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1サイクル目の途中で中断し、完了分の前処理と計算を再実行しない。"""
    from ankyra.engines import vina
    from ankyra.engines.base import DockOutcome
    from ankyra.prep import ligand
    from ankyra.schemas import AlResult

    library = write_library(tmp_path / "lib.csv", [("A", "CCO"), ("B", "CCC"), ("C", "CCN")])
    outdir = tmp_path / "out"
    argv = al_argv(library, outdir, sample_num="2", max_iter="1", workers="1")
    argv[argv.index("--pdb") + 1] = str(FIXTURES / "receptor.prepared.pdbqt")
    calls: list[str] = []
    prepared: list[str] = []
    prepare = ligand.prepare_one

    def counted(cid: str, *args: Any, **kwargs: Any) -> Any:
        prepared.append(cid)
        return prepare(cid, *args, **kwargs)

    def interrupted(cid: str, *args: Any, **kwargs: Any) -> DockOutcome:
        calls.append(cid)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return DockOutcome(cid, -2.5)

    monkeypatch.setattr(ligand, "prepare_one", counted)
    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", interrupted)
    code, _ = run(argv)
    assert code == ExitCode.FAILURE
    assert prepared == calls
    progress = outdir / "docking_progress.jsonl"
    assert len(progress.read_text().splitlines()) == 1
    assert json.loads((outdir / "al_state.json").read_text())["cycle"] == 0
    code, stdout = run([*argv, "--resume"])
    assert code == ExitCode.OK
    result = AlResult.model_validate_json(stdout)
    assert result.resumed_from_cycle == 0 and result.n_scored == 2
    assert len(progress.read_text().splitlines()) == 2
    assert len(calls) == 3 and calls[0] != calls[1] and calls[1] == calls[2]
    assert prepared == calls

    # 新規実行は同じ設定でも履歴を使わない。設定を変えた実行でも旧行を残さない。
    for extra in ([], ["--seed", "2"]):
        before = len(calls)
        assert run([*argv, *extra, "--force"])[0] == ExitCode.OK
        assert len(calls) == before + 2
        assert len(progress.read_text().splitlines()) == 2
        assert run([*argv, *extra, "--resume"])[0] == ExitCode.OK
        assert len(calls) == before + 2


def test_docking_history_is_refused_when_the_receptor_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """履歴はスコアに効く設定込みで照合する。受容体が変われば使い回さない。"""
    from ankyra.io.results import ProgressStamp, settings_fingerprint

    first = settings_fingerprint({"engine": "vina", "receptor": "aaa", "n_repeat": 1})
    second = settings_fingerprint({"engine": "vina", "receptor": "bbb", "n_repeat": 1})
    assert first != second, "受容体の内容が違えば指紋も違う"

    stamp = ProgressStamp(smiles_by_id={"A": "CCO"}, settings=first)
    assert stamp.of("A")["settings"] == first
    assert (
        stamp.of("A")["compound"]
        != ProgressStamp(smiles_by_id={"A": "CCC"}, settings=first).of("A")["compound"]
    ), "SMILES が違えば指紋も違う"


@pytest.mark.skipif(shutil.which("unidock2") is None, reason="unidock2 が無い")
def test_template_filtering_matches_between_dock_and_al(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**同じテンプレートと同じ化合物で、`dock` と `al` の計算対象が一致する。**

    `al` に参照 SDF の検証と共通骨格による除外が無かったため、`dock` が
    `no_common_core` として落とす化合物を `al` はエンジンまで渡し、
    その結果で学習していた（同じ入力なのに計算条件が違っていた）。

    エンジンを呼ばずに確かめるため、ドッキング関数は差し替える。
    """
    monkeypatch.chdir(tmp_path)
    library = write_library(tmp_path / "lib.csv", [("A", "CCO")])
    reference = FIXTURES / "reference.sdf"

    import ankyra.al.commands as commands

    reached: list[str] = []
    real_builder = commands.build_dock_function

    def spying_builder(**kwargs: Any) -> Any:
        inner = real_builder(**kwargs)

        def dock(compounds: Any) -> dict[str, float]:
            reached.extend(str(item["ID"]) for item in compounds)
            scores: dict[str, float] = inner(compounds)
            return scores

        return dock

    monkeypatch.setattr(commands, "build_dock_function", spying_builder)
    code, stdout = run(
        [
            *al_argv(library, tmp_path / "out", sample_num="1", max_iter="1"),
            "--sf-name",
            "unidock2",
            "--template-sdf",
            str(reference),
        ]
    )
    payload = json.loads(stdout)
    reasons = {item["reason"] for item in payload["failed"]}
    assert "no_common_core" in reasons, (
        f"共通骨格で落とすべき化合物が落ちていない: {payload['failed']}"
    )
    assert code == ExitCode.PARTIAL
    assert payload["n_scored"] == 0


@pytest.mark.slow
@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_al_reports_whether_the_engine_seed_is_automatic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**`al` の出力からも自動シードかどうかが分かる。**

    Vina は `--seed` 省略と `--seed 0` のどちらでも自動シードを使うので、
    その実行は再現しない。`dock` は `engine_settings.seed_is_auto` で出していたが、
    `al` の標準出力には区分が無く、機械から判別できなかった。
    """
    monkeypatch.chdir(tmp_path)
    library = write_library(tmp_path / "lib.csv", [("A", "CCO"), ("B", "CCC")])

    def seed_state(*extra: str) -> tuple[int | None, bool]:
        outdir = tmp_path / f"out{len(extra)}{''.join(extra)}"
        code, stdout = run(
            [
                *al_argv(library, outdir, sample_num="1", max_iter="1", n_repeat="1"),
                *extra,
            ]
        )
        assert code in (ExitCode.OK, ExitCode.PARTIAL), stdout
        settings = json.loads(stdout)["engine_settings"]
        assert settings is not None, "エンジン設定が出ていない"
        return settings["seed"], settings["seed_is_auto"]

    assert seed_state("--seed", "17") == (17, False), "0 以外は自動シードではない"
    assert seed_state("--seed", "0") == (0, True), "0 は自動シード"
    assert seed_state() == (None, True), "省略も自動シード"


def test_al_result_schema_declares_engine_settings() -> None:
    """**`al_result` スキーマから `engine_settings` を検証できる。**

    `al --json` は常にこの鍵を出す（計算したならオブジェクト、1件も計算して
    いなければ `null`）と `docs/cli.md` で約束しているのに、スキーマの
    `properties` と `required` の両方から抜けていた。スキーマから生成した
    クライアントが鍵の欠落や型違いを検知できなかった。
    """
    from pydantic import ValidationError

    from ankyra.config import get_schema
    from ankyra.schemas import AlResult

    schema = get_schema("al_result")
    assert "engine_settings" in schema["properties"]
    assert "engine_settings" in schema["required"], "常に出る鍵なので必須にする"

    base: dict[str, Any] = {
        "engine": "vina",
        "engine_settings": {"engine": "vina", "seed_is_auto": False},
        "n_cycles": 1,
        "failure_rate_exceeded": False,
        "stopped_cycle": None,
        "n_unprocessed": 0,
        "n_docked": 1,
        "n_scored": 1,
        "n_failed": 0,
        "failed": [],
        "n_undocked": 0,
        "n_initial_library": 0,
        "n_restart": 0,
        "resumed_from_cycle": None,
        "cycles": [],
    }
    assert AlResult.model_validate(base).engine_settings is not None
    # 1件も計算しなければ null（これは正しい出力）
    assert AlResult.model_validate({**base, "engine_settings": None}).engine_settings is None
    # 鍵の欠落と型違いは検知できる
    with pytest.raises(ValidationError):
        AlResult.model_validate({k: v for k, v in base.items() if k != "engine_settings"})
    with pytest.raises(ValidationError):
        AlResult.model_validate({**base, "engine_settings": "もじれつ"})


def test_engine_is_not_started_when_every_compound_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**渡す化合物が無ければエンジンを立てない。**

    前処理や共通骨格で全件落ちると、計算する化合物が無いのにエンジンを作って
    `engine_settings` に GPU 番号や投入件数が入っていた。実際には一度も
    計算していないのに「GPU を使った」ように見えるので、呼び出し側が
    判別できなかった。
    """
    monkeypatch.chdir(tmp_path)
    # 禁止元素だけのリスト（前処理で全件落ちる）
    library = write_library(tmp_path / "lib.csv", [("A", "[Zn+2]")])
    argv = al_argv(library, tmp_path / "out", sample_num="1", max_iter="1")
    argv[argv.index("--pdb") + 1] = str(FIXTURES / "receptor.prepared.pdbqt")
    code, stdout = run(argv)
    payload = json.loads(stdout)
    assert code == ExitCode.PARTIAL
    assert payload["n_scored"] == 0
    assert payload["engine_settings"] is None, (
        f"エンジンを使っていないのに設定が入っている: {payload['engine_settings']}"
    )


def test_resume_rejects_absent_or_incompatible_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = write_library(tmp_path / "lib.csv", [("A", "[Zn+2]")])
    out = tmp_path / "out"
    argv = al_argv(lib, out, max_iter="1")
    argv[argv.index("--pdb") + 1] = str(FIXTURES / "receptor.prepared.pdbqt")

    def refused(code: str, *extra: str) -> None:
        capsys.readouterr()
        assert run([*argv, "--resume", *extra])[0] == ExitCode.USAGE
        assert json.loads(capsys.readouterr().err.splitlines()[-1])["code"] == code

    refused("resume_state_missing")
    assert not out.exists()
    assert run(argv)[0] == ExitCode.PARTIAL
    state_path = out / "al_state.json"
    original = state_path.read_bytes()
    for args in (
        ["--is-dump"],
        ["--min-core-atoms", "8"],
        ["--num-modes", "2"],
        ["--n-repeat", "7"],
    ):
        refused("resume_config_mismatch", *args)
        assert state_path.read_bytes() == original
    state_path.write_text('{"format":1}')
    refused("resume_config_mismatch")
    state_path.unlink()
    refused("resume_state_missing")


def test_dry_run_skips_features_and_rng_and_checks_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.al import commands, rng
    from ankyra.al.library import Featurizer

    lib = write_library(tmp_path / "lib.csv", [("A", "CCO")])
    out = tmp_path / "out"
    argv = [*al_argv(lib, out, seed="32"), "--dry-run"]
    before = rng.state_fingerprint()
    monkeypatch.setattr(Featurizer, "__call__", lambda *a: pytest.fail("dry-runでFPを計算"))
    monkeypatch.setattr(
        commands, "build_dock_function", lambda **kw: pytest.fail("dry-runでエンジンを作成")
    )
    code, stdout = run(argv)
    assert code == ExitCode.OK
    assert json.loads(stdout)["n_first_cycle"] == 1
    code, stdout = run([*argv, "--sf-name", "unidock2", "--n-repeat", "16"])
    assert code == 0
    plan = json.loads(stdout)
    assert plan["settings"]["exhaustiveness"] == plan["settings"]["n_repeat"] == 16
    assert plan["estimated_seconds"] is None
    assert rng.state_fingerprint() == before and not out.exists()
    no_box = argv.copy()
    index = no_box.index("--boxfile")
    del no_box[index : index + 2]
    assert run(no_box)[0] == ExitCode.USAGE
    assert (
        run([*argv, "--sf-name", "unidock2", "--template-sdf", str(tmp_path / "missing.sdf")])[0]
        == ExitCode.USAGE
    )
    assert not out.exists()


def test_initial_restart_deduplication_and_conversion_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.engines import vina
    from ankyra.engines.base import DockOutcome
    from ankyra.prep import ligand
    from ankyra.schemas import AlResult

    lib = write_library(tmp_path / "lib.csv", [("A", "CCO"), ("B", "CCC"), ("C", "CCN")])
    initial = write_library(tmp_path / "initial.csv", [("A", "CCO"), ("B", "CCC")])
    restart = tmp_path / "restart.csv"
    restart.write_text("ID,SMILES,Docking\nA,CCO,-1.2\n")
    out = tmp_path / "out"
    argv = al_argv(
        lib,
        out,
        sample_num="1",
        max_iter="1",
        initial_libpath=str(initial),
        restart_path=str(restart),
        workers="1",
        seed="15",
    )
    argv[argv.index("--pdb") + 1] = str(FIXTURES / "receptor.prepared.pdbqt")
    prepared: list[str] = []
    calls: list[str] = []
    prepare = ligand.prepare_one

    def counted(cid: str, *args: Any, **kwargs: Any) -> Any:
        prepared.append(cid)
        return prepare(cid, *args, **kwargs)

    def convert(item: ligand.PreparedLigand) -> str:
        if item.id == "C":
            raise ValueError("test conversion")
        return "fake"

    def dock(cid: str, *args: Any, **kwargs: Any) -> DockOutcome:
        calls.append(cid)
        return DockOutcome(cid, -2.0)

    monkeypatch.setattr(ligand, "prepare_one", counted)
    monkeypatch.setattr(ligand, "to_pdbqt", convert)
    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", dock)
    code, stdout = run([*argv, "--dry-run"])
    assert code == 0 and json.loads(stdout)["n_targets"] == 2
    for extra in ([], ["--resume"]):
        code, stdout = run([*argv, *extra])
        assert code == ExitCode.PARTIAL
        result = AlResult.model_validate(json.loads(stdout))
        assert result.n_restart == result.n_initial_library == result.n_failed == 1
        assert result.n_scored == 2 and result.n_docked == 3
        assert result.failed[0].id == "C" and result.failed[0].reason == "pdbqt_failed"
        with (out / "docked_library_iter_1.csv").open() as handle:
            assert [r["ID"] for r in csv.DictReader(handle)] == ["A", "B", "C"]
    assert calls == ["B"]
    assert sorted(prepared) == ["B", "C"]
    from ankyra.al import rng

    rng.seed(111)
    before = rng.state_fingerprint()
    mtimes = {p: p.stat().st_mtime_ns for p in out.iterdir()}
    code, stdout = run([*argv, "--resume", "--dry-run"])
    assert code == 0 and json.loads(stdout)["n_targets"] == 0
    assert json.loads(stdout)["planned_commands"] == []
    assert rng.state_fingerprint() == before
    assert mtimes == {p: p.stat().st_mtime_ns for p in out.iterdir()}


def test_gpu_options_and_mapping_follow_id_across_cycles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ankyra import doctor
    from ankyra.engines import commands
    from ankyra.engines.base import DockOutcome, DockRequest
    from ankyra.prep import receptor

    lib = write_library(tmp_path / "lib.csv", [("A", "[Zn+2]"), ("B", "CCC"), ("C", "CCN")])
    out = tmp_path / "out"
    mapping = tmp_path / "mapping.json"
    mapping.write_text('[null, {"B":1}, {"C":2}]')
    cache = tmp_path / "cache"
    argv = [
        *al_argv(
            lib,
            out,
            sample_num="1",
            max_iter="3",
            seed="15",
            num_modes="4",
            gpus="0,1",
            batch_size="6",
            max_batch_size="10",
            vram_fraction="0.75",
            core_atom_mapping=str(mapping),
            cache_dir=str(cache),
        ),
        "--sf-name",
        "unidock2",
        "--no-cache",
    ]
    requested: list[dict[str, Any]] = []
    called: list[str] = []

    def prepare(pdb: str, **kwargs: Any) -> Any:
        assert kwargs["cache"] is None
        assert kwargs["private_outdir"] == out / commands.PRIVATE_WORK_DIRNAME
        return receptor.PreparedReceptor(
            path=RECEPTOR, format="dms", source=RECEPTOR, tool="fake", from_cache=False
        )

    class FakeGPU:
        def dock(self, request: DockRequest, *, on_progress: Any) -> list[DockOutcome]:
            cid = request.compounds[0][0]
            assert request.heavy_atoms_by_id == {cid: 3}
            called.append(cid)
            result = DockOutcome(cid, -1.0)
            on_progress(result)
            return [result]

        def describe(self) -> dict[str, Any]:
            return {
                "gpus": [len(called) - 1],
                "initial_batch_size": len(called),
                "initial_batch_sizes": {str(len(called) - 1): len(called)},
            }

    def build(engine: str, **kwargs: Any) -> FakeGPU:
        assert engine == "unidock2"
        requested.append(kwargs)
        return FakeGPU()

    monkeypatch.setattr(receptor, "prepare_receptor", prepare)
    monkeypatch.setattr(commands, "_build_engine", build)
    monkeypatch.setattr(doctor, "collect_gpus", lambda: ([], None, None))
    code, stdout = run(argv)
    assert code == ExitCode.PARTIAL
    assert sorted(called) == ["B", "C"]
    engine_settings = json.loads(stdout)["engine_settings"]
    assert engine_settings["gpus"] == [0, 1]
    assert engine_settings["initial_batch_size"] == 1
    assert engine_settings["initial_batch_sizes"] == {"0": 1, "1": 2}
    expected = dict(
        exhaustiveness=512,
        num_modes=4,
        gpus="0,1",
        batch_size=6,
        max_batch_size=10,
        vram_fraction=0.75,
        cache_dir=str(cache),
        use_cache=False,
        resolved_mapping={"B": {"B": 1}, "C": {"C": 2}},
    )
    assert all({key: got[key] for key in expected} == expected for got in requested)
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["settings"]["n_repeat"] == 512 and manifest["gpus"] == [
        {"index": 0},
        {"index": 1},
    ]
    assert not cache.exists()


def test_al_vina_options_and_poses_are_saved_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.engines import commands, vina
    from ankyra.engines.base import DockOutcome
    from ankyra.io.results import load_progress
    from ankyra.prep import receptor

    lib = write_library(tmp_path / "lib.csv", [("A", "CCO")])
    out = tmp_path / "out"
    cache = tmp_path / "cache"
    argv = [
        *al_argv(
            lib,
            out,
            workers="1",
            cpu_per_worker="2",
            num_modes="4",
            max_iter="1",
            seed="15",
            cache_dir=str(cache),
        ),
        "--is-dump",
    ]
    argv[argv.index("--pdb") + 1] = str(FIXTURES / "receptor.prepared.pdbqt")
    copied: list[str] = []
    keep = commands.PoseStore.keep
    prepare = receptor.prepare_receptor

    def checked_prepare(pdb: str, **kwargs: Any) -> Any:
        assert kwargs["cache"].root == cache / "receptor"
        return prepare(pdb, **kwargs)

    def counted(store: commands.PoseStore, outcome: DockOutcome) -> DockOutcome:
        copied.append(outcome.compound_id)
        return keep(store, outcome)

    def dock(cid: str, *args: Any, **kwargs: Any) -> DockOutcome:
        poses = Path(kwargs["outdir"])
        poses.mkdir(parents=True, exist_ok=True)
        pose = poses / f"{cid}.pdbqt"
        pose.write_text("test pose")
        return DockOutcome(cid, -2.0, pose_path=str(pose))

    monkeypatch.setattr(commands.PoseStore, "keep", counted)
    monkeypatch.setattr(receptor, "prepare_receptor", checked_prepare)
    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", dock)
    code, stdout = run(argv)
    assert code == 0
    settings = json.loads(stdout)["engine_settings"]
    assert settings["exhaustiveness"] == 8 and settings["num_modes"] == 4
    assert settings["cpu_per_worker"] == 2 and settings["workers"] == 1
    assert copied == ["A"]
    pose = load_progress(out / "docking_progress.jsonl")["A"].pose_path
    assert pose and Path(pose).read_text() == "test pose"
