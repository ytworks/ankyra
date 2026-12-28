"""``ankyra al`` の引数名と通し実行のテスト（PLAN.md 3.2・段階7）。"""

from __future__ import annotations

import csv
import io
import json
import shutil
from pathlib import Path

import pytest

from ankyra.al.arguments import AL_ARGUMENTS, AL_DEFAULTS, resolve_al_values
from ankyra.al.library import read_groups
from ankyra.cli import build_parser, main
from ankyra.errors import ExitCode
from ankyra.schemas import AlResult

FIXTURES = Path(__file__).parent / "fixtures"
RECEPTOR = FIXTURES / "receptor.pdb"
BOXFILE = FIXTURES / "box.csv"

has_vina = shutil.which("vina") is not None
has_meeko = shutil.which("mk_prepare_receptor.py") is not None
can_dock = has_vina and has_meeko

#: PLAN.md 3.2 の表に書かれた引数名、そのまま。**この一覧を変えない。**
SPEC_ARGUMENT_NAMES = (
    "libpath",
    "center",
    "size",
    "boxfile",
    "pdb",
    "initial-libpath",
    "restart-path",
    "n-repeat",
    "sample-num",
    "max-iter",
    "eps",
    "max-score-cutoff",
    "min-score-cutoff",
    "debug",
    "degrees",
    "nbits",
    "resultpath",
    "sf-name",
    "idcol",
    "is-dump",
)


def run(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    code = main(argv, stdout=out)
    return code, out.getvalue()


#: 試験用の化合物。**全部違う分子にする。**
#:
#: 同じ分子を繰り返すと、同じ指紋に同じスコアが付くので予測モデルが**誤差0で
#: 完全に当てられる**。するとハイパーパラメータ探索の全試行が同点（rmse 0）になり、
#: 同点のなかでどれが選ばれるかが実行ごとに揺れて、予測値の下位数桁が変わる。
#: これで再現性のテストが時々落ちていた（10回に1回程度）。
#: 現実の化合物リストでスコアが完全に一致することは無いので、試験データも
#: そう作る（`docs/model.md` §3.8 に測定を残した）。
TEST_SMILES = (
    "CCO",
    "CCCO",
    "CCCCO",
    "CCCCCO",
    "CCCCCCO",
    "CCN",
    "CCCN",
    "CCCCN",
    "CCCCCN",
    "CCCC",
    "CCCCCC",
    "CCOC",
    "CCCOC",
    "CCCCOC",
    "CCOCC",
    "CC(C)O",
    "CC(C)CO",
    "CCC(C)O",
    "CC(C)(C)O",
    "CC(C)N",
    "CC(=O)O",
    "CCC(=O)O",
    "CC(=O)N",
    "CC(=O)OC",
    "CCSC",
    "CCCSC",
    "c1ccccc1",
    "c1ccncc1",
    "c1ccc(O)cc1",
    "c1ccc(N)cc1",
    "c1ccc(C)cc1",
    "c1ccc(Cl)cc1",
)


def library(tmp_path: Path, n: int, *, name: str = "lib.csv") -> Path:
    if n > len(TEST_SMILES):
        raise AssertionError(
            f"{n} 件は用意した分子（{len(TEST_SMILES)} 種）より多い。"
            "同じ分子を繰り返すと探索が同点になって再現性が揺れる"
        )
    assert len(set(TEST_SMILES)) == len(TEST_SMILES), "同じ分子が重複している"
    smiles = list(TEST_SMILES)
    path = tmp_path / name
    rows = "\n".join(f"L{i:03d},{smiles[i]}" for i in range(n))
    path.write_text(f"ID,SMILES\n{rows}\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# 引数名（3.2）。**最も重要な検査の1つ。**
# --------------------------------------------------------------------------
def test_argument_table_matches_the_specification() -> None:
    """表に並んだ名前が仕様の表と完全に一致すること。順序も含めて。"""
    assert tuple(argument.name for argument in AL_ARGUMENTS) == SPEC_ARGUMENT_NAMES


def test_every_specified_argument_is_on_the_command_line() -> None:
    """仕様の表のどの名前も、実際に CLI が受け付けること。

    内部構造を覗くのではなく、**実際に解釈させて**確かめる。
    """
    parser = build_parser()
    flags_without_value = {"debug", "is-dump"}
    for name in SPEC_ARGUMENT_NAMES:
        argv = ["al", "--libpath", "x.csv", "--pdb", "r.pdb", f"--{name}"]
        if name not in flags_without_value:
            argv.append("3" if name not in ("center", "size") else "1")
            if name in ("center", "size"):
                argv += ["2", "3"]
        args = parser.parse_args(argv)
        assert getattr(args, name.replace("-", "_")) is not None, f"--{name} が効いていない"


def test_both_snake_and_kebab_case_are_accepted() -> None:
    """スネークケースとケバブケースの両方を受け付ける（PLAN.md 3.2）。"""
    parser = build_parser()
    for name in SPEC_ARGUMENT_NAMES:
        if "-" not in name:
            continue
        snake = name.replace("-", "_")
        for flag in (f"--{name}", f"--{snake}"):
            args = parser.parse_args(
                ["al", "--libpath", "x.csv", "--pdb", "r.pdb", flag]
                + ([] if name in ("debug", "is-dump") else ["1"])
            )
            assert getattr(args, snake) is not None, flag


def test_eps_is_accepted_but_ignored() -> None:
    """``--eps`` は廃止済み。受け付けるが無視する（PLAN.md 3.2）。"""
    parser = build_parser()
    args = parser.parse_args(["al", "--libpath", "x.csv", "--pdb", "r.pdb", "--eps", "0.5"])
    assert args.eps == 0.5, "引数としては受け付ける"
    values = resolve_al_values(args)
    assert "eps" not in values, "解決後の設定には残らない（無視する）"


def test_eps_is_marked_ignored_in_the_table() -> None:
    eps = next(a for a in AL_ARGUMENTS if a.name == "eps")
    assert eps.ignored is True
    assert "廃止" in eps.help


def test_defaults_are_filled_in() -> None:
    parser = build_parser()
    args = parser.parse_args(["al", "--libpath", "x.csv", "--pdb", "r.pdb"])
    values = resolve_al_values(args)
    assert values["sample_num"] == AL_DEFAULTS["sample_num"]
    assert values["degrees"] == 2
    assert values["nbits"] == 2048
    assert values["idcol"] == "ID"
    assert values["sf_name"] == "vina"
    assert values["restart_path"] == "Skip"


def test_libpath_and_pdb_are_required() -> None:
    """必須の項目が無ければ終了コード2。

    **検査は設定ファイルの合成より後**に行うので、argparse の `required=True`
    （`SystemExit` を投げる）ではなく本ツールのエラーとして出る。
    必須項目を `--config` のファイルだけに書けるようにするためにこうしている。
    """
    for missing in ("--libpath", "--pdb"):
        argv = ["al", "--libpath", "x.csv", "--pdb", "r.pdb"]
        index = argv.index(missing)
        del argv[index : index + 2]
        code, _ = run(argv)
        assert code == ExitCode.USAGE, f"{missing} が無いのに終了コードが {code}"


# --------------------------------------------------------------------------
# エンジン名（3.2）
# --------------------------------------------------------------------------
@pytest.mark.parametrize("retired", ["qvina", "smina", "gnina"])
def test_retired_engines_are_rejected(
    tmp_path: Path, retired: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = run(
        [
            "al",
            "--libpath",
            str(library(tmp_path, 4)),
            "--pdb",
            str(RECEPTOR),
            "--boxfile",
            str(BOXFILE),
            "--sf-name",
            retired,
            "--resultpath",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    assert code == ExitCode.USAGE
    error = json.loads(capsys.readouterr().err.strip())
    assert error["code"] == "retired_engine"


def test_unidock_is_an_alias(tmp_path: Path) -> None:
    _, stdout = run(
        [
            "al",
            "--libpath",
            str(library(tmp_path, 4)),
            "--pdb",
            str(RECEPTOR),
            "--boxfile",
            str(BOXFILE),
            "--sf-name",
            "unidock",
            "--resultpath",
            str(tmp_path / "out"),
            "--dry-run",
            "--json",
        ]
    )
    assert json.loads(stdout)["settings"]["engine"] == "unidock2"


# --------------------------------------------------------------------------
# dry-run
# --------------------------------------------------------------------------
def test_dry_run_reports_the_first_cycle_count(tmp_path: Path) -> None:
    """1サイクル目は ``sample_num + 初期化合物リストの件数``（PLAN.md 3.3.3）。"""
    main_lib = library(tmp_path, 20)
    initial = library(tmp_path, 3, name="initial.csv")
    _, stdout = run(
        [
            "al",
            "--libpath",
            str(main_lib),
            "--initial-libpath",
            str(initial),
            "--pdb",
            str(RECEPTOR),
            "--boxfile",
            str(BOXFILE),
            "--sample-num",
            "5",
            "--resultpath",
            str(tmp_path / "out"),
            "--dry-run",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert payload["n_initial_library"] == 3
    # 初期3件は主 CSV と重複しているので、初回枠にだけ含める。
    assert payload["n_targets"] == 20
    assert payload["n_first_cycle"] == 8


def test_cutoff_order_is_validated(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run(
        [
            "al",
            "--libpath",
            str(library(tmp_path, 4)),
            "--pdb",
            str(RECEPTOR),
            "--boxfile",
            str(BOXFILE),
            "--min-score-cutoff",
            "0.0",
            "--max-score-cutoff",
            "-20.0",
            "--resultpath",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    assert code == ExitCode.USAGE
    error = json.loads(capsys.readouterr().err.strip())
    assert error["code"] == "invalid_argument"
    assert "cutoff" in error["message"]


def test_restart_path_skip_is_honoured(tmp_path: Path) -> None:
    _, stdout = run(
        [
            "al",
            "--libpath",
            str(library(tmp_path, 6)),
            "--pdb",
            str(RECEPTOR),
            "--boxfile",
            str(BOXFILE),
            "--restart-path",
            "Skip",
            "--resultpath",
            str(tmp_path / "out"),
            "--dry-run",
            "--json",
        ]
    )
    assert json.loads(stdout)["n_restart"] == 0


def test_restart_path_loads_docked_compounds(tmp_path: Path) -> None:
    restart = tmp_path / "restart.csv"
    restart.write_text(
        "ID,SMILES,Docking,Libname\nR1,CCO,-8.5,old\nR2,CCCO,-7.2,old\n", encoding="utf-8"
    )
    _, stdout = run(
        [
            "al",
            "--libpath",
            str(library(tmp_path, 6)),
            "--pdb",
            str(RECEPTOR),
            "--boxfile",
            str(BOXFILE),
            "--restart-path",
            str(restart),
            "--resultpath",
            str(tmp_path / "out"),
            "--dry-run",
            "--json",
        ]
    )
    assert json.loads(stdout)["n_restart"] == 2


def test_mapping_accepts_ids_unique_to_restart_without_changing_row_order(tmp_path: Path) -> None:
    main_csv = tmp_path / "main.csv"
    main_csv.write_text("ID,SMILES\nB,CCO\nA,CCN\n")
    initial = tmp_path / "initial.csv"
    initial.write_text("ID,SMILES\nA,CCN\nI,CCC\n")
    restart = tmp_path / "restart.csv"
    restart.write_text("ID,SMILES,Docking\nR,CO,-5\nB,CCO,-7\nI,CCC,-6\n")
    groups = read_groups(str(main_csv), str(initial), str(restart), idcol="ID")
    assert groups.mapping_ids(by_id=True) == ["B", "A", "I", "R"]
    assert groups.mapping_ids(by_id=False) == ["B", "A"]

    mapping = tmp_path / "mapping.json"
    mapping.write_text('{"R":{"0":1}}')
    argv = [
        "al",
        "--libpath",
        str(main_csv),
        "--initial-libpath",
        str(initial),
        "--restart-path",
        str(restart),
        "--sf-name",
        "unidock2",
        "--core-atom-mapping",
        str(mapping),
        "--template-sdf",
        str(FIXTURES / "reference.sdf"),
        "--pdb",
        str(RECEPTOR),
        "--boxfile",
        str(BOXFILE),
        "--resultpath",
        str(tmp_path / "out"),
        "--dry-run",
        "--json",
    ]
    code, stdout = run(argv)
    assert code == ExitCode.OK
    payload = json.loads(stdout)
    assert payload["n_restart"] == 3 and payload["n_targets"] == 1
    mapping.write_text('{"unknown":{"0":1}}')
    assert run(argv)[0] == ExitCode.USAGE


def test_empty_training_set_reports_reason_without_model(tmp_path: Path) -> None:
    lib = tmp_path / "empty-training.csv"
    lib.write_text("ID,SMILES\nA,[Zn+2]\n")
    out = tmp_path / "out"
    model = out / "lgbm_model_1.pkl"
    argv = [
        "al",
        "--libpath",
        str(lib),
        "--pdb",
        str(RECEPTOR),
        "--boxfile",
        str(BOXFILE),
        "--resultpath",
        str(out),
        "--json",
    ]
    for extra in ([], ["--force"]):
        if extra:
            model.write_bytes(b"stale")
        code, stdout = run([*argv, *extra])
        assert code == ExitCode.PARTIAL
        cycle = AlResult.model_validate(json.loads(stdout)).cycles[0]
        assert not cycle.trained and cycle.n_trained_on == 0
        assert "0 件" in cycle.training_failures[0]
        assert "model" not in cycle.outputs
        assert not model.exists()
        assert Path(cycle.outputs["model_result"]).is_file()


# --------------------------------------------------------------------------
# 通し実行（実際の Vina と実際の予測モデル）
# --------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_real_run_with_real_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """**実際の Vina と実際の Optuna LightGBM Tuner で通す。**

    ゴールデンテストは偽の部品で数値を固定するが、実物の経路が通ることは
    ここで確かめる（3.3.6 の方式が実際に動くこと）。
    """
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    outdir = tmp_path / "out"
    code, stdout = run(
        [
            "al",
            "--libpath",
            str(library(tmp_path, 24)),
            "--pdb",
            str(RECEPTOR),
            "--boxfile",
            str(BOXFILE),
            "--sample-num",
            "12",
            "--max-iter",
            "2",
            "--n-repeat",
            "1",
            "--nbits",
            "64",
            "--resultpath",
            str(outdir),
            "--seed",
            "42",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert code == ExitCode.OK, payload
    assert payload["n_cycles"] == 2
    assert payload["n_docked"] == 24
    assert all(cycle["trained"] for cycle in payload["cycles"]), (
        "実物のモデルが学習できていない: "
        + str([c["training_failures"] for c in payload["cycles"]])
    )

    # 3.3.8 の出力がすべて揃っていること
    produced = sorted(p.name for p in outdir.iterdir() if p.is_file())
    for name in (
        "activelearning.log",
        "chart_1.csv",
        "chart_2.csv",
        "docked_library_iter_1.csv",
        "docked_library_iter_2.csv",
        "lgbm_model_1.pkl",
        "lgbm_model_2.pkl",
        "model_result_1.txt",
        "model_result_2.txt",
        "predicted_list.csv",
    ):
        assert name in produced, f"{name} が無い（出力: {produced}）"

    # 実物のモデルも3つのリストとして保存される
    import pickle

    models = pickle.loads((outdir / "lgbm_model_2.pkl").read_bytes())
    assert isinstance(models, list)
    assert len(models) == 3
    # 実物は lightgbm.Booster である
    assert type(models[0]).__name__ == "Booster"


@pytest.mark.slow
@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_real_run_reproduces_the_docking_scores_but_not_the_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--seed`` を固定したとき、**何が再現して何が再現しないか**を固定する。

    当初はここで「出力がすべて一致する」ことを検査していたが、
    **実測で再現しないことが分かった**（`docs/model.md` §3.8）。
    Optuna の LightGBM Tuner が `optuna_seed` を固定しても決定的でないため、
    `Predict` と `Confidence` は実行ごとに変わりうる（20回中5回、最大
    0.073 kcal/mol）。入力と乱数状態が同一でも変わる。

    そこで検査するのは**保証できる範囲**に限る。

    - `ID` と `SMILES` の並びは一致する
    - `Docking` は一致する（Vina 側は決定的）
    - `Predict` と `Confidence` は一致を要求しない

    一致を要求しないことを「気づかなかったこと」にしないため、**差が出た場合は
    その大きさを記録して出す**（測定した範囲を超えて大きければ失敗させる）。
    """
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    lib = library(tmp_path, 24)
    rows_by_run = []
    for name in ("a", "b"):
        outdir = tmp_path / name
        run(
            [
                "al",
                "--libpath",
                str(lib),
                "--pdb",
                str(RECEPTOR),
                "--boxfile",
                str(BOXFILE),
                "--sample-num",
                "12",
                "--max-iter",
                "2",
                "--n-repeat",
                "1",
                "--nbits",
                "64",
                "--resultpath",
                str(outdir),
                "--seed",
                "7",
                "--json",
            ]
        )
        with (outdir / "docked_library_iter_2.csv").open(encoding="utf-8") as handle:
            rows_by_run.append(list(csv.DictReader(handle)))

    first, second = rows_by_run
    assert [r["ID"] for r in first] == [r["ID"] for r in second], "選ばれた化合物が違う"
    assert [r["SMILES"] for r in first] == [r["SMILES"] for r in second]
    assert [r["Docking"] for r in first] == [r["Docking"] for r in second], (
        "ドッキングのスコアは再現しなければならない"
    )

    # 予測値の差は許すが、測定した範囲（0.073）を大きく超えたら知らせる
    gaps = [
        abs(float(a["Predict"]) - float(b["Predict"])) for a, b in zip(first, second, strict=True)
    ]
    largest = max(gaps)
    assert largest < 1.0, (
        f"予測値の差が {largest:.4f} で、測定した範囲（最大 0.073）より桁違いに大きい。"
        "docs/model.md §3.8 の前提が変わった可能性がある"
    )


@pytest.mark.slow
@pytest.mark.skipif(not can_dock, reason="vina か Meeko が無い")
def test_training_failure_does_not_abort_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """学習が失敗しても能動学習全体を落とさない。

    計算済み化合物が少ないサイクルでは、LightGBM が
    ``Check failed: (num_data) > (0)`` で失敗することが実際にある
    （既定の ``min_data_in_leaf`` に対して行数が足りない）。
    そこで止めると、長時間の実行が1サイクル目で死ぬ。
    """
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    outdir = tmp_path / "out"
    code, stdout = run(
        [
            "al",
            "--libpath",
            str(library(tmp_path, 8)),
            "--pdb",
            str(RECEPTOR),
            "--boxfile",
            str(BOXFILE),
            "--sample-num",
            "4",
            "--max-iter",
            "2",
            "--n-repeat",
            "1",
            "--nbits",
            "64",
            "--resultpath",
            str(outdir),
            "--seed",
            "42",
            "--json",
        ]
    )
    payload = json.loads(stdout)
    assert code == ExitCode.OK, payload
    assert payload["n_cycles"] == 2, "学習が失敗してもサイクルは進む"
    # 1サイクル目は学習データが足りないので失敗し、理由が記録される
    first = payload["cycles"][0]
    assert first["trained"] is False
    assert first["training_failures"], "失敗の理由が記録されていない"
    assert "model" not in first["outputs"]
    assert not (outdir / "lgbm_model_1.pkl").exists()
    # 未学習でも計算結果と統計は出力する
    assert (outdir / "docked_library_iter_1.csv").is_file()
    assert (outdir / "model_result_1.txt").is_file()
