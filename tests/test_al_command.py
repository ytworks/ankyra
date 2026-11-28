"""``ankyra al`` の引数名と通し実行のテスト（PLAN.md 3.2・段階7）。"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest

from ankyra.al.arguments import AL_ARGUMENTS, AL_DEFAULTS, resolve_al_values
from ankyra.cli import build_parser, main
from ankyra.errors import ExitCode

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


def library(tmp_path: Path, n: int, *, name: str = "lib.csv") -> Path:
    smiles = ["CCO", "CCCO", "CCCCO", "c1ccccc1", "CC(=O)O", "CCN", "CCCC", "CCOC"]
    path = tmp_path / name
    rows = "\n".join(f"L{i:03d},{smiles[i % len(smiles)]}" for i in range(n))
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
    for missing in ("--libpath", "--pdb"):
        argv = ["al", "--libpath", "x.csv", "--pdb", "r.pdb"]
        index = argv.index(missing)
        del argv[index : index + 2]
        with pytest.raises(SystemExit) as caught:
            run(argv)
        assert caught.value.code == ExitCode.USAGE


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
    assert payload["n_targets"] == 23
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
def test_real_run_is_reproducible_with_a_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--seed`` を指定すると、実物の経路でも選択と出力が再現すること。

    実測により、3.3.6 の学習経路は numpy の乱数を消費せず、``optuna_seed`` を
    渡すので探索も決定的になる（docs/model.md §3.2）。
    """
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    lib = library(tmp_path, 24)
    outputs = []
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
        outputs.append(outdir)

    for name in ("docked_library_iter_2.csv", "chart_2.csv", "model_result_2.txt"):
        first = (outputs[0] / name).read_text(encoding="utf-8")
        second = (outputs[1] / name).read_text(encoding="utf-8")
        assert first == second, f"{name} が再現していない"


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
    # それでも出力は揃う
    assert (outdir / "docked_library_iter_1.csv").is_file()
    assert (outdir / "model_result_1.txt").is_file()
