"""CLI の規約の単体テスト（PLAN.md 6.2、段階1の受け入れ条件）。

検査するもの:

- ``--json`` を付けたら標準出力は1個の JSON オブジェクトだけ
- 終了コードが固定されている
- エラーは標準エラー出力に1行の JSON で出る
- 省略形の引数を受け付けない
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pytest

from ankyra import PROGRAM_NAME, __version__
from ankyra.cli import build_parser, main
from ankyra.errors import ExitCode

FIXTURES = Path(__file__).parent / "fixtures"


def run_main(argv: list[str]) -> tuple[int, str]:
    """``main`` を呼んで、終了コードと標準出力を返す。"""
    out = io.StringIO()
    code = main(argv, stdout=out)
    return code, out.getvalue()


def run(argv: list[str]) -> tuple[int, str]:
    """CLI を走らせ、終了コードと標準出力を返す。"""
    out = io.StringIO()
    code = main(argv, stdout=out)
    return code, out.getvalue()


def parse_stderr_errors(text: str) -> list[dict[str, object]]:
    """標準エラー出力の各行が JSON であることを確かめつつ読む。"""
    return [json.loads(line) for line in text.strip().splitlines() if line.strip()]


# --------------------------------------------------------------------------
# 引数定義そのもの
# --------------------------------------------------------------------------
def test_version() -> None:
    with pytest.raises(SystemExit) as caught:
        run(["--version"])
    assert caught.value.code == 0


def test_no_subcommand_is_usage_error() -> None:
    code, stdout = run([])
    assert code == ExitCode.USAGE
    assert stdout == "", "結果が無いときに標準出力へ書かない"


def test_abbreviations_are_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    """機械が使うので曖昧さを残さない。``--js`` は ``--json`` の略として通さない。"""
    with pytest.raises(SystemExit) as caught:
        run(["doctor", "--js"])
    assert caught.value.code == ExitCode.USAGE
    errors = parse_stderr_errors(capsys.readouterr().err)
    assert len(errors) == 1, "エラーは1行のJSONで1件だけ"
    assert errors[0]["code"] == "invalid_argument"
    assert errors[0]["hint"]


def test_argparse_error_is_json(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        run(["doctor", "--nonexistent-flag"])
    assert caught.value.code == ExitCode.USAGE
    errors = parse_stderr_errors(capsys.readouterr().err)
    assert errors[0]["code"] == "invalid_argument"
    assert "message" in errors[0]


def test_snake_and_kebab_case_both_accepted() -> None:
    """スネークケースとケバブケースの両方を受け付ける（PLAN.md 3.2）。"""
    parser = build_parser()
    for flag in ("--log-format", "--log_format"):
        args = parser.parse_args(["doctor", flag, "json"])
        assert args.log_format == "json"


def test_defaults_are_none_so_config_merge_works() -> None:
    """既定値が None でないと「指定されていない」と区別できなくなる。"""
    args = build_parser().parse_args(["doctor"])
    assert args.json_output is None
    assert args.log_format is None
    assert args.seed is None
    assert args.config is None


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------
def test_doctor_json_is_exactly_one_object() -> None:
    code, stdout = run(["doctor", "--json"])
    payload = json.loads(stdout)  # 1個の JSON として解釈できる
    assert isinstance(payload, dict)
    assert payload["program"] == PROGRAM_NAME
    assert payload["version"] == __version__
    assert set(payload) >= {"ok", "capabilities", "checks", "gpus", "host"}
    assert code in (ExitCode.OK, ExitCode.ENVIRONMENT)


def test_doctor_json_has_no_decoration() -> None:
    """前後に装飾を出さない。JSON の前後に余計な文字が無いこと。"""
    _, stdout = run(["doctor", "--json"])
    assert stdout.startswith("{")
    assert stdout.rstrip().endswith("}")


def test_doctor_reports_every_required_subject() -> None:
    """PLAN.md 6.3 が挙げる検査項目がすべて出ること。"""
    _, stdout = run(["doctor", "--json"])
    names = {check["name"] for check in json.loads(stdout)["checks"]}
    assert names >= {
        "vina",
        "unidock2",
        "ud2",
        "meeko",
        "openbabel",
        "prepare_receptor",
        "rdkit",
        "lightgbm",
        "optuna",
        "gpu",
        "workdir",
    }


def test_doctor_missing_items_carry_a_hint() -> None:
    """不足しているものには導入コマンドを hint に出す。"""
    _, stdout = run(["doctor", "--json"])
    for check in json.loads(stdout)["checks"]:
        if check["status"] != "ok":
            assert check["hint"], f"{check['name']} に hint が無い"


def test_doctor_detects_installed_but_unimportable_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """版が取れるだけでは OK と報告しない。

    LightGBM の wheel は同梱していない OpenMP ランタイムにリンクしており、
    pip / uv は何も言わずに入れる。失敗するのは最初の import のときなので、
    importlib.metadata だけを見ると「入っているのに動かない」を OK と答えてしまう。
    """
    from ankyra import doctor as doctor_module

    def fake_import_failure(module_name: str) -> str | None:
        if module_name == "lightgbm":
            return "OSError: libgomp.so.1: cannot open shared object file"
        return None

    monkeypatch.setattr(doctor_module, "_import_failure", fake_import_failure)
    code, stdout = run(["doctor", "--json"])
    payload = json.loads(stdout)

    lightgbm = next(c for c in payload["checks"] if c["name"] == "lightgbm")
    assert lightgbm["status"] == "error"
    assert lightgbm["version"], "版は取れているので記録する"
    assert "libgomp" in str(lightgbm["output"]), "読み込み失敗の理由をそのまま残す"
    # **hint は走っている環境に合ったものを出す。** ここを `libgomp1` 固定で
    # 検査していたため、macOS では実装が正しく `brew install libomp` を出していても
    # テストだけが落ちていた（Linux 固有のパッケージ名を期待していた）。
    import platform

    from ankyra.doctor import _OPENMP_REMEDIATION

    expected = _OPENMP_REMEDIATION.get(platform.system())
    if expected is not None:
        assert expected in str(lightgbm["hint"]), f"{platform.system()} 向けの直し方が hint に無い"
    else:
        assert "OpenMP" in str(lightgbm["hint"]), "知らない環境でも OpenMP の話だと分かる"
    assert payload["ok"] is False, "required が欠けているので ok は False"
    assert code == ExitCode.ENVIRONMENT


def test_openmp_failure_is_recognised() -> None:
    from ankyra.doctor import _looks_like_openmp_failure

    assert _looks_like_openmp_failure("OSError: libgomp.so.1: cannot open shared object file")
    assert _looks_like_openmp_failure("ImportError: libomp.dylib not found")
    assert not _looks_like_openmp_failure("ModuleNotFoundError: No module named 'lightgbm'")


def test_doctor_text_mode_writes_to_stdout() -> None:
    code, stdout = run(["doctor"])
    assert PROGRAM_NAME in stdout
    assert "使えるエンジン" in stdout
    assert code in (ExitCode.OK, ExitCode.ENVIRONMENT)


def test_doctor_workdir_not_writable(tmp_path: object, capsys: pytest.CaptureFixture[str]) -> None:
    """書き込めないディレクトリを指すと終了コード4を返す。"""
    import os
    import stat
    from pathlib import Path

    assert isinstance(tmp_path, Path)
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        code, stdout = run(["doctor", "--json", "--workdir", str(locked / "sub")])
        payload = json.loads(stdout)
        assert code == ExitCode.ENVIRONMENT
        assert payload["ok"] is False
        workdir = next(c for c in payload["checks"] if c["name"] == "workdir")
        assert workdir["status"] == "error"
        assert workdir["hint"]
    finally:
        locked.chmod(stat.S_IRWXU)
        os.rmdir(locked)


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------
def test_schema_all() -> None:
    code, stdout = run(["schema"])
    payload = json.loads(stdout)
    assert code == ExitCode.OK
    assert "schemas" in payload
    assert {"common", "box", "doctor"} <= set(payload["schemas"])


def test_schema_one() -> None:
    code, stdout = run(["schema", "common"])
    payload = json.loads(stdout)
    assert code == ExitCode.OK
    assert payload["type"] == "object"


def test_schema_unknown_name(capsys: pytest.CaptureFixture[str]) -> None:
    code, stdout = run(["schema", "nope"])
    assert code == ExitCode.USAGE
    assert stdout == ""
    errors = parse_stderr_errors(capsys.readouterr().err)
    assert len(errors) == 1
    assert errors[0]["code"] == "invalid_argument"
    assert "common" in str(errors[0]["hint"])


def test_schema_is_json_even_without_flag() -> None:
    """スキーマ自体が機械向けなので、--json の有無によらず JSON で出す。"""
    _, without = run(["schema", "box"])
    _, with_flag = run(["schema", "--json", "box"])
    assert json.loads(without) == json.loads(with_flag)


# --------------------------------------------------------------------------
# スキーマ（レビュー [21]）
# --------------------------------------------------------------------------
def test_schema_covers_the_main_commands() -> None:
    """**主要コマンドの引数と結果にスキーマがある。**

    README の設計前提は「設定と出力のすべてに JSON Schema がある」だが、
    登録されていたのは4つだけで `dock` / `al` / `prep` の要求も返却値も
    自己検査できなかった。
    """
    from ankyra.config import get_schema

    names = set(get_schema()["schemas"])
    for needed in (
        "dock_arguments",
        "al_arguments",
        "prep_receptor_arguments",
        "prep_ligands_arguments",
        "dock_result",
        "al_result",
        "prep_receptor_result",
        "prep_ligands_result",
        "dry_run_result",
    ):
        assert needed in names, f"{needed} のスキーマが無い（あるのは {sorted(names)}）"


def test_argument_schema_matches_the_real_parser() -> None:
    """引数のスキーマは**parser から生成する**ので、実物とずれない。

    手で写した一覧だと、引数を足したときに更新を忘れて嘘になる。
    """
    from ankyra.cli import NON_CONFIGURABLE, build_parser
    from ankyra.config import get_schema

    schema = get_schema("dock_arguments")
    parser = build_parser()
    subparsers = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    dock = subparsers.choices["dock"]
    expected = {
        action.dest
        for action in dock._actions
        if action.dest not in NON_CONFIGURABLE and action.dest != "help"
    }
    assert set(schema["properties"]) == expected
    assert schema["additionalProperties"] is False, "知らない項目は許さない"
    # 既定値は載せない（引数の既定は None で、実際の既定は処理側にある）
    for entry in schema["properties"].values():
        assert "default" not in entry


def test_dry_run_output_matches_its_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """**実際の CLI の出力を、対応するスキーマで検証する。**

    スキーマを登録しただけでは意味がない。`--dry-run` は本番と別の形なので
    別のスキーマを用意してある（同じスキーマで表すと、どちらでもない中間の形が
    通ってしまう）。前処理の結果も必須項目を宣言しているので、空の `{}` は
    適合しない。
    """
    from ankyra.schemas import DryRunResult, PrepLigandsResult

    monkeypatch.chdir(tmp_path)
    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\nA,CCO\nB,CCC\n", encoding="utf-8")

    code, stdout = run_main(
        [
            "dock",
            "--engine",
            "vina",
            "--pdb",
            str(FIXTURES / "receptor.pdb"),
            "--libpath",
            str(library),
            "--boxfile",
            str(FIXTURES / "box.csv"),
            "--resultpath",
            str(tmp_path / "out"),
            "--dry-run",
            "--json",
        ]
    )
    assert code == ExitCode.OK, stdout
    dry = DryRunResult.model_validate(json.loads(stdout))
    assert dry.dry_run is True
    assert dry.n_targets == 2

    # 空の辞書はどの結果スキーマにも適合しない（必須項目を宣言しているため）
    from pydantic import ValidationError

    for model in (DryRunResult, PrepLigandsResult):
        with pytest.raises(ValidationError):
            model.model_validate({})


@pytest.mark.parametrize("partial", [False, True])
def test_real_command_outputs_match_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool
) -> None:
    """Vina の外部実行だけを差し替え、標準出力そのものを検査する。"""
    from ankyra.engines import vina
    from ankyra.engines.base import DockOutcome
    from ankyra.schemas import AlResult, DockResult, PrepLigandsResult, PrepReceptorResult

    def score(compound_id: str, ligand: Path, **kwargs: object) -> DockOutcome:
        assert ligand.is_file()
        return DockOutcome(compound_id, score=-4.5)

    monkeypatch.setattr(vina, "vina_binary", lambda: "vina")
    monkeypatch.setattr(vina, "dock_one", score)
    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    receptor = tmp_path / "receptor.pdbqt"
    receptor.write_bytes((FIXTURES / "receptor.prepared.pdbqt").read_bytes())
    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\nA,CCO\n" + ("B,C1\n" if partial else ""), encoding="utf-8")
    common = ["--libpath", str(library), "--seed", "42", "--json"]
    docking = [*common, "--pdb", str(receptor), "--boxfile", str(FIXTURES / "box.csv")]
    expected = ExitCode.PARTIAL if partial else ExitCode.OK

    code, stdout = run_main(["prep", "receptor", "--pdb", str(receptor), "--json"])
    assert code == ExitCode.OK
    assert PrepReceptorResult.model_validate(json.loads(stdout)).receptor.path == str(receptor)

    code, stdout = run_main(["prep", "ligands", *common, "--outdir", "prepared"])
    assert code == expected
    ligands = PrepLigandsResult.model_validate(json.loads(stdout))
    assert ligands.n_prepared == 1

    code, stdout = run_main(["dock", *docking, "--resultpath", "dock"])
    assert code == expected
    dock = DockResult.model_validate(json.loads(stdout))
    assert dock.summary.best_score == -4.5

    code, stdout = run_main(["al", *docking, "--max-iter", "1", "--resultpath", "al"])
    assert code == expected
    al = AlResult.model_validate(json.loads(stdout))
    assert al.n_scored == 1
    assert len(al.cycles) == 1

    for result in (ligands, dock, al):
        assert result.n_failed == int(partial)
        assert [item.id for item in result.failed] == (["B"] if partial else [])
