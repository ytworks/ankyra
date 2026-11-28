"""CLI の規約の単体テスト（PLAN.md 6.2、段階1の受け入れ条件）。

検査するもの:

- ``--json`` を付けたら標準出力は1個の JSON オブジェクトだけ
- 終了コードが固定されている
- エラーは標準エラー出力に1行の JSON で出る
- 省略形の引数を受け付けない
"""

from __future__ import annotations

import io
import json

import pytest

from ankyra import PROGRAM_NAME, __version__
from ankyra.cli import build_parser, main
from ankyra.errors import ExitCode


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
