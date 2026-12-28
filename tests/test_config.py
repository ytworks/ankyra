"""設定の読み込み・合成・検証と、JSON Schema の単体テスト。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from ankyra.config import (
    ARGUMENT_SCHEMAS,
    CommonOptions,
    build_settings,
    get_schema,
    load_config_file,
    merge_sources,
    normalize_engine,
    schema_registry,
)
from ankyra.errors import ErrorCode, ExitCode, InputError, UsageError

FIXTURES = Path(__file__).parent / "fixtures"

# --------------------------------------------------------------------------
# エンジン名（PLAN.md 3.2）
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("vina", "vina"),
        ("unidock2", "unidock2"),
        ("unidock", "unidock2"),
        ("VINA", "vina"),
        ("  UniDock2  ", "unidock2"),
    ],
)
def test_normalize_engine(given: str, expected: str) -> None:
    assert normalize_engine(given) == expected


@pytest.mark.parametrize("retired", ["qvina", "smina", "gnina", "QVina"])
def test_retired_engines_raise_explicit_error(retired: str) -> None:
    """廃止したエンジンは「知らない名前」ではなく「廃止した」と答える。"""
    with pytest.raises(UsageError) as caught:
        normalize_engine(retired)
    assert caught.value.code == ErrorCode.RETIRED_ENGINE
    assert caught.value.exit_code is ExitCode.USAGE
    assert "vina" in caught.value.hint


def test_unknown_engine() -> None:
    with pytest.raises(UsageError) as caught:
        normalize_engine("autodock")
    assert caught.value.code == ErrorCode.UNKNOWN_ENGINE


# --------------------------------------------------------------------------
# 設定ファイル
# --------------------------------------------------------------------------
def test_load_yaml(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("resultpath: out\nmax_failure_rate: 0.5\n", encoding="utf-8")
    assert load_config_file(path) == {"resultpath": "out", "max_failure_rate": 0.5}


def test_load_json(tmp_path: Path) -> None:
    """YAML は JSON の上位集合なので、同じ経路で JSON も読める。"""
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"resultpath": "out", "seed": 7}), encoding="utf-8")
    assert load_config_file(path) == {"resultpath": "out", "seed": 7}


def test_load_empty_file_is_empty_mapping(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config_file(path) == {}


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError) as caught:
        load_config_file(tmp_path / "absent.yaml")
    assert caught.value.code == ErrorCode.INPUT_NOT_FOUND


def test_load_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(InputError) as caught:
        load_config_file(path)
    assert caught.value.code == ErrorCode.INVALID_CONFIG_FILE


def test_load_broken_yaml(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(InputError) as caught:
        load_config_file(path)
    assert caught.value.code == ErrorCode.INVALID_CONFIG_FILE


# --------------------------------------------------------------------------
# 優先順位
# --------------------------------------------------------------------------
def test_cli_overrides_config_file() -> None:
    merged = merge_sources(
        cli_values={"resultpath": "from_cli"}, file_values={"resultpath": "from_file"}
    )
    assert merged["resultpath"] == "from_cli"


def test_none_means_not_specified() -> None:
    """argparse の既定値は None にしておく。None は合成の対象から外す。"""
    merged = merge_sources(
        cli_values={"resultpath": None, "seed": 3}, file_values={"resultpath": "from_file"}
    )
    assert merged == {"resultpath": "from_file", "seed": 3}


def test_build_settings_precedence(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("resultpath: from_file\nseed: 1\n", encoding="utf-8")
    settings = build_settings(
        CommonOptions, cli_values={"seed": 99, "resultpath": None}, config_path=path
    )
    assert settings.resultpath == "from_file", "設定ファイルの値が既定値より強い"
    assert settings.seed == 99, "コマンドライン引数が設定ファイルより強い"


def test_build_settings_uses_defaults_without_config() -> None:
    settings = build_settings(CommonOptions, cli_values={}, config_path=None)
    assert settings.resultpath == "."
    assert settings.max_failure_rate == 1.0
    assert settings.json_output is False


def test_common_options_keeps_python_execution_settings() -> None:
    values = {
        "json_output": True,
        "log_format": "json",
        "seed": 42,
        "dry_run": True,
        "resume": True,
        "max_failure_rate": 0.25,
        "resultpath": "out",
    }
    settings = build_settings(CommonOptions, cli_values=values, config_path=None)
    assert settings.model_dump() == values


# --------------------------------------------------------------------------
# 未知のキーを黙って無視しないこと（docs/engines.md §2.6(a) の教訓）
# --------------------------------------------------------------------------
def test_unknown_key_is_an_error_not_silently_ignored(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("resultpaht: typo\n", encoding="utf-8")
    with pytest.raises(UsageError) as caught:
        build_settings(CommonOptions, cli_values={}, config_path=path)
    assert caught.value.code == ErrorCode.INVALID_CONFIG_FILE
    assert "resultpaht" in caught.value.message
    assert "resultpath" in caught.value.hint, "正しい綴りの候補を示すこと"
    assert caught.value.details["unknown"] == ["resultpaht"]


def test_bad_value_reports_the_field() -> None:
    with pytest.raises(UsageError) as caught:
        build_settings(CommonOptions, cli_values={"max_failure_rate": 2.0}, config_path=None)
    assert caught.value.code == ErrorCode.INVALID_ARGUMENT
    assert "max_failure_rate" in caught.value.message


def test_settings_are_frozen() -> None:
    settings = build_settings(CommonOptions, cli_values={}, config_path=None)
    with pytest.raises(ValidationError, match=r"frozen"):
        settings.resultpath = "changed"


# --------------------------------------------------------------------------
# JSON Schema
# --------------------------------------------------------------------------
def test_get_all_schemas() -> None:
    payload = get_schema()
    # 結果などのモデルに加えて、parser から生成する引数のスキーマも含む
    assert set(payload["schemas"]) == set(schema_registry()) | set(ARGUMENT_SCHEMAS)
    # JSON として出せること
    json.dumps(payload)


def test_common_schema_matches_shared_command_arguments() -> None:
    import io

    from ankyra.cli import main

    out = io.StringIO()
    assert main(["schema"], stdout=out) == ExitCode.OK
    schemas = json.loads(out.getvalue())["schemas"]
    schema = get_schema("common")
    assert schema == schemas["common"]
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    fields = set(schema["properties"])
    assert fields == {"json_output", "log_format", "seed"}
    assert all(item["description"] for item in schema["properties"].values())
    arguments = {name: set(schemas[name]["properties"]) for name in ARGUMENT_SCHEMAS}
    assert fields == set.intersection(*arguments.values())
    assert {"dry_run", "resultpath", "resume", "max_failure_rate"} <= arguments["dock_arguments"]
    for name in ("prep_ligands_arguments", "dock_arguments", "al_arguments"):
        assert {"max_failure_rate", "failure_rate_min_samples"} <= arguments[name]


def test_doctor_schema_includes_computed_fields() -> None:
    """ok と capabilities は計算フィールドなので、出力スキーマに載っている必要がある。"""
    schema = get_schema("doctor")
    assert "ok" in schema["properties"]
    assert "capabilities" in schema["properties"]


def test_unknown_schema_name() -> None:
    with pytest.raises(UsageError) as caught:
        get_schema("nope")
    assert caught.value.code == ErrorCode.INVALID_ARGUMENT
    assert "common" in caught.value.hint


# --------------------------------------------------------------------------
# 設定ファイルの優先順位と検証（レビュー [3]）
# --------------------------------------------------------------------------
def test_config_file_beats_the_argument_default(tmp_path: Path) -> None:
    """**既定値を持つ引数でも、設定ファイルの値が効く。**

    「指定されていない」を値が `None` かどうかで判定していたため、
    `--engine` のように既定値（`vina`）を持つ引数では、ファイルに
    `engine: unidock2` と書いても黙って `vina` で走っていた。
    """
    from ankyra.cli import explicit_cli_keys

    # 何も渡していなければ、明示された項目は（サブコマンド名以外）無い
    keys = explicit_cli_keys(["dock", "--pdb", "r.pdb"])
    assert "pdb" in keys
    assert "engine" not in keys, "渡していない引数が「明示された」になっている"
    assert "exhaustiveness" not in keys

    # 渡せば入る
    keys = explicit_cli_keys(["dock", "--pdb", "r.pdb", "--engine", "unidock2"])
    assert "engine" in keys


def test_config_file_values_are_type_checked(tmp_path: Path) -> None:
    """ファイルの値は引数の型・選択肢・個数で検証する。

    検証しないと `exhaustiveness: bad` が終了0で通り、あとで分かりにくい形で
    失敗する。
    """
    import io

    from ankyra.cli import main
    from ankyra.errors import ExitCode

    def run_dock(config: Mapping[str, Any]) -> int:
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump(dict(config)), encoding="utf-8")
        return main(["dock", "--config", str(path), "--dry-run", "--json"], stdout=io.StringIO())

    base = {
        "pdb": str(FIXTURES / "receptor.pdb"),
        "libpath": str(FIXTURES / "compounds.csv"),
        "boxfile": str(FIXTURES / "box.csv"),
    }
    assert run_dock(base) == ExitCode.OK, "正しい設定が通らない"
    assert run_dock({**base, "exhaustiveness": "bad"}) == ExitCode.USAGE
    assert run_dock({**base, "center": [1.0, 2.0]}) == ExitCode.USAGE, "3値のはずが2値"
    assert run_dock({**base, "resume": "yes"}) == ExitCode.USAGE, "真偽値のはずが文字列"
