"""設定のモデルと JSON Schema の生成、設定ファイルの読み込みと優先順位。

**未知のキーを黙って無視しない。** Uni-Dock2 では未知の YAML キーが無言で捨てられるため、
公式ドキュメントの誤記どおりに書くと箱が既定値のまま計算が走る
（docs/engines.md §2.6(a)）。同じ落とし穴を本ツールでは作らない。
綴りを間違えたら必ずエラーにする。

設定の優先順位（docs/cli.md に明記する）:

1. 組み込みの既定値（最も弱い）
2. ``--config FILE`` の値
3. コマンドライン引数（最も強い）
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Final, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ankyra import PROGRAM_NAME
from ankyra.errors import ErrorCode, InputError, UsageError

#: エンジン名。この2つだけ（PLAN.md 3.2）。
EngineName = Literal["vina", "unidock2"]

#: 既定のエンジン。**定義はここ1箇所。** CLI の引数の既定と、実行の記録に
#: 残す「解決後のエンジン」の両方がこれを使う（別々に書くとずれる）。
DEFAULT_ENGINE: Final[EngineName] = "vina"

#: ``--sf-name`` / ``--engine`` の別名。``unidock`` は ``unidock2`` の別名。
ENGINE_ALIASES: Final[dict[str, EngineName]] = {
    "vina": "vina",
    "unidock2": "unidock2",
    "unidock": "unidock2",
}

#: 廃止したエンジン。指定されたら明示的なエラーを返す（PLAN.md 3.2）。
RETIRED_ENGINES: Final[tuple[str, ...]] = ("qvina", "smina", "gnina")


class ConfigModel(BaseModel):
    """設定モデルの共通の作り。

    - ``extra="forbid"``: 未知のキーはエラーにする。黙って無視しない。
    - ``frozen=True``: 解決後の設定は書き換えない。
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class SharedOptions(ConfigModel):
    """全コマンドで使える設定。コマンド固有の項目は各 *_arguments を参照。"""

    json_output: bool = Field(
        default=False,
        description="標準出力を1個の JSON オブジェクトだけにする。進捗も色も出さない",
    )
    log_format: Literal["text", "json"] = Field(
        default="text",
        description="標準エラー出力に出すログの形式。json は1行1件の JSON Lines",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2147483647,
        description=(
            "乱数シード。指定すると numpy.random.seed() を呼ぶ。"
            "能動学習は実モデルを使う場合、これを指定しても全体は再現しない（docs/cli.md 参照）"
        ),
    )


class CommonOptions(SharedOptions):
    """既存の Python API 向けに、共通設定と一部の実行設定をまとめたモデル。"""

    dry_run: bool = Field(
        default=False,
        description="実行せず、解決後の設定・実行予定の外部コマンド・対象件数・見積り時間を出す",
    )
    resume: bool = Field(
        default=False, description="完了済みの化合物を再計算しない。状態ファイルが必要"
    )
    max_failure_rate: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="この割合を超えて失敗したら途中で止めて終了コード3を返す",
    )
    resultpath: str = Field(default=".", description="出力先ディレクトリ")


class BoxOptions(ConfigModel):
    """ボックスの指定。どちらか一方だけを与える（PLAN.md 3.1）。"""

    center: list[float] | None = Field(
        default=None, min_length=3, max_length=3, description="ボックス中心の座標（3値）"
    )
    size: list[float] | None = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="ボックスの各辺の長さ（3値）。既定値は無い。必ず明示すること",
    )
    boxfile: str | None = Field(
        default=None, description="ボックスファイル（CSV、列は X,Y,Z,DX,DY,DZ）"
    )


def validate_seed(seed: int | None) -> None:
    # RDKit は符号付き32ビット。-1 は空欄の場合だけ使う未シード値。
    if seed is not None and not 0 <= seed <= 2147483647:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--seed の範囲が不正: {seed}",
            "0 以上 2147483647 以下の整数を指定すること",
        )


def normalize_engine(name: str) -> EngineName:
    """エンジン名を正規化する。

    - ``vina`` / ``unidock2`` のみ有効。``unidock`` は ``unidock2`` の別名。
    - ``qvina`` / ``smina`` / ``gnina`` は廃止。指定されたら明示的なエラーを返す。
    """
    key = name.strip().lower()
    if key in RETIRED_ENGINES:
        raise UsageError(
            ErrorCode.RETIRED_ENGINE,
            f"エンジン {name!r} は廃止した",
            "--sf-name には vina か unidock2 を指定すること",
            details={"retired": list(RETIRED_ENGINES), "supported": ["vina", "unidock2"]},
        )
    resolved = ENGINE_ALIASES.get(key)
    if resolved is None:
        raise UsageError(
            ErrorCode.UNKNOWN_ENGINE,
            f"知らないエンジン名である: {name!r}",
            "--sf-name には vina か unidock2 を指定すること",
            details={"supported": ["vina", "unidock2"], "aliases": {"unidock": "unidock2"}},
        )
    return resolved


# --------------------------------------------------------------------------
# 設定ファイル
# --------------------------------------------------------------------------
def load_config_file(path: str | Path) -> dict[str, Any]:
    """``--config`` の YAML / JSON を読んで辞書にする。

    拡張子では判定しない（中身で判定する）。YAML は JSON の上位集合なので
    ``yaml.safe_load`` 1本で両方読める。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise InputError(
            ErrorCode.INPUT_NOT_FOUND,
            f"設定ファイルが無い: {file_path}",
            "--config に実在する YAML か JSON のパスを与えること",
        )
    text = file_path.read_text(encoding="utf-8-sig")
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise InputError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"設定ファイルを解釈できない: {file_path}: {exc}",
            "YAML か JSON として正しい内容にすること",
        ) from exc

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise InputError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"設定ファイルの最上位は辞書でなければならない（{type(loaded).__name__} だった）",
            "キーと値の対応を書いた YAML か JSON にすること",
        )
    # YAML はキーに数値や真偽値を許すので、文字列に揃えておく
    return {str(key): value for key, value in loaded.items()}


def merge_sources(*, cli_values: dict[str, Any], file_values: dict[str, Any]) -> dict[str, Any]:
    """設定ファイルの値とコマンドライン引数を合成する。

    コマンドライン引数が設定ファイルを上書きする。``None`` は「指定されていない」を
    意味するので、合成の対象から外す（argparse の既定値をすべて ``None`` にしておくこと）。
    """
    merged: dict[str, Any] = dict(file_values)
    for key, value in cli_values.items():
        if value is not None:
            merged[key] = value
    return merged


#: requires-python は >=3.10 なので PEP 695 の型引数構文は使えない
ModelT = TypeVar("ModelT", bound="ConfigModel")


def build_settings(
    model: type[ModelT], *, cli_values: dict[str, Any], config_path: str | Path | None
) -> ModelT:
    """設定ファイルと引数から、検証済みの設定オブジェクトを作る。

    未知のキーはここでエラーになる（``extra="forbid"``）。
    """
    file_values = load_config_file(config_path) if config_path is not None else {}
    merged = merge_sources(cli_values=cli_values, file_values=file_values)
    try:
        return model(**merged)
    except ValidationError as exc:
        raise _usage_error_from_validation(exc, model, config_path) from exc


def _usage_error_from_validation(
    exc: ValidationError, model: type[ConfigModel], config_path: str | Path | None
) -> UsageError:
    """pydantic の検証エラーを、次に何をすればよいか分かる形に直す。"""
    unknown = [
        ".".join(str(part) for part in error["loc"])
        for error in exc.errors()
        if error["type"] == "extra_forbidden"
    ]
    if unknown:
        known = sorted(model.model_fields)
        where = f"（設定ファイル {config_path}）" if config_path is not None else ""
        return UsageError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"知らない設定項目がある{where}: {', '.join(unknown)}",
            f"綴りを確認すること。使える項目は: {', '.join(known)}",
            details={"unknown": unknown, "known": known},
        )
    problems = [
        {"field": ".".join(str(part) for part in error["loc"]), "problem": error["msg"]}
        for error in exc.errors()
    ]
    return UsageError(
        ErrorCode.INVALID_ARGUMENT,
        "設定の値が正しくない: "
        + "; ".join(f"{item['field']}: {item['problem']}" for item in problems),
        f"`{PROGRAM_NAME} schema` で各項目の意味と型を確認すること",
        details={"problems": problems},
    )


# --------------------------------------------------------------------------
# JSON Schema
# --------------------------------------------------------------------------
def schema_registry() -> dict[str, type[BaseModel]]:
    """``schema`` コマンドが出せるスキーマの一覧。

    コマンドが増えたらここに足す。遅延 import にしているのは循環参照を避けるため。
    """
    from ankyra.doctor import DoctorReport
    from ankyra.manifest import RunManifest
    from ankyra.schemas import RESULT_MODELS

    return {
        "common": SharedOptions,
        "box": BoxOptions,
        "doctor": DoctorReport,
        "run_manifest": RunManifest,
        # 主要コマンドの結果（レビュー [21]）。呼び出し側が返却値を自己検査できる
        **RESULT_MODELS,
    }


#: 引数のスキーマ。名前から、それを組み立てるサブコマンドへの対応。
#: **parser から自動生成する**（手で写すと実物とずれる）。
ARGUMENT_SCHEMAS: Final[dict[str, str]] = {
    "dock_arguments": "dock",
    "al_arguments": "al",
    "prep_receptor_arguments": "prep receptor",
    "prep_ligands_arguments": "prep ligands",
    "doctor_arguments": "doctor",
}


def _argument_schema(name: str) -> dict[str, Any]:
    """サブコマンドの parser から引数のスキーマを作る。"""
    from ankyra.cli import build_parser
    from ankyra.schemas import arguments_schema

    path = ARGUMENT_SCHEMAS[name].split()
    parser: Any = build_parser()
    for part in path:
        actions = [
            action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
        ]
        parser = actions[0].choices[part]
    return arguments_schema(parser, title=f"ankyra {ARGUMENT_SCHEMAS[name]} の引数")


def get_schema(name: str | None = None) -> dict[str, Any]:
    """JSON Schema を取り出す。``name`` を省略すると全部返す。"""
    registry = schema_registry()
    if name is None:
        return {
            "schemas": {
                **{key: _json_schema(model) for key, model in sorted(registry.items())},
                **{key: _argument_schema(key) for key in sorted(ARGUMENT_SCHEMAS)},
            }
        }
    if name in ARGUMENT_SCHEMAS:
        return _argument_schema(name)
    model = registry.get(name)
    if model is None:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"知らないスキーマ名である: {name!r}",
            f"使える名前は: {', '.join(sorted({*registry, *ARGUMENT_SCHEMAS}))}",
            details={"available": sorted({*registry, *ARGUMENT_SCHEMAS})},
        )
    return _json_schema(model)


def _json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """出力側のスキーマを返す（計算フィールドを含めるため ``serialization`` を使う）。"""
    return model.model_json_schema(mode="serialization")


def json_safe(value: Any) -> Any:
    """JSON で表せない浮動小数（``NaN`` / ``inf``）を ``null`` に置き換える。

    **これが無いと `--json` の約束が破れる。** Python の `json` は既定で
    `NaN` や `Infinity` という裸の語を書くが、これは JSON の規格に無いので
    `JSON.parse` のような厳密なパーサが失敗する。本ツールの標準出力は
    「機械が読むもの」なので、終了コード0でも読めない出力を出してはいけない。

    ドッキングの失敗は `Docking` が `NaN` という形で表され（PLAN.md §4.4-5）、
    統計が未定義になる場合もあるため、実際に出てくる。

    `NaN` は「未定義」であって 0 でも空文字でもないので、`null` に写す。
    数値そのものは変えない（有限の値には一切触れない）。
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def dumps_json(payload: Any) -> str:
    """``--json`` のときに標準出力へ出す文字列。

    前後に装飾を付けない。キーを並べ替えて差分を取りやすくする。
    日本語をそのまま出す（``ensure_ascii=False``）。
    `NaN` / `inf` は `null` にする（:func:`json_safe`）。
    """
    return json.dumps(
        json_safe(payload),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,  # 取りこぼしたら黙って出さずに失敗させる
    )


__all__ = [
    "ARGUMENT_SCHEMAS",
    "DEFAULT_ENGINE",
    "ENGINE_ALIASES",
    "RETIRED_ENGINES",
    "BoxOptions",
    "CommonOptions",
    "ConfigModel",
    "EngineName",
    "SharedOptions",
    "build_settings",
    "dumps_json",
    "get_schema",
    "json_safe",
    "load_config_file",
    "merge_sources",
    "normalize_engine",
    "schema_registry",
]
