"""能動学習のコマンドライン引数（PLAN.md 3.2）。**名前を変えない、省略しない。**

既存実装 ``activeLearning()`` の引数名をそのままコマンドライン引数にする。
**表をデータとして持つ**ことで、仕様の表との一致をテストで検査できる。

- スネークケース（``--sample_num``）とケバブケース（``--sample-num``）の両方を受け付ける。
- ``--eps`` は**廃止済み。受け付けるが無視する。**
- ``--sf-name`` の値は ``vina`` と ``unidock2`` のみ。``unidock`` は ``unidock2`` の別名。
  ``qvina`` / ``smina`` / ``gnina`` は廃止で、指定されたら明示的なエラーを返す。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Final, Literal

from ankyra.config import DEFAULT_ENGINE

ArgumentKind = Literal["str", "int", "float", "float3", "flag"]


@dataclass(frozen=True)
class ALArgument:
    """引数1つの定義。"""

    #: ケバブケースの名前（``--`` は含まない）。
    name: str
    kind: ArgumentKind
    default: Any
    help: str
    #: 受け付けるが無視する引数（``--eps``）。
    ignored: bool = False

    @property
    def dest(self) -> str:
        return self.name.replace("-", "_")

    @property
    def option_strings(self) -> list[str]:
        """ケバブとスネークの両方。"""
        kebab = f"--{self.name}"
        snake = f"--{self.dest}"
        return [kebab] if kebab == snake else [kebab, snake]


#: PLAN.md 3.2 の表をそのまま並べたもの。**順序も名前も変えない。**
AL_ARGUMENTS: Final[tuple[ALArgument, ...]] = (
    ALArgument("libpath", "str", None, "化合物リストCSV"),
    ALArgument("center", "float3", None, "ボックス中心（3値）"),
    ALArgument("size", "float3", None, "ボックスサイズ（3値）"),
    ALArgument("boxfile", "str", None, "ボックスファイル"),
    ALArgument("pdb", "str", None, "受容体PDB"),
    ALArgument(
        "initial-libpath", "str", None, "初期化合物リストCSV（1サイクル目に必ずドッキングする）"
    ),
    ALArgument(
        "restart-path",
        "str",
        None,
        "既にドッキング済みの化合物リストCSV（'Skip' で無効）",
    ),
    ALArgument("n-repeat", "int", None, "ドッキングの反復回数"),
    ALArgument("sample-num", "int", None, "1サイクルあたりのドッキング化合物数"),
    ALArgument("max-iter", "int", None, "最大サイクル数"),
    ALArgument("eps", "float", None, "（廃止済み。受け付けるが無視する）", ignored=True),
    ALArgument("max-score-cutoff", "float", None, "学習に使うスコアの上限"),
    ALArgument("min-score-cutoff", "float", None, "学習に使うスコアの下限"),
    ALArgument("debug", "flag", None, "デバッグモード"),
    ALArgument("degrees", "int", None, "フィンガープリントの半径"),
    ALArgument("nbits", "int", None, "フィンガープリントのビット幅"),
    ALArgument("resultpath", "str", None, "出力先ディレクトリ"),
    ALArgument("sf-name", "str", None, "エンジン名（vina / unidock2）"),
    ALArgument("idcol", "str", None, "ID列の列名"),
    ALArgument("is-dump", "flag", None, "ポーズファイルを保存するか"),
)

#: 既定値（引数が与えられなかったときに使う値）。
#: argparse 側の既定は ``None`` に保ち、「指定されていない」と区別できるようにする。
AL_DEFAULTS: Final[dict[str, Any]] = {
    "restart_path": "Skip",
    "n_repeat": 8,  # Vina の既定の exhaustiveness に対応させる（docs/cli.md）
    "sample_num": 100,
    "max_iter": 10,
    "max_score_cutoff": 0.0,
    "min_score_cutoff": -20.0,
    "debug": False,
    "degrees": 2,
    "nbits": 2048,
    "resultpath": ".",
    "sf_name": DEFAULT_ENGINE,
    "idcol": "ID",
    "is_dump": False,
}

#: 必須の引数。**検査は設定ファイルの合成後に行う**（`cli.require_values`）。
AL_REQUIRED: Final[tuple[str, ...]] = ("libpath", "pdb")


def add_al_arguments(parser: argparse.ArgumentParser) -> None:
    """表のとおりに引数を登録する。

    ここで表を1つずつ読んで登録するので、**表とCLIが食い違うことがない。**
    """
    for argument in AL_ARGUMENTS:
        options = argument.option_strings
        if argument.kind == "flag":
            parser.add_argument(
                *options,
                dest=argument.dest,
                action="store_true",
                default=None,
                help=argument.help,
            )
        elif argument.kind == "float3":
            parser.add_argument(
                *options,
                dest=argument.dest,
                nargs=3,
                type=float,
                default=None,
                metavar=("X", "Y", "Z"),
                help=argument.help,
            )
        else:
            parser.add_argument(
                *options,
                dest=argument.dest,
                type={"str": str, "int": int, "float": float}[argument.kind],
                default=None,
                # **argparse に必須を任せない。** 必須の検査は設定ファイルを
                # 合成した**後**に行う（`cli.require_values`）。ここで必須に
                # すると、必須項目を `--config` のファイルだけに書いた場合に
                # ファイルを読む前に止まってしまう。
                required=False,
                help=argument.help,
            )


def resolve_al_values(namespace: argparse.Namespace) -> dict[str, Any]:
    """与えられなかった引数に既定値を入れる。**無視する引数は落とす。**"""
    values: dict[str, Any] = {}
    for argument in AL_ARGUMENTS:
        if argument.ignored:
            continue
        given = getattr(namespace, argument.dest, None)
        values[argument.dest] = given if given is not None else AL_DEFAULTS.get(argument.dest)
    return values


__all__ = [
    "AL_ARGUMENTS",
    "AL_DEFAULTS",
    "AL_REQUIRED",
    "ALArgument",
    "ArgumentKind",
    "add_al_arguments",
    "resolve_al_values",
]
