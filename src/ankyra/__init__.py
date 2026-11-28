"""AIエージェントが直接操作することを前提にしたドッキング自動化ツール。

提供する機能は3つだけ:

1. AutoDock Vina によるドッキング（CPU、プロセス並列）
2. Uni-Dock2 によるドッキング（GPU、投入件数の自動調整、複数GPU並列、テンプレートドッキング）
3. 上記2つをエンジンとして使う能動学習

能動学習のアルゴリズムは PLAN.md 3章の不変条件に完全に従う。
外部エンジンの検証済み仕様は docs/engines.md にある。
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

# ============================================================================
# パッケージ名の定義箇所 ②/②（もう一方は pyproject.toml の [project].name）
#
# コマンド名、ログの名前、キャッシュディレクトリ名、環境変数の接頭辞は
# すべてこの定数から導出する。文字列リテラルで名前を書かないこと。
# ============================================================================
PROGRAM_NAME = "ankyra"

#: 環境変数の接頭辞（例: ANKYRA_CACHE_DIR）
ENV_PREFIX = PROGRAM_NAME.upper()

try:
    __version__ = _pkg_version(PROGRAM_NAME)
except PackageNotFoundError:  # ソースツリーから直接使っている場合
    __version__ = "0.0.0.dev0"

__all__ = ["ENV_PREFIX", "PROGRAM_NAME", "__version__"]
