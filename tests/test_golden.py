"""ゴールデンテスト（PLAN.md 3.3.9-2）。**本プロジェクトで最も重要なテストの1つ。**

固定シードで能動学習を数サイクル回し、

- **選ばれた化合物のIDの並び**
- **出力CSVの数値**（バイト単位）

を `tests/golden/` に固定する。以後の変更で差分が出たら失敗させる。

ドッキングは SMILES の sha256 から決まった値を返す偽の関数に、
予測モデルは FP から決まった式で値を返す偽のモデルに差し替える
（実物の Optuna LightGBM Tuner は版やCPUスレッド数で数値が動くので固定できない。
実測の根拠は `docs/model.md` §3）。

**ゴールデンファイルを黙って上書きしない。** 更新するには
``ANKYRA_UPDATE_GOLDEN=1`` を明示的に与える必要があり、更新したら
変わった理由を書いて承認を得る。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Final

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ankyra.al import rng
from ankyra.al.compound import Compound, make_compound
from ankyra.al.loop import ALState, Deps, run_active_learning
from fakes import allow_all, fake_dock, fake_surrogate_factory

GOLDEN = Path(__file__).parent / "golden"
UPDATE_VAR = "ANKYRA_UPDATE_GOLDEN"

#: 固定した条件。**変えたらゴールデンも変わる。**
SEED = 12345
N_COMPOUNDS = 40
N_INITIAL = 4
NBITS = 16
SAMPLE_NUM = 6
MAX_ITER = 4
MIN_CUTOFF = -20.0
MAX_CUTOFF = 0.0

#: 比較するファイル。
GOLDEN_FILES = (
    "docked_library_iter_1.csv",
    "docked_library_iter_2.csv",
    "docked_library_iter_3.csv",
    "docked_library_iter_4.csv",
    "predicted_list.csv",
    "chart_1.csv",
    "chart_2.csv",
    "chart_3.csv",
    "chart_4.csv",
    "model_result_1.txt",
    "model_result_2.txt",
    "model_result_3.txt",
    "model_result_4.txt",
)

CYCLE_IDS_FILE = "cycle_ids.json"


def should_update() -> bool:
    return os.environ.get(UPDATE_VAR, "").strip() not in ("", "0")


def build_library() -> tuple[list[Compound], int]:
    """固定した化合物集合を作る。

    **乱数は 3.3.1 のとおり一度に生成し、行の順番で割り当てる。**
    初期化合物リストぶんは3つの値すべてを ``-3.0`` にする。
    フィンガープリントは SMILES から決まるビットにして、乱数を使わない
    （乱数の消費を初期値の1回だけに保つため）。
    """
    import hashlib

    smiles_list = [
        "C" * (index % 7 + 1) + ("O" if index % 2 else "N") for index in range(N_COMPOUNDS)
    ]

    def bits_for(smiles: str) -> np.ndarray:
        digest = hashlib.sha256(smiles.encode("utf-8")).digest()
        bits = np.zeros(NBITS, dtype=np.float32)
        for position in range(NBITS):
            if digest[position % len(digest)] & (1 << (position % 8)):
                bits[position] = 1.0
        return bits

    rng.seed(SEED)
    values = rng.rand_array(N_COMPOUNDS)

    compounds: list[Compound] = []
    for index, smiles in enumerate(smiles_list):
        if index < N_INITIAL:
            # 初期化合物リスト: 3つすべて -3.0
            value = -3.0
            libname = "initial"
        else:
            value = float(values[index])
            libname = "main"
        compounds.append(
            make_compound(
                compound_id=f"CMP-{index:03d}",
                smiles=smiles,
                fingerprint=bits_for(smiles),
                docking=value,
                predict=value,
                confidence=value,
                libname=libname,
            )
        )
    return compounds, N_INITIAL


def run_golden(resultpath: Path) -> list[list[str]]:
    """固定条件で能動学習を回し、サイクルごとの選択IDを返す。"""
    compounds, n_initial = build_library()
    state = ALState(undocked=compounds, n_initial_library=n_initial)
    deps = Deps(
        dock=fake_dock,
        surrogate_factory=fake_surrogate_factory,
        error_filter=allow_all,
    )
    reports = run_active_learning(
        state,
        deps,
        sample_num=SAMPLE_NUM,
        max_iter=MAX_ITER,
        min_score_cutoff=MIN_CUTOFF,
        max_score_cutoff=MAX_CUTOFF,
        resultpath=str(resultpath),
    )
    return [[c["ID"] for c in report.partition.library] for report in reports]


def test_golden(tmp_path: Path) -> None:
    """選ばれたIDの並びと出力CSVの数値が、固定したものと一致すること。"""
    cycle_ids = run_golden(tmp_path)

    if should_update():
        GOLDEN.mkdir(parents=True, exist_ok=True)
        (GOLDEN / CYCLE_IDS_FILE).write_text(
            json.dumps(cycle_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for name in GOLDEN_FILES:
            source = tmp_path / name
            if source.is_file():
                (GOLDEN / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        pytest.fail(
            f"{UPDATE_VAR} が立っていたのでゴールデンを更新した。"
            "変わった理由を書いて承認を得ること。黙って上書きしてはいけない"
        )

    expected_ids = json.loads((GOLDEN / CYCLE_IDS_FILE).read_text(encoding="utf-8"))
    assert cycle_ids == expected_ids, (
        "選ばれた化合物のIDの並びが変わった。"
        f"{UPDATE_VAR}=1 で更新できるが、変わった理由を説明すること"
    )

    for name in GOLDEN_FILES:
        produced = tmp_path / name
        golden = GOLDEN / name
        assert produced.is_file(), f"{name} が出力されていない"
        assert golden.is_file(), f"ゴールデンが無い: {name}"
        compare_golden_file(name, produced, golden)


#: 派生統計の許容差（相対）。**この範囲で一致すれば合格とする。**
#:
#: 偽のモデル自体は整数で計算するので機械に依存しないが、`model_result` と
#: `chart` に入る相関係数・R2・誤差は numpy の統計関数（内部で BLAS を使う）で
#: 計算しており、**縮約順序が機械によって変わるため末尾の桁が揺れる**
#: （macOS arm64 で相関係数が 0.7716868798310015 対 ...16 になった実測がある）。
#:
#: ここで固定したいのは「どの化合物が選ばれ、どの値で学習したか」であって、
#: 統計の最終桁ではない。そこで**ID と Docking/Predict/Confidence は厳密に、
#: 派生統計は許容差つきで**比べる。製品側の数値計算は変えない。
STATISTIC_TOLERANCE: Final = 1e-12

#: 1行まるごと厳密に比べるファイル。偽のモデルの出力そのものなので揺れない。
EXACT_FILES: Final = frozenset(
    {
        "docked_library_iter_1.csv",
        "docked_library_iter_2.csv",
        "docked_library_iter_3.csv",
        "docked_library_iter_4.csv",
        "predicted_list.csv",
    }
)


def compare_golden_file(name: str, produced: Path, golden: Path) -> None:
    """ゴールデンと比べる。**保証する範囲を明示する。**

    - 化合物の一覧（ID・SMILES・Docking・Predict・Confidence）は**1文字も変えない**
    - `chart` と `model_result` の派生統計は :data:`STATISTIC_TOLERANCE` まで許す
    """
    produced_text = produced.read_text(encoding="utf-8")
    golden_text = golden.read_text(encoding="utf-8")
    if name in EXACT_FILES or produced_text == golden_text:
        assert produced_text == golden_text, f"{name} の内容が変わった"
        return

    produced_lines = produced_text.splitlines()
    golden_lines = golden_text.splitlines()
    assert len(produced_lines) == len(golden_lines), f"{name} の行数が変わった"
    for index, (left, right) in enumerate(zip(produced_lines, golden_lines, strict=True), start=1):
        if left == right:
            continue
        left_parts = re.split(r"(?<=[,:])\s*|\s+", left.strip())
        right_parts = re.split(r"(?<=[,:])\s*|\s+", right.strip())
        assert len(left_parts) == len(right_parts), f"{name}:{index} の形が変わった"
        for produced_cell, golden_cell in zip(left_parts, right_parts, strict=True):
            if produced_cell == golden_cell:
                continue
            try:
                produced_value = float(produced_cell.rstrip(","))
                golden_value = float(golden_cell.rstrip(","))
            except ValueError:
                raise AssertionError(
                    f"{name}:{index} の数でない部分が変わった: {produced_cell!r} 対 {golden_cell!r}"
                ) from None
            scale = max(abs(golden_value), 1.0)
            assert abs(produced_value - golden_value) <= STATISTIC_TOLERANCE * scale, (
                f"{name}:{index} の統計が許容差を超えて変わった: "
                f"{produced_value!r} 対 {golden_value!r}"
            )


def test_golden_run_is_reproducible(tmp_path: Path) -> None:
    """同じ条件で2回回すと、選択も出力も完全に一致すること。"""
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    ids_first = run_golden(first)
    ids_second = run_golden(second)
    assert ids_first == ids_second
    for name in GOLDEN_FILES:
        # 同じ機械の同じプロセスなので、ここは**完全一致**を要求する
        assert (first / name).read_text(encoding="utf-8") == (second / name).read_text(
            encoding="utf-8"
        ), name


def test_golden_files_are_tracked() -> None:
    """ゴールデンファイルが揃っていること。"""
    assert (GOLDEN / CYCLE_IDS_FILE).is_file(), "cycle_ids.json が無い"
    for name in GOLDEN_FILES:
        assert (GOLDEN / name).is_file(), f"{name} が無い"


def test_initial_library_is_docked_in_the_first_cycle() -> None:
    """初期化合物リストは1サイクル目に必ずドッキングされる（PLAN.md 3.2）。

    初期化合物リストは ``Predict`` が ``-3.0`` で、主リストの乱数値（0〜1）より
    小さいので、``Predict`` 昇順の先頭に並ぶ。``sample_num >= 初期件数`` なら
    ``top_n`` がそれを含む。
    """
    expected_ids = json.loads((GOLDEN / CYCLE_IDS_FILE).read_text(encoding="utf-8"))
    first_cycle = set(expected_ids[0])
    initial_ids = {f"CMP-{index:03d}" for index in range(N_INITIAL)}
    assert initial_ids <= first_cycle, (
        f"初期化合物リストが1サイクル目に入っていない: {initial_ids - first_cycle}"
    )


# --------------------------------------------------------------------------
# 同値の並び順（レビュー本文の macOS での報告）
# --------------------------------------------------------------------------
def test_ties_in_the_sort_keys_are_detected() -> None:
    """**並べ替えの鍵が同値になっている化合物を検出する。**

    macOS arm64 で2サイクル目の `CMP-015` と `CMP-029` の順が入れ替わる、
    という報告があった。この2件は `Predict` も `Confidence` も**完全に同値**で、
    順序は安定ソートに任されている（入力順で決まる）。

    §4.4 判断1 のとおり安定ソートは維持する（オーナーの決定）。
    **同値であれば順序は入力順だけで決まり、入力順はどの機械でも同じ**なので、
    偽のモデルが機械非依存になった今は順序もプラットフォーム間で一致する。
    報告された入れ替わりの原因は同値そのものではなく、偽のモデルが
    numpy の ``@``（BLAS の行列積）を使っていたことだった
    （縮約順序が機械によって変わり、同値のはずの予測値がわずかにずれていた）。
    いまは整数で計算するので、ずれる余地が無い（`tests/fakes.py`）。

    それでも同値が起きていること自体はここで可視化しておく。
    同値が無くなればこのテストが教えてくれるし、順序の差を見たときに
    「どこで同値になっているのか」をすぐ確認できる。

    同値そのものは異常ではない。初期化合物リストは `Predict` が全件 `-3.0`、
    再開リストも同値が並ぶので、**同値は例外でなく常態**である（§4.3）。
    """
    import csv

    path = GOLDEN / "docked_library_iter_2.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    keys: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        keys.setdefault((row["Predict"], row["Confidence"]), []).append(row["ID"])
    tied = {key: ids for key, ids in keys.items() if len(ids) > 1}

    # ゴールデンで実際に同値になっている組を**そのまま固定する**。
    # 並びは計算した順（選択順）で、ソート順ではない。
    expected = [
        ["CMP-001", "CMP-015", "CMP-029"],
        ["CMP-002", "CMP-030", "CMP-016"],
        ["CMP-012", "CMP-026"],
        ["CMP-011", "CMP-025"],
    ]
    assert list(tied.values()) == expected, (
        f"同値の組か、その中の並びが変わった: {list(tied.values())}\n"
        "プラットフォーム間の順序一致は契約にしていないが（§4.4 判断1）、"
        "同じ環境で変わったのなら選択の実装が変わっている"
    )
    # 報告された2件が同値であることが、順序の差の前提そのものである
    assert {"CMP-015", "CMP-029"} <= set(expected[0])
