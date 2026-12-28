"""能動学習のループの回帰テスト（PLAN.md 3.3.7・3.3.8・3.3.9-3）。

ここで検査するもの:

- 1サイクルの手順の順序（10段）
- 乱数の消費順序と消費の形
- 出力ファイルの名前・列構成・ヘッダ文字列・RMSE ラベル
- 計算済み化合物に対しても毎サイクル予測を上書きすること
- 手順5→6→7 の予測の伝播（同じ辞書オブジェクトを書き換えていること）
"""

from __future__ import annotations

import ast
import pickle
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ankyra.al import rng
from ankyra.al.compound import COMPOUND_KEYS, Compound, make_compound
from ankyra.al.loop import (
    CYCLE_STEPS,
    ALState,
    Deps,
    run_active_learning,
    run_cycle,
)
from ankyra.al.model import EnsembleSurrogate, OptunaLGBMFoldTrainer
from ankyra.report import CHART_HEADER
from fakes import (
    FakeFoldTrainer,
    allow_all,
    drop_ids,
    fake_dock,
    fake_score,
    fake_surrogate_factory,
)

NBITS = 8


def pool(size: int, *, start: int = 0) -> list[Compound]:
    """決定的な化合物の集合。乱数を使わない（消費順序の検査を汚さないため）。"""
    compounds: list[Compound] = []
    for index in range(start, start + size):
        bits = np.zeros(NBITS, dtype=np.float32)
        for bit in range(NBITS):
            if (index + bit) % (bit + 2) == 0:
                bits[bit] = 1.0
        compounds.append(
            make_compound(
                compound_id=f"C{index:03d}",
                smiles="C" * (index % 6 + 1) + "O",
                fingerprint=bits,
                docking=float(index) / 100.0,
                predict=float(index) / 100.0,
                confidence=float(index) / 100.0,
                libname="lib",
            )
        )
    return compounds


def make_deps(**overrides: Any) -> Deps:
    settings: dict[str, Any] = {
        "dock": fake_dock,
        "surrogate_factory": fake_surrogate_factory,
        "error_filter": allow_all,
    }
    settings.update(overrides)
    return Deps(**settings)


def run(
    state: ALState, deps: Deps, resultpath: Path, *, cycles: int = 1, sample_num: int = 5
) -> Any:
    return run_active_learning(
        state,
        deps,
        sample_num=sample_num,
        max_iter=cycles,
        min_score_cutoff=-20.0,
        max_score_cutoff=0.0,
        resultpath=str(resultpath),
    )


# --------------------------------------------------------------------------
# 手順の順序（3.3.7）
# --------------------------------------------------------------------------
def test_cycle_steps_are_in_the_specified_order(tmp_path: Path) -> None:
    """並べ替えても例外は出ないので、テストでしか捕まえられない。"""
    state = ALState(undocked=pool(20))
    deps = make_deps()
    run_cycle(
        state,
        deps,
        cycle=1,
        sample_num=5,
        min_score_cutoff=-20.0,
        max_score_cutoff=0.0,
        resultpath=str(tmp_path),
    )
    assert deps.trace == list(CYCLE_STEPS)


def test_cycle_steps_literal() -> None:
    """5→6→7 の順序が仕様どおりであること。"""
    assert CYCLE_STEPS[4:7] == ("5:predict_undocked", "6:predict_docked", "7:predict_test")
    assert len(CYCLE_STEPS) == 10


# --------------------------------------------------------------------------
# 乱数の消費順序（3.3.9-3）
# --------------------------------------------------------------------------
class CountingRandom:
    """``numpy.random`` のグローバル状態への呼び出しを記録する覆い。

    消費した乱数の個数だけでは ``rand(100)`` と ``rand()`` × 100 を区別できない。
    **呼び出しの形（メソッド名と引数）まで記録する。**
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def __getattr__(self, name: str) -> Any:
        # np.random の sample と ranf は RandomState.random_sample の別名。
        attribute = getattr(self._inner, "random_sample" if name in {"ranf", "sample"} else name)
        if not callable(attribute):
            return attribute

        def recorded(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args))
            return attribute(*args, **kwargs)

        return recorded


@pytest.fixture
def counting_random(monkeypatch: pytest.MonkeyPatch) -> Iterator[CountingRandom]:
    import numpy.random.mtrand as mtrand

    original = mtrand._rand
    state = original.get_state()
    counter = CountingRandom(original)
    monkeypatch.setattr(mtrand, "_rand", counter)
    # import 時に _rand のメソッドへ束縛された関数も直接差し替える。
    for name, function in vars(np.random).items():
        if name in {"get_state", "set_state"}:
            continue
        if getattr(function, "__self__", None) is original or name in {"seed", "ranf", "sample"}:
            monkeypatch.setattr(np.random, name, getattr(counter, name))
    try:
        yield counter
    finally:
        original.set_state(state)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("randint", (5,)),
        ("shuffle", ([1, 2, 3],)),
        ("choice", (4,)),
        ("normal", ()),
        ("uniform", ()),
        ("random", ()),
        ("random_sample", ()),
        ("sample", ()),
        ("ranf", ()),
    ],
)
def test_random_monitor_detects_extra_draws(
    counting_random: CountingRandom, name: str, args: tuple[Any, ...]
) -> None:
    getattr(np.random, name)(*args)
    assert counting_random.calls == [(name, args)]


def random_references(source: str) -> list[int]:
    """別名を付けた import も拾い、コメントや docstring は除く。"""
    tree = ast.parse(source)
    aliases = {"np", "numpy"}
    references: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "numpy":
                    aliases.add(alias.asname or alias.name)
                elif alias.name == "numpy.random" or alias.name.startswith("numpy.random."):
                    references.append(node.lineno)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (
                node.module == "numpy.random"
                or node.module.startswith("numpy.random.")
                or (node.module == "numpy" and any(a.name in {"random", "*"} for a in node.names))
            )
        ):
            references.append(node.lineno)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "random"
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
        ):
            references.append(node.lineno)
    return references


@pytest.mark.parametrize(
    "source",
    [
        "import numpy as n\nn.random.rand()",
        "import numpy.random as rng",
        "from numpy import random as r",
        "from numpy.random import choice",
        "from numpy.random.mtrand import _rand",
    ],
)
def test_random_reference_detector(source: str) -> None:
    assert random_references(source)
    assert not random_references('"""np.random.rand()"""\n# from numpy import random')


def test_only_rng_module_accesses_numpy_random() -> None:
    package = Path(__file__).resolve().parents[1] / "src/ankyra"
    violations = [
        f"{path.relative_to(package)}:{line}"
        for path in package.rglob("*.py")
        if path != package / "al/rng.py"
        for line in random_references(path.read_text(encoding="utf-8"))
    ]
    assert not violations, violations


def test_random_consumption_shape(tmp_path: Path, counting_random: Any) -> None:
    """乱数を引く箇所は2つだけである（3.3.9-3）。

    1. 化合物リストの初期値（行数ぶんを**一度に**）
    2. 選択の ``rand()``（1サイクルに1回）
    """
    rng.seed(12345)
    values = rng.rand_array(30)
    assert len(values) == 30

    state = ALState(undocked=pool(30))
    deps = make_deps()
    run(state, deps, tmp_path, cycles=3, sample_num=5)

    # seed(12345) → rand(30) → rand() × 3（サイクル数ぶん）
    assert counting_random.calls == [
        ("seed", (12345,)),
        ("rand", (30,)),
        ("rand", ()),
        ("rand", ()),
        ("rand", ()),
    ], counting_random.calls


def test_no_other_random_methods_are_used(tmp_path: Path, counting_random: Any) -> None:
    """``randint`` / ``shuffle`` / ``choice`` などを使っていないこと。"""
    state = ALState(undocked=pool(20))
    run(state, make_deps(), tmp_path, cycles=2, sample_num=4)
    used = {name for name, _ in counting_random.calls}
    assert used <= {"rand"}, f"他の乱数関数を使っている: {used}"


def test_exhausted_branch_draws_no_randomness(tmp_path: Path, counting_random: Any) -> None:
    """全件を選ぶ分岐では疑似コードが ``rand()`` を呼ばない。"""
    state = ALState(undocked=pool(3))
    run(state, make_deps(), tmp_path, cycles=1, sample_num=10)
    assert counting_random.calls == [], counting_random.calls


def test_learning_path_consumes_no_global_randomness(tmp_path: Path) -> None:
    """3.3.6 の経路（train_test_split / KFold / 学習）は乱数を消費しない。

    実測で確認済みの性質（docs/model.md §3.2）を、本体の経路でも固定する。
    """
    state = ALState(undocked=pool(30))
    deps = make_deps()
    rng.seed(7)
    before = rng.state_fingerprint()
    # 選択だけを飛ばして、学習から下流だけを走らせるのは難しいので、
    # 1サイクル回した後に「乱数は1回しか引かれていない」ことを状態で見る。
    run(state, deps, tmp_path, cycles=1, sample_num=5)
    after_one_draw = rng.state_fingerprint()
    assert before != after_one_draw, "選択で1回引いている"

    # もう1サイクル回すと、さらに1回だけ引かれる
    rng.seed(7)
    np.random.rand()
    expected = rng.state_fingerprint()
    assert expected == after_one_draw, "学習経路が余分に乱数を引いていない"


# --------------------------------------------------------------------------
# 出力ファイル（3.3.8）
# --------------------------------------------------------------------------
def test_output_file_names(tmp_path: Path) -> None:
    state = ALState(undocked=pool(20))
    run(state, make_deps(), tmp_path, cycles=2, sample_num=5)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        "chart_1.csv",
        "chart_2.csv",
        "docked_library_iter_1.csv",
        "docked_library_iter_2.csv",
        "lgbm_model_1.pkl",
        "lgbm_model_2.pkl",
        "model_result_1.txt",
        "model_result_2.txt",
        "predicted_list.csv",
    ]


def test_csv_columns_drop_the_fingerprint(tmp_path: Path) -> None:
    state = ALState(undocked=pool(20))
    run(state, make_deps(), tmp_path, cycles=1, sample_num=5)
    header = (tmp_path / "docked_library_iter_1.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(k for k in COMPOUND_KEYS if k != "FP")
    assert "FP" not in header


def test_chart_header_is_literal(tmp_path: Path) -> None:
    """``coeficient`` の綴りを直さない。"""
    state = ALState(undocked=pool(20))
    run(state, make_deps(), tmp_path, cycles=1, sample_num=5)
    lines = (tmp_path / "chart_1.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == CHART_HEADER
    assert lines[0] == "q0, q25, q50, q75, q100, coeficient, n_eval, n_remain, n_lib_total"


def test_chart_is_cumulative(tmp_path: Path) -> None:
    """サイクルごとの累積表である。"""
    state = ALState(undocked=pool(30))
    run(state, make_deps(), tmp_path, cycles=3, sample_num=5)
    for cycle in (1, 2, 3):
        lines = (tmp_path / f"chart_{cycle}.csv").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 + cycle, f"chart_{cycle} の行数"


def test_predicted_list_is_overwritten(tmp_path: Path) -> None:
    """``predicted_list.csv`` は毎サイクル上書きする。"""
    state = ALState(undocked=pool(30))
    run(state, make_deps(), tmp_path, cycles=2, sample_num=5)
    rows = (tmp_path / "predicted_list.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) - 1 == len(state.undocked)


def test_model_result_keeps_the_mislabelled_rmse(tmp_path: Path) -> None:
    """``RMSE`` の値は ``mean_squared_error``（平方根を取らない）。

    3.3.8 が「数値を変えてはいけないため、ラベルの誤りは直さない」と決めている。
    正しい値は ``RMSE_corrected`` という別の行として足す。
    """
    state = ALState(undocked=pool(30))
    reports = run(state, make_deps(), tmp_path, cycles=1, sample_num=20)
    text = (tmp_path / "model_result_1.txt").read_text(encoding="utf-8")
    # train と test の両方に RMSE 行があるので、区分ごとに読む
    # （辞書に一括で入れると後の区分で上書きされてしまう）
    sections: dict[str, dict[str, str]] = {}
    current = ""
    for line in text.splitlines():
        if line.startswith("["):
            current = line.strip("[]")
            sections[current] = {}
        elif ": " in line and current:
            key, _, value = line.partition(": ")
            sections[current][key] = value
    values = sections["train"]
    stats = reports[0].train_stats
    assert float(values["RMSE"]) == pytest.approx(stats.mse_reported_as_rmse)
    assert float(values["RMSE_corrected"]) == pytest.approx(stats.rmse_corrected)
    assert values["RMSE"] != values["RMSE_corrected"], "平方根を取った値とは違う"


def test_model_pickle_is_a_list_of_three(tmp_path: Path) -> None:
    """``pickle`` で3モデルのリストをそのまま保存する。"""
    state = ALState(undocked=pool(30))
    report = run(state, make_deps(), tmp_path, cycles=1, sample_num=20)[0]
    path = tmp_path / "lgbm_model_1.pkl"
    assert report.trained and report.outputs["model"] == str(path)
    loaded = pickle.loads(path.read_bytes())
    assert isinstance(loaded, list)
    assert len(loaded) == 3
    assert all(hasattr(model, "predict") for model in loaded)


def test_failed_fold_keeps_previous_predictions_and_drops_stale_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """中断したサイクルを再実行して1分割だけ失敗しても、前のモデルは残す。"""
    import lightgbm as lgb
    import optuna_integration.lightgbm as tuner_lgb

    state = ALState(undocked=pool(20))
    deps = make_deps()
    run(state, deps, tmp_path, sample_num=10)
    previous = tmp_path / "lgbm_model_1.pkl"
    saved = previous.read_bytes()
    stale = tmp_path / "lgbm_model_2.pkl"
    stale.symlink_to(previous)
    predictions = {c["ID"]: (c["Predict"], c["Confidence"]) for c in state.docked + state.undocked}

    calls = 0

    def fail_second_fold(*args: Any, **kwargs: Any) -> object:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise AssertionError("Should not reach.")
        return object()

    monkeypatch.setattr(tuner_lgb, "train", fail_second_fold)
    monkeypatch.setattr(lgb, "train", lambda *a, **kw: pytest.fail("通常の学習に切り替えた"))
    deps.surrogate_factory = lambda: EnsembleSurrogate(trainer=OptunaLGBMFoldTrainer(seed=42))
    report = run(state, deps, tmp_path, cycles=2, sample_num=10)[0]
    assert calls == 3
    assert report.cycle == 2 and not report.trained
    assert report.training_failures == ["fold 1: AssertionError: Should not reach."]
    assert "model" not in report.outputs
    assert not stale.exists() and not stale.is_symlink()
    assert previous.read_bytes() == saved
    assert {c["ID"]: (c["Predict"], c["Confidence"]) for c in state.docked} == predictions
    assert deps.trace == list(CYCLE_STEPS)


def test_too_few_training_rows_remove_only_the_current_model(tmp_path: Path) -> None:
    stale = tmp_path / "lgbm_model_1.pkl"
    stale.write_bytes(b"stale")
    report = run(ALState(undocked=pool(2)), make_deps(), tmp_path)[0]
    assert not report.trained and report.training_failures
    assert "model" not in report.outputs
    assert not stale.exists()
    assert Path(report.outputs["model_result"]).is_file()


def test_nan_docking_is_excluded_from_statistics(tmp_path: Path) -> None:
    """``Docking`` が ``NaN`` の化合物は集計から除く。"""

    def dock_with_failures(compounds: Any) -> dict[str, float]:
        scores = fake_dock(compounds)
        for index, compound in enumerate(compounds):
            if index % 3 == 0:
                scores[compound["ID"]] = float("nan")
        return scores

    state = ALState(undocked=pool(30))
    reports = run(state, make_deps(dock=dock_with_failures), tmp_path, cycles=1, sample_num=20)
    n_nan = sum(1 for c in state.docked if np.isnan(c["Docking"]))
    assert n_nan > 0
    # 統計の件数は NaN を除いた数になる
    assert reports[0].train_stats.n + reports[0].test_stats.n == len(state.docked) - n_nan
    # ただし計算済み一覧からは消さない
    assert len(state.docked) == 20


# --------------------------------------------------------------------------
# 予測の伝播（手順5→6→7）
# --------------------------------------------------------------------------
def test_docked_predictions_are_overwritten_every_cycle(tmp_path: Path) -> None:
    """計算済み化合物に対しても毎サイクル予測を上書きする（3.3.7）。"""
    state = ALState(undocked=pool(30))
    deps = make_deps()
    run(state, deps, tmp_path, cycles=1, sample_num=10)
    first = [c["Predict"] for c in state.docked]
    run_cycle(
        state,
        deps,
        cycle=2,
        sample_num=10,
        min_score_cutoff=-20.0,
        max_score_cutoff=0.0,
        resultpath=str(tmp_path),
    )
    # 2サイクル目の学習データが増えているので、1サイクル目の化合物の予測も変わる
    updated = [c["Predict"] for c in state.docked[: len(first)]]
    assert updated != first, "計算済み化合物の予測が更新されていない"


def test_test_set_shares_objects_with_docked(tmp_path: Path) -> None:
    """検証用データは計算済み化合物と**同じ辞書**を指す。

    どこかで複製を作ると、手順5→6→7 の予測の伝播が静かに壊れる。
    """
    state = ALState(undocked=pool(30))
    run(state, make_deps(), tmp_path, cycles=1, sample_num=20)
    assert state.test_set, "検証用データが空"
    docked_ids = {id(c) for c in state.docked}
    for compound in state.test_set:
        assert id(compound) in docked_ids, "検証用データが複製になっている"


def test_undocked_predictions_are_updated(tmp_path: Path) -> None:
    state = ALState(undocked=pool(30))
    before = [c["Predict"] for c in state.undocked]
    run(state, make_deps(), tmp_path, cycles=1, sample_num=5)
    after = [c["Predict"] for c in state.undocked]
    assert after != before[: len(after)]


# --------------------------------------------------------------------------
# 件数とサイクル
# --------------------------------------------------------------------------
def test_first_cycle_includes_the_initial_library(tmp_path: Path) -> None:
    """1サイクル目は ``sample_num + 初期化合物リストの件数`` を計算する。"""
    state = ALState(undocked=pool(40), n_initial_library=7)
    reports = run(state, make_deps(), tmp_path, cycles=1, sample_num=10)
    assert reports[0].n_docked_now == 17


def test_dropped_compounds_are_not_docked(tmp_path: Path) -> None:
    state = ALState(undocked=pool(30))
    deps = make_deps(error_filter=drop_ids("C000", "C001", "C002"))
    reports = run(state, deps, tmp_path, cycles=1, sample_num=10)
    assert reports[0].partition.n_dropped > 0
    assert reports[0].n_docked_now < 10
    docked_ids = {c["ID"] for c in state.docked}
    base_ids = {c["ID"] for c in state.undocked}
    assert not ({"C000", "C001", "C002"} & docked_ids)
    assert not ({"C000", "C001", "C002"} & base_ids), "落ちた化合物は base に戻さない"


def test_loop_stops_when_nothing_is_left(tmp_path: Path) -> None:
    state = ALState(undocked=pool(6))
    reports = run(state, make_deps(), tmp_path, cycles=10, sample_num=5)
    assert len(reports) < 10
    assert state.undocked == []


def test_outlier_filtering_does_not_shrink_the_docked_list(tmp_path: Path) -> None:
    """外れ値の除去は学習用データにのみ適用する（3.3.5）。"""
    state = ALState(undocked=pool(30))
    reports = run(
        state,
        make_deps(),
        tmp_path,
        cycles=1,
        sample_num=20,
    )
    # 範囲を狭めると学習に使う件数は減るが、計算済み一覧は減らない
    assert len(state.docked) == 20
    assert reports[0].n_trained_on <= 20


def test_surrogate_is_rebuilt_every_cycle(tmp_path: Path) -> None:
    """毎サイクル学習し直す（study を保存して再開しない）。"""
    created: list[EnsembleSurrogate] = []

    def factory() -> EnsembleSurrogate:
        surrogate = EnsembleSurrogate(trainer=FakeFoldTrainer())
        created.append(surrogate)
        return surrogate

    state = ALState(undocked=pool(30))
    run(state, make_deps(surrogate_factory=factory), tmp_path, cycles=3, sample_num=5)
    assert len(created) == 3
    assert len({id(s) for s in created}) == 3


def test_fake_score_is_stable_across_processes() -> None:
    """偽のスコアは ``hash()`` ではなく ``sha256`` で作る。

    ``hash()`` は ``PYTHONHASHSEED`` でプロセスごとに変わるので、
    ゴールデンが実行ごとに変わってしまう。
    """
    assert fake_score("CCO") == fake_score("CCO")
    # 値そのものを固定する（別プロセスでも同じになることの担保）
    assert fake_score("CCO") == pytest.approx(-5.316, abs=1e-9)
