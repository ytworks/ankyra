"""実モデル経路の構造の検査（PLAN.md 3.3.6）。

ゴールデンテストは偽のモデルで**数値**を固定する。こちらは実物の経路が
**指定どおりの引数で呼ばれているか**を呼び出し記録で突き合わせる。

検査するもの:

- ``train_test_split(evaluated_lib, test_size=0.2, random_state=0)``
- ``KFold(n_splits=3)``（``shuffle`` を指定しない）
- params が元実装の4つ＋判断13 のつまみだけであること（``num_threads`` は入れない）
- callbacks が ``early_stopping(stopping_rounds=100, verbose=True)`` と
  ``log_evaluation(100)`` の2つだけであること
- ``optuna.logging.disable_default_handler()`` が呼ばれること
- 素の ``lightgbm.train`` ではなく **Tuner** が呼ばれること
- ``optuna_seed`` と ``time_budget`` が渡ること
- ``KFold`` に渡る順序が ``train_test_split`` の返した順序のままであること
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ankyra.al.model import (
    DEFAULT_TIME_BUDGET_S,
    EARLY_STOPPING_ROUNDS,
    LOG_EVALUATION_PERIOD,
    MODEL_NEUTRAL_KNOBS,
    N_FOLDS,
    REFERENCE_PARAMS,
    TEST_SIZE,
    TRAIN_TEST_RANDOM_STATE,
    EnsembleSurrogate,
    OptunaLGBMFoldTrainer,
    build_params,
    split_training_data,
)


# --------------------------------------------------------------------------
# 定数（仕様の値そのまま）
# --------------------------------------------------------------------------
def test_specified_constants() -> None:
    assert TEST_SIZE == 0.2
    assert TRAIN_TEST_RANDOM_STATE == 0
    assert N_FOLDS == 3
    assert EARLY_STOPPING_ROUNDS == 100
    assert LOG_EVALUATION_PERIOD == 100


def test_reference_params_are_exactly_four() -> None:
    """元実装が設定する4つ。**追加しない、変えない。**"""
    assert REFERENCE_PARAMS == {
        "boosting_type": "gbdt",
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
    }


def test_params_contain_only_the_four_and_the_measured_knobs() -> None:
    params = build_params(seed=42)
    assert set(params) == set(REFERENCE_PARAMS) | set(MODEL_NEUTRAL_KNOBS) | {"seed"}
    for key, value in REFERENCE_PARAMS.items():
        assert params[key] == value


def test_num_threads_is_not_in_params() -> None:
    """``num_threads`` は params に入れない（owner の指示）。

    スレッド数は ``OMP_NUM_THREADS`` で決める（`ankyra.threads`）。
    """
    assert "num_threads" not in build_params(seed=1)
    assert "num_threads" not in MODEL_NEUTRAL_KNOBS


def test_random_state_is_an_int_not_none() -> None:
    """``None`` にすると ``numpy.random`` のグローバル状態を消費してしまう。

    乱数の消費順序の不変条件（3.3.9-3）が壊れる。
    """
    assert isinstance(TRAIN_TEST_RANDOM_STATE, int)


# --------------------------------------------------------------------------
# train_test_split の呼び出し
# --------------------------------------------------------------------------
def test_split_uses_the_specified_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    import sklearn.model_selection as selection

    calls: list[dict[str, Any]] = []
    original = selection.train_test_split

    def recorded(*args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(selection, "train_test_split", recorded)
    records = [{"Docking": float(i)} for i in range(20)]
    split_training_data(records)

    assert len(calls) == 1
    assert calls[0] == {"test_size": TEST_SIZE, "random_state": TRAIN_TEST_RANDOM_STATE}


def test_split_returns_the_shuffled_order() -> None:
    """``train_test_split`` はシャッフルした順序で返す。

    その順序を保って ``KFold`` に渡すことが要点である（docs/model.md §5.3）。
    元の順に並べ直すと、入力の並びがそのまま分割の偏りになる。
    """
    records = [{"Docking": float(i), "ID": f"C{i:02d}"} for i in range(20)]
    train, test = split_training_data(records)
    assert len(train) == 16
    assert len(test) == 4
    ids = [r["ID"] for r in train]
    assert ids != sorted(ids), "シャッフルされた順序で返っている"


def test_split_handles_too_few_rows() -> None:
    assert split_training_data([]) == ([], [])
    one = [{"Docking": -1.0}]
    assert split_training_data(one) == (one, [])


# --------------------------------------------------------------------------
# KFold の呼び出しと順序
# --------------------------------------------------------------------------
def test_kfold_is_called_without_shuffle(monkeypatch: pytest.MonkeyPatch) -> None:
    import sklearn.model_selection as selection

    calls: list[dict[str, Any]] = []
    original = selection.KFold

    class Recorded(original):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(selection, "KFold", Recorded)

    class Trainer:
        name = "probe"

        def train_fold(self, xf: Any, yf: Any, xv: Any, yv: Any) -> Any:
            class Model:
                def predict(self, data: Any) -> Any:
                    return np.zeros(len(data))

            return Model()

    surrogate = EnsembleSurrogate(trainer=Trainer())
    surrogate.fit(np.random.RandomState(0).rand(12, 4), np.arange(12, dtype=np.float64))

    assert calls == [{"n_splits": N_FOLDS}], "shuffle を指定していない"


def test_kfold_receives_rows_in_the_given_order() -> None:
    """``fit`` は渡された順序をそのまま使う（並べ直さない）。"""
    seen: list[list[float]] = []

    class Trainer:
        name = "probe"

        def train_fold(self, xf: Any, yf: Any, xv: Any, yv: Any) -> Any:
            seen.append([float(v) for v in yv])

            class Model:
                def predict(self, data: Any) -> Any:
                    return np.zeros(len(data))

            return Model()

    surrogate = EnsembleSurrogate(trainer=Trainer())
    targets = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    surrogate.fit(np.eye(6), targets)

    # KFold(3) は連続した塊に切る。並べ直していなければこうなる
    assert seen == [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]


# --------------------------------------------------------------------------
# Tuner の呼び出し
# --------------------------------------------------------------------------
def test_tuner_is_called_with_the_specified_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**素の lightgbm.train ではなく Tuner を呼ぶこと**を含めて確かめる。"""
    import lightgbm as lgb
    import optuna
    import optuna_integration.lightgbm as tuner_lgb

    recorded: dict[str, Any] = {}
    plain_called = []
    handler_disabled = []

    def fake_tuner_train(params: Any, train_set: Any, **kwargs: Any) -> Any:
        recorded["params"] = dict(params)
        recorded["kwargs"] = kwargs

        class Booster:
            def predict(self, data: Any) -> Any:
                return np.zeros(len(data))

        return Booster()

    monkeypatch.setattr(tuner_lgb, "train", fake_tuner_train)
    monkeypatch.setattr(lgb, "train", lambda *a, **k: plain_called.append(1))
    monkeypatch.setattr(
        optuna.logging, "disable_default_handler", lambda: handler_disabled.append(1)
    )

    trainer = OptunaLGBMFoldTrainer(seed=42)
    trainer.train_fold(np.eye(4), np.arange(4.0), np.eye(2), np.arange(2.0))

    # 素の lightgbm.train に置き換えていないこと
    assert plain_called == [], "素の lightgbm.train を呼んでいる"
    # optuna.logging.disable_default_handler() を呼ぶこと（3.3.6）
    assert handler_disabled, "disable_default_handler() を呼んでいない"

    # params は元実装の4つ＋つまみ＋seed だけ
    assert set(recorded["params"]) == set(REFERENCE_PARAMS) | set(MODEL_NEUTRAL_KNOBS) | {"seed"}

    kwargs = recorded["kwargs"]
    assert kwargs["optuna_seed"] == 42
    assert kwargs["time_budget"] == DEFAULT_TIME_BUDGET_S
    assert kwargs["show_progress_bar"] is False
    assert "study" in kwargs, "試行回数を数えるために study を渡す"

    # callbacks は2つだけ
    callbacks = kwargs["callbacks"]
    assert len(callbacks) == 2
    names = [getattr(cb, "__name__", type(cb).__name__) for cb in callbacks]
    assert any("early_stopping" in name or "Early" in name for name in names), names


def test_early_stopping_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """``early_stopping(stopping_rounds=100, verbose=True)`` と ``log_evaluation(100)``。"""
    import lightgbm as lgb
    import optuna_integration.lightgbm as tuner_lgb

    early_args: list[dict[str, Any]] = []
    log_args: list[tuple[Any, ...]] = []
    original_early = lgb.early_stopping
    original_log = lgb.log_evaluation

    def recorded_early(**kwargs: Any) -> Any:
        early_args.append(dict(kwargs))
        return original_early(**kwargs)

    def recorded_log(*args: Any, **kwargs: Any) -> Any:
        log_args.append(args)
        return original_log(*args, **kwargs)

    monkeypatch.setattr(lgb, "early_stopping", recorded_early)
    monkeypatch.setattr(lgb, "log_evaluation", recorded_log)

    class Booster:
        def predict(self, data: Any) -> Any:
            return np.zeros(len(data))

    monkeypatch.setattr(tuner_lgb, "train", lambda *a, **k: Booster())

    OptunaLGBMFoldTrainer(seed=1).train_fold(np.eye(4), np.arange(4.0), np.eye(2), np.arange(2.0))

    assert early_args == [{"stopping_rounds": EARLY_STOPPING_ROUNDS, "verbose": True}]
    assert log_args == [(LOG_EVALUATION_PERIOD,)]


def test_tuner_output_goes_to_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """callbacks の出力が標準出力を汚さないこと。

    ``--json`` のときは標準出力が1個の JSON だけでなければならない（PLAN.md 6.2）。
    3.3.6 が要求する ``verbose=True`` の出力は print で標準出力に出るので、
    出力先を標準エラー出力に移している。
    """
    import optuna_integration.lightgbm as tuner_lgb

    class Booster:
        def predict(self, data: Any) -> Any:
            return np.zeros(len(data))

    def noisy_train(*args: Any, **kwargs: Any) -> Any:
        print("Training until validation scores don't improve for 100 rounds")
        return Booster()

    monkeypatch.setattr(tuner_lgb, "train", noisy_train)
    capsys.readouterr()
    OptunaLGBMFoldTrainer(seed=1).train_fold(np.eye(4), np.arange(4.0), np.eye(2), np.arange(2.0))
    captured = capsys.readouterr()
    assert captured.out == "", f"標準出力に漏れている: {captured.out!r}"
    assert "Training until" in captured.err


# --------------------------------------------------------------------------
# 集約（平均と標準偏差）
# --------------------------------------------------------------------------
def test_predictions_are_mean_and_population_std() -> None:
    """``Predict`` は平均、``Confidence`` は母標準偏差（ddof=0）。"""

    class Trainer:
        def __init__(self) -> None:
            self.name = "probe"
            self.offsets = iter([1.0, 2.0, 6.0])

        def train_fold(self, xf: Any, yf: Any, xv: Any, yv: Any) -> Any:
            offset = next(self.offsets)

            class Model:
                def predict(self, data: Any) -> Any:
                    return np.full(len(data), offset)

            return Model()

    surrogate = EnsembleSurrogate(trainer=Trainer())
    surrogate.fit(np.eye(6), np.arange(6.0))
    mean, spread = surrogate.predict(np.eye(2))
    assert mean[0] == pytest.approx(3.0)
    # ddof=0 の標準偏差（ddof=1 なら 2.6458）
    assert spread[0] == pytest.approx(np.std([1.0, 2.0, 6.0]))
    assert spread[0] == pytest.approx(2.1602468994692865)


def test_predict_without_models_raises() -> None:
    surrogate = EnsembleSurrogate(trainer=OptunaLGBMFoldTrainer())
    with pytest.raises(RuntimeError, match="学習していない"):
        surrogate.predict(np.eye(2))


@pytest.mark.parametrize(
    ("budget", "elapsed", "fired"),
    [(21600, 0.5, False), (10, 10, True), (10, 11, True), (None, 50000, False)],
)
def test_budget_requires_an_elapsed_deadline(
    monkeypatch: pytest.MonkeyPatch, budget: int | None, elapsed: float, fired: bool
) -> None:
    import optuna_integration.lightgbm as tuner_lgb

    from ankyra.al import model

    # 試行数が少なくても、上限に達していないときは警告しない。
    times = iter([7.0, 7.0 + elapsed])
    monkeypatch.setattr(model, "monotonic", lambda: next(times))
    monkeypatch.setattr(tuner_lgb, "train", lambda *args, **kwargs: object())
    trainer = OptunaLGBMFoldTrainer(seed=42, time_budget_s=budget)
    trainer.train_fold(np.eye(4), np.arange(4.0), np.eye(2), np.arange(2.0))
    assert trainer.trials_per_fold == [0]
    assert trainer.budget_fired is fired
