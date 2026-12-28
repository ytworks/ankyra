"""予測モデル（PLAN.md 3.3.6）。**学習方式とパラメータチューニング方式を変えない。**

固定されているもの:

- ``train_test_split(evaluated_lib, test_size=0.2, random_state=0)``
- 学習側を ``KFold(n_splits=3)`` で分割（``shuffle`` は指定しない）
- 各 fold を **Optuna の LightGBM Tuner** で学習（素の ``lightgbm.train`` に置き換えない）
- params は元実装の4つ＋「モデルを変えないと実測で確かめたつまみ」（判断13）
- callbacks は ``early_stopping(stopping_rounds=100, verbose=True)`` と ``log_evaluation(100)``
- 3モデルをアンサンブルとして保持
- 予測は3モデルの**平均**を ``Predict``、**標準偏差**を ``Confidence``
- ``optuna.logging.disable_default_handler()`` を呼ぶ
- ``pickle`` で3モデルのリストをそのまま保存

**`KFold` には `train_test_split` が返した順序のまま渡す。**
`train_test_split` はシャッフルした順序で返し、`KFold` は shuffle 指定なしで
連続した塊に切るため、元の行順に並べ直すと入力ファイルの並びがそのまま
分割の偏りになる（`docs/model.md` §5.3。社内の既存実装ではこれを間違えて
held-out の ROC-AUC が 0.5121 まで落ちた事例が記録されている）。

**差し替え口は fold の学習だけである。** テストは :class:`FoldTrainer` を
差し替えるので、分割・KFold・平均/標準偏差・pickle の形は本番と同じ経路を通る。
そこが仕様の要であり、テストでも本物を通す必要がある。
"""

from __future__ import annotations

import contextlib
import pickle
import sys
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np

from ankyra.logging_setup import get_logger

log = get_logger("al.model")

#: 検証用に取り分ける割合（PLAN.md 3.3.6）。
TEST_SIZE: Final[float] = 0.2

#: ``train_test_split`` の乱数シード。**int のまま固定する。**
#: ``None`` にすると ``numpy.random`` のグローバル状態を消費し、
#: 乱数の消費順序の不変条件（3.3.9-3）が壊れる。
TRAIN_TEST_RANDOM_STATE: Final[int] = 0

#: 分割数（PLAN.md 3.3.6）。アンサンブルのモデル数でもある。
N_FOLDS: Final[int] = 3

#: 早期終了の条件（PLAN.md 3.3.6）。
EARLY_STOPPING_ROUNDS: Final[int] = 100

#: 評価の記録間隔（PLAN.md 3.3.6）。
LOG_EVALUATION_PERIOD: Final[int] = 100

#: 元実装が設定する4つ（PLAN.md 3.3.6）。**追加しない、変えない。**
REFERENCE_PARAMS: Final[dict[str, Any]] = {
    "boosting_type": "gbdt",
    "objective": "regression",
    "metric": "rmse",
    "verbosity": -1,
}

#: 判断13 で足す「モデルを変えないと実測で確かめたつまみ」。
#: 予測がビット単位で変わらないことを確認してある（docs/model.md §5.1）。
#: ``num_threads`` は入れない。スレッド数は ``OMP_NUM_THREADS`` で決める（§3.6）。
MODEL_NEUTRAL_KNOBS: Final[dict[str, Any]] = {
    # Morgan FP は 0/1 なので2つの箱で損失なく収まる。既定の255はメモリだけ食う
    "max_bin": 2,
    # スレッド数が違う機械の間でもビット単位で一致させる
    "deterministic": True,
    "force_row_wise": True,
}

#: 探索の上限（判断14）。発火しない安全網として置く。
DEFAULT_TIME_BUDGET_S: Final[int] = 21600

#: Tuner が1 fold で回す試行回数の実測値。上限到達の判定には使わない。
MEASURED_TRIALS_PER_FOLD: Final[int] = 65


@runtime_checkable
class FoldModel(Protocol):
    """1 fold ぶんのモデル。``lightgbm.Booster`` がそのまま満たす。"""

    def predict(self, data: Any) -> Any: ...


@runtime_checkable
class FoldTrainer(Protocol):
    """1 fold を学習する差し替え口。**ここだけが差し替え対象である。**"""

    name: str

    def train_fold(self, x_fit: Any, y_fit: Any, x_valid: Any, y_valid: Any) -> FoldModel: ...


def build_params(seed: int | None = None) -> dict[str, Any]:
    """LightGBM に渡す params。元実装の4つ＋判断13 のつまみ。"""
    params = {**REFERENCE_PARAMS, **MODEL_NEUTRAL_KNOBS}
    if seed is not None:
        # 元実装は LightGBM に任せているが、コマンドラインが再現性を約束している
        params["seed"] = int(seed)
    return params


@dataclass
class OptunaLGBMFoldTrainer:
    """3.3.6 の学習方式そのまま。**optuna と lightgbm を import する唯一の場所。**"""

    seed: int | None = None
    time_budget_s: int | None = DEFAULT_TIME_BUDGET_S
    name: str = "optuna-lgbm"
    #: fold ごとの完了試行回数。
    trials_per_fold: list[int] = field(default_factory=list)
    #: 上限が発火したとみられる fold があったか。
    budget_fired: bool = False

    def train_fold(self, x_fit: Any, y_fit: Any, x_valid: Any, y_valid: Any) -> FoldModel:
        """1 fold を LightGBM Tuner で学習する。"""
        import lightgbm as lgb
        import optuna
        import optuna_integration.lightgbm as tuner_lgb

        # 3.3.6 の指定
        optuna.logging.disable_default_handler()
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # 試行回数を数えるために study を自分で作る。
        # この指定だけでは探索の決定性を保証しない（docs/model.md §3.7）。
        study = optuna.create_study(
            direction="minimize",  # metric は rmse なので小さいほど良い
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )

        # **callbacks の出力先を標準エラー出力に向ける。**
        # 3.3.6 は early_stopping(verbose=True) と log_evaluation(100) を要求しており、
        # これらは print で標準出力に書く。`--json` のときは標準出力が1個の JSON
        # だけでなければならない（PLAN.md 6.2）ので、そのままでは出力が壊れる。
        # callbacks の指定は変えず、出力先だけを移す（数値は変わらない）。
        with contextlib.redirect_stdout(sys.stderr):
            started = monotonic()
            booster = tuner_lgb.train(
                build_params(self.seed),
                lgb.Dataset(x_fit, label=y_fit),
                valid_sets=[lgb.Dataset(x_valid, label=y_valid)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=True),
                    lgb.log_evaluation(LOG_EVALUATION_PERIOD),
                ],
                study=study,
                optuna_seed=self.seed,
                time_budget=self.time_budget_s,
                show_progress_bar=False,
            )

        elapsed = monotonic() - started
        # Tuner の戻り値は型情報を持たないので、ここで protocol に合わせて受け直す
        model: FoldModel = booster
        completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        self.trials_per_fold.append(completed)
        if self.time_budget_s is not None and elapsed >= self.time_budget_s:
            self.budget_fired = True
            log.warning(
                "探索が時間上限に達した（%.2f 秒、上限 %d 秒、%d 試行）。打ち切られた可能性がある",
                elapsed,
                self.time_budget_s,
                completed,
                extra={
                    "n_trials": completed,
                    "elapsed_s": elapsed,
                    "time_budget_s": self.time_budget_s,
                },
            )
        return model


@dataclass
class EnsembleSurrogate:
    """3モデルのアンサンブル。分割と集約は**常に本番と同じ経路**を通る。"""

    trainer: FoldTrainer
    n_folds: int = N_FOLDS
    models: list[FoldModel] = field(default_factory=list)
    #: 学習に失敗した fold の理由。出力に残して利用者に知らせる。
    failures: list[str] = field(default_factory=list)

    def fit(self, x: Any, y: Any) -> bool:
        """``KFold(n_splits=3)`` で3モデルを学習する。

        渡された ``x`` / ``y`` の**順序をそのまま使う**。
        並べ直してはいけない（モジュールの docstring 参照）。

        Returns:
            学習したかどうか。学習データが分割数に足りないときは ``False``。

        **学習データが ``n_folds`` 件未満のときは学習しない。**
        ``KFold(n_splits=3)`` は2件以下では例外になる。3.3.6 はこの場合を
        規定していないが、最初のサイクルでは計算済み化合物が数件しかないので
        必ず通る道である。例外で止めるのではなく、学習を飛ばして警告を出し、
        予測値は前のサイクルのまま残す（サイクル自体は完走させる）。
        """
        from sklearn.model_selection import KFold

        self.models = []
        self.failures = []
        n_rows = len(y)
        if n_rows < self.n_folds:
            log.warning(
                "学習データが %d 件しかないので、%d 分割の学習を飛ばす。"
                "予測値は前のサイクルのまま残る",
                n_rows,
                self.n_folds,
                extra={"n_rows": n_rows, "n_folds": self.n_folds},
            )
            self.failures.append(f"学習データが {n_rows} 件しかない（{self.n_folds} 分割できない）")
            return False

        folds = KFold(n_splits=self.n_folds)  # shuffle は指定しない
        trained: list[FoldModel] = []
        for fold_number, (fit_index, valid_index) in enumerate(folds.split(x)):
            try:
                trained.append(
                    self.trainer.train_fold(
                        x[fit_index], y[fit_index], x[valid_index], y[valid_index]
                    )
                )
            except Exception as exc:
                # **1 fold の失敗で能動学習全体を落としてはいけない。**
                # 計算済み化合物が少ないサイクルでは、LightGBM が
                # `Check failed: (num_data) > (0)` で失敗することが実際にある
                # （既定の min_data_in_leaf に対して行数が足りない）。
                # 社内の既存実装も「Tuner が諦めても計算全体を持っていかせない」
                # 方針を採っている（docs/model.md §4.2）。
                self.failures.append(f"fold {fold_number}: {type(exc).__name__}: {exc}")
                log.warning(
                    "fold %d の学習が失敗した: %s: %s",
                    fold_number,
                    type(exc).__name__,
                    exc,
                    extra={"fold": fold_number, "error": str(exc)},
                )

        if len(trained) < self.n_folds:
            # **一部だけ成功した状態では使わない。** モデル数が変わると
            # Confidence（標準偏差）の意味が変わってしまうので、
            # 3つ揃わなければ「学習しなかった」として扱う。
            log.warning(
                "%d / %d fold しか学習できなかったので、このサイクルは学習しない。"
                "予測値は前のサイクルのまま残る",
                len(trained),
                self.n_folds,
                extra={"n_trained": len(trained), "n_folds": self.n_folds},
            )
            self.models = []
            return False
        self.models = trained
        log.info(
            "%d モデルを学習した（%s）",
            len(self.models),
            self.trainer.name,
            extra={"n_models": len(self.models), "trainer": self.trainer.name},
        )
        return True

    def predict(self, x: Any) -> tuple[Any, Any]:
        """3モデルの**平均**と**標準偏差**を返す。

        標準偏差は numpy の既定（ddof=0、母標準偏差）。社内の既存実装も
        予測のばらつきには ddof=0 を使っている（docs/model.md §4.5）。
        """
        if not self.models:
            raise RuntimeError("学習していないモデルで予測しようとした")
        stacked = np.stack([model.predict(x) for model in self.models])
        return stacked.mean(axis=0), stacked.std(axis=0)

    def save(self, path: str) -> None:
        """``pickle`` で**3モデルのリストをそのまま**保存する（PLAN.md 3.3.6）。"""
        from ankyra.io.atomic import atomic_write_bytes

        atomic_write_bytes(path, pickle.dumps(self.models))


def split_training_data(evaluated: list[Any]) -> tuple[list[Any], list[Any]]:
    """学習用と検証用に分ける（PLAN.md 3.3.6）。

    ``train_test_split(evaluated_lib, test_size=0.2, random_state=0)``。

    **返ってきた順序をそのまま使う。** `train_test_split` はシャッフルした順序で
    返し、次段の `KFold` は shuffle 指定なしで連続した塊に切るので、
    元の順に並べ直すと分割が入力ファイルの並びに偏る。
    """
    from sklearn.model_selection import train_test_split

    if len(evaluated) < 2:
        # 分割できないので全部を学習に使う（検証用は空）
        return list(evaluated), []
    train, test = train_test_split(
        list(evaluated), test_size=TEST_SIZE, random_state=TRAIN_TEST_RANDOM_STATE
    )
    return list(train), list(test)


def training_subset(docked: list[Any], *, min_cutoff: float, max_cutoff: float) -> list[Any]:
    """外れ値を除いた学習用データ（PLAN.md 3.3.5）。

    ``min_cutoff < Docking < max_cutoff`` の**厳密不等号**。両端は含めない。
    除去は学習用データにのみ適用し、**計算済み化合物の一覧からは消さない。**
    """
    return [compound for compound in docked if min_cutoff < compound["Docking"] < max_cutoff]


__all__ = [
    "DEFAULT_TIME_BUDGET_S",
    "EARLY_STOPPING_ROUNDS",
    "LOG_EVALUATION_PERIOD",
    "MEASURED_TRIALS_PER_FOLD",
    "MODEL_NEUTRAL_KNOBS",
    "N_FOLDS",
    "REFERENCE_PARAMS",
    "TEST_SIZE",
    "TRAIN_TEST_RANDOM_STATE",
    "EnsembleSurrogate",
    "FoldModel",
    "FoldTrainer",
    "OptunaLGBMFoldTrainer",
    "build_params",
    "split_training_data",
    "training_subset",
]
