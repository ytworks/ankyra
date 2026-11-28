# 予測モデル（LightGBM アンサンブル）の検証済み仕様

このファイルは**実機で確認した事実だけ**を書く。推測は書かない。
`PLAN.md` 3.3.6 が仕様の出典であり、ここはその実装に必要な実測値と、
社内の既存実装（`ytworks/admetus`）から取り入れた知見の記録である。

| | |
|---|---|
| 確認日 | 2026-11-28 |
| 版 | optuna 5.1.0 / optuna-integration 5.1.0 / lightgbm 4.7.0 / scikit-learn 1.9.1 / numpy 2.5.5 |
| 確認ホスト | Ubuntu 24.04.4 / Python 3.12.3 / 64物理コア |
| 参照した既存実装 | `ytworks/admetus` @ `e8ede3d`、`src/admetus/train/tuning.py` ほか（オーナーの指示により参照） |

---

## 1. import 経路

```python
import optuna_integration.lightgbm as lgb_tuner  # これを使う
```

- optuna 5.1.0 にも `optuna/integration/lightgbm.py` は存在するが、中身は
  `optuna_integration.lightgbm` への**委譲シム**で、import すると `FutureWarning`
  を出す（4.9.0 で deprecated、6.0.0 で削除予定）。
- `optuna-integration` 5.1.0 は `optuna_integration*` のみを配布する
  （`optuna/integration/` の shim は 4.0.0 以降どの版にも無い）。
- 本ツールは `pyproject.toml` の `filterwarnings` で、自分の名前空間から出る
  `FutureWarning` をエラーにしている。誤って古い経路を使ったら気づけるようにするため。

`optuna` は**できるだけ最新を使う**方針である。`uv.lock` は「その時点で解決した最新」を
記録しているだけで、`uv lock --upgrade` で上げられる。

## 2. `train()` が受け取れる引数（実測）

`optuna_integration.lightgbm.train` の引数は次のとおり。`LightGBMTuner` クラスに
切り替えなくても、3.3.6 の `lgb.train` の形のまま必要なものを渡せる。

```
params, train_set, num_boost_round=1000, valid_sets=None, valid_names=None,
feval=None, feature_name=None, categorical_feature=None,
keep_training_booster=False, callbacks=None, time_budget=None, sample_size=None,
study=None, optuna_callbacks=None, model_dir=None, show_progress_bar=True,
optuna_seed=None
```

## 3. 実測した事実

### 3.1 `optuna_seed` が無いと数値は再現しない

同じ環境・同じ版・同じデータで2回走らせた結果。

| | 2回の予測が完全一致するか | 予測値の最大差 |
|---|---|---|
| `optuna_seed` を渡さない | **一致しない** | **0.202**（スコアとして無視できない大きさ） |
| `optuna_seed=0` を渡す | **完全に一致** | 0.000 |

理由は `LightGBMTuner` が作る study のサンプラが、シードを与えないと実行ごとに
別の乱数列を使うため。**`optuna_seed` を渡すことはオーナーの承認済み**であり、
シード値は `run_manifest.json` に記録する。

### 3.2 3.3.6 の学習経路はグローバル乱数を一切消費しない

`numpy.random` の状態を**全体（鍵配列と位置とガウス用キャッシュ）のハッシュ**で
追跡し、各区切りで比較した結果。

| 区切り | numpy の状態 | Python の `random` |
|---|---|---|
| 開始 | 基準 | 基準 |
| `train_test_split(test_size=0.2, random_state=0)` の後 | 変化なし | 変化なし |
| `KFold(n_splits=3).split` の後 | 変化なし | 変化なし |
| Tuner を3 fold 走らせた後 | 変化なし | 変化なし |
| 自分で `np.random.rand()` を1回引いた後 | **変化あり** | 変化なし |

**これは重要な帰結を持つ。**

- `PLAN.md` 6.2 の「`--seed` 指定時は結果が再現する」と、3.3.1 / 3.3.3 の
  「`numpy.random` のグローバル状態を使う」は**衝突しない。**
  `optuna_seed` を固定すれば、グローバル乱数を仕様どおり使ったまま能動学習全体が再現する。
- 3.3.9-3 の乱数消費順序の検査は、実モデル経路でも第三者の混入を心配せずに書ける。
- 以前 `docs/cli.md` に書いていた「Tuner が同じグローバル乱数状態から乱数を引くので
  `--seed` では再現しない」という記述は**事実として誤りだった**。訂正済み。

### 3.3 試行回数と所要時間

- Tuner は5段階の逐次探索で、**1 fold あたり約65〜68試行**
  （`num_leaves` 20、`lambda_l1`/`lambda_l2` 20、`feature_fraction` 13、
  `bagging_fraction`+`bagging_freq` 10、`min_child_samples` 5）。
- 3.3.6 は `KFold(n_splits=3)` なので **1サイクルで約204試行**。
- 化合物120件・64ビットという極小のデータでも、`time_budget` を与えないと
  **十数分以上**かかる（打ち切らずに走らせて確認）。実データではこれよりはるかに重い。

→ ゴールデンテストで実モデルの数値を正解として固定するのは、所要時間の点でも
   optuna を上げるたびに作り直す点でも成り立たない。**ゴールデンテストは
   「偽のモデル」（フィンガープリントから決まった式で `Predict` と `Confidence` を
   返すテスト専用の部品）を使う**（オーナーの決定）。実モデル経路は別テストで、
   呼び出しの形と出力の形を検査して担保する。

### 3.4 LightGBM の学習はスレッド数に依存しない

`num_threads` を 1 / 2 / 8 / 32 / 既定（全コア = このホストでは128）に変えて、
同じデータ・同じパラメータで `lightgbm.train` を走らせた結果、
**予測は全て完全に一致した**（最大差 0.000、`best_iteration` も同じ）。

→ 同じ版・同じ `optuna_seed` なら、**コア数の違う機械の間でも数値は一致する。**
   CI と手元と Docker の間で数値が変わる心配は要らない。

### 3.5 `time_budget` は再現性を壊す（渡さない理由）

`time_budget` を渡して探索を打ち切ると、**打ち切りまでに終わる試行数が機械の速さで
変わる**ため、結果が機械に依存するようになる。実測では、`time_budget=8` を与えた
うえでスレッド数だけを変えたとき、予測の最大差が **1.148** に達した
（§3.4 のとおり学習そのものはスレッド数に依存しないので、差の原因は
打ち切り位置の違いしかない）。負荷の高い機械で走らせただけでも結果が変わる。

→ **`time_budget` は渡さない。** これは 3.3.6 の文面どおりであり、かつ
   §3.2 と §3.4 で得た再現性を保てる唯一の選択である。
   所要時間に上限を置きたい場合は、それが「再現性を明示的に捨てる操作」であることを
   利用者に伝えたうえでの任意指定にするしかない。

---

## 4. 既存実装（ADMETUS）から取り入れる知見

同じ組織の、同じ `optuna_integration.lightgbm` を使う実装から得たもの。
**挙動ではなく、落とし穴の回避方法を取り入れる。**

### 4.1 fold ごとに Tuner を1回走らせる

`LightGBMTunerCV` を1回走らせる形にはしない。ADMETUS の記述:

> It replaces a single `LightGBMTunerCV` run across all folds, which tuned one
> parameter set against the pooled fold score and then needed a separate fit.
> That is a different search over a different objective, and it was not what was asked for.

3.3.6 も「3分割ぶんの3モデルをアンサンブルとして保持する」であり、同じ形である。
fold ごとに自分のパラメータと自分の早期終了点を持つ。

### 4.2 `LightGBMTuner` は探索の途中で例外を投げることがある

`AssertionError: Should not reach.` が逐次探索の内部から出ることがある。
Tuner が諦めても計算全体を落としてはいけない。

### 4.3 復旧するときは `tuner.best_params` から取る

Tuner は**各段の勝者を累積して** `best_params` に持つ。一方 study の
`trial.params` には**その試行が変えた段の値しか入らない。**
study から読むと最終段以外の選択が失われる。ADMETUS の実測では、
`feature_fraction=0.6` を落として再構築した結果、検証誤差が 14.96% → 17.32% に悪化した。

### 4.4 `model_dir` を渡さないと booster を受け取れないことがある

Tuner は最良試行の booster を、置き場所を与えないとメモリにしか持たない。
中断して再開した study には記憶が無いので `get_best_booster()` が失敗する。

### 4.5 予測の集約は母標準偏差（ddof=0）

ADMETUS は `stacked.mean(axis=1)` と `stacked.std(axis=1)`（numpy の既定 = ddof=0）、
別の箇所では明示的に `std(ddof=0)` を使っている。
→ `PLAN.md` §4.4 項目2（`Confidence` は ddof=0）は、推測ではなく既存実装の裏付けを得た。
（なお ADMETUS は「fold 間のばらつき」という別の量には `ddof=1` を使っている。
本ツールの `Confidence` は予測のばらつきなので ddof=0 側である。）

### 4.6 LightGBM の import は OpenMP ランタイムを要求する

LightGBM の wheel は同梱していない OpenMP ランタイムにリンクしている
（Linux は `libgomp.so.1`、macOS は `libomp`）。pip / uv は何も言わずに入れ、
**失敗するのは最初の import のとき**で、しかも何をすればよいか分からない
dlopen のエラーになる。

→ 本ツールの `doctor` は、版が取れるだけで OK と報告しないよう、
**実際に import して確かめる**。失敗が OpenMP に見えるときは
`apt-get install -y libgomp1` を `hint` に出す。Docker の cpu / gpu イメージにも
このランタイムを入れる（段階8）。

---

## 5. ADMETUS から**取り入れないもの**

ADMETUS は別の目的（ADMET 予測）の道具であり、3.3.6 の不変条件とは違う設定を使う。
次のものは取り入れない。取り入れると 3.3.6 を変えてしまう。

| ADMETUS が設定しているもの | 本ツールでは |
|---|---|
| `learning_rate`、`scale_pos_weight`、`feature_pre_filter`、`num_threads`、評価指標の切り替え | **params は3.3.6 の4つだけ**（`boosting_type` / `objective` / `metric` / `verbosity`） |
| `early_stopping(50)` | **`early_stopping(stopping_rounds=100, verbose=True)`**（3.3.6 の指定） |
| `num_boost_round=1000` を明示 | `train()` の既定（同じ 1000）に任せる |
| 列の事前刈り込み（`admetus.train.prune`） | **しない**。特徴量は Morgan FP のみ（3.3.2） |
| 足場（scaffold）で分けた分割 | **しない**。`KFold(n_splits=3)`、shuffle 指定なし（3.3.6） |
| study を SQLite に保存して再開する | **しない**。能動学習は毎サイクル学習し直す |

---

## 6. `train()` に渡す引数の決定

3.3.6 に書かれていない引数は、原則として渡さない。例外は `optuna_seed` だけである。

| 引数 | 渡すか | 理由 |
|---|---|---|
| `optuna_seed` | **渡す** | オーナーの承認済み。これが無いと同じ環境でも数値が毎回変わる（§3.1）。渡せば能動学習全体が再現する（§3.2・§3.4）。値は `run_manifest.json` に記録する |
| `time_budget` | **渡さない** | 渡すと結果が機械の速さに依存し、再現性が壊れる（§3.5） |
| `num_boost_round` | 渡さない | `train()` の既定 1000 に任せる |
| `study` / `optuna_callbacks` | 渡さない | 能動学習は毎サイクル学習し直すので、study を保存して再開する必要が無い |
| `show_progress_bar` | **`False` を渡す** | 進捗バーは出さないという規約（PLAN.md 6.2）。既定が `True` なので明示的に止める必要がある |
| `model_dir` | 段階7で判断 | §4.4 の失敗（`get_best_booster()` が booster を返せない）を避けるためだが、中間ファイルの置き場所が増える。まず渡さずに安定するかを確かめ、失敗したらそのときに相談する |

`show_progress_bar=False` は数値に影響しないので、規約を満たすために渡す。
`optuna.logging.disable_default_handler()` は 3.3.6 の指定どおり呼ぶ。
