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

**この測定が言えること／言えないこと。**

- 3.3.9-3 の乱数消費順序の検査は、実モデル経路でも第三者の混入を心配せずに書ける。
  本ツールが引く2箇所以外に消費者がいない。
- 以前 `docs/cli.md` に書いていた「Tuner が同じグローバル乱数状態から乱数を引くので
  `--seed` では再現しない」という**理由**は誤りだった。Tuner は乱数を消費しない。
- **ただし「だから再現する」とは言えない。** 乱数を消費しないことと決定的である
  ことは別で、ここを混同していた。実測では、入力と乱数状態が完全に同じでも
  Tuner は別のハイパーパラメータを選ぶ（§3.8）。
  したがって `PLAN.md` 6.2 の「`--seed` 指定時は結果が再現する」が成り立つのは
  **ドッキングのスコアまで**である（`docs/cli.md` §3.1 の表が正）。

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

### 3.5 `time_budget` は「発火しない安全網」として渡す

オーナーの指示により、**`time_budget` も1時間以上に設定する**。
ここで区別が要る。

**既定値は fold ごとに 21600 秒（6時間）とする。** 当初は 3600 秒（1時間）にしていたが、
オーナーから「スクリーニングが進むと再学習で3時間以上かかることもあった」という
実績を聞いた。能動学習は計算済み化合物が増えるほど学習が重くなるので、後半のサイクルでは
1サイクル3時間を超える。1 fold あたり1時間の上限では**後半で確実に発火してしまい**、
「上限は置くが発火させない」という方針が成立しない。上限は異常な停止を止める安全網
であって通常の所要時間を縛るものではないので、観測された最悪値より桁で余裕を取る。

**上限が発火しない限り、渡しても結果は変わらない。** 探索が 0.4 秒で終わる小さな
データで、`time_budget` を渡さない場合・`3600` の場合・`7200` の場合を比べたところ、
予測は**ビット単位で完全に一致**した（最大差 0.000）。

**上限が発火すると、結果は機械の速さに依存する。** `time_budget=8` を与えて
上限が実際に効いている状態でスレッド数だけを変えたときは、予測の最大差が
**1.148** に達した（§3.4 のとおり学習そのものはスレッド数に依存しないので、
差の原因は打ち切り位置の違いしかない）。

→ したがって方針は「**上限は置くが、発火させない**」である。
   そのうえで、**発火したかどうかを検出して記録する**（§3.7）。黙って打ち切られて
   「再現しない」状態になるのが最悪なので、発火したら警告を出し、出力に残す。

1 fold あたり 21600 秒なので、`KFold(n_splits=3)` の1サイクルの上限は最大で
3×21600 秒＝18時間になる。これは「普通には絶対に届かない値」として選んでいる。

**確認した結果（段階7）**: オーナーが見た「3時間以上」は、§3.6 のスレッド数の崖を
含んでいたと考えられる。崖は**行数が増えるほど悪化する**（全コアのまま 500 / 2000 / 8000 行で
105 / 218 / 527 秒。「大きなデータでは多スレッドの費用が償却される」という当初の予想は
外れていた）。一方 `OMP_NUM_THREADS=8` では同じ規模が 1 秒未満で終わる。

→ **`OMP_NUM_THREADS` を設定した状態では、21600 秒の上限は実データの規模でも発火しない。**
   既定値は 21600 秒のまま確定する。崖に落ちた状態なら 1 fold で5時間級になるので、
   オーナーの実績値（3時間以上）とも整合する。

### 3.6 スレッド数を設定しないと学習が約2000倍遅くなる（**最重要の実測値**）

3.3.6 の params には `num_threads` が無いので、設定しなければ LightGBM は
全コアを使う。この機械（64物理コア / 128論理）で1回の学習（800行×512列、200ラウンド）
を測った結果:

| `num_threads` | 所要時間 |
|---|---|
| 1 | 0.13 秒 |
| 4 | 0.24 秒 |
| 16 | 0.23 秒 |
| 64 | 0.53 秒 |
| 128 | **248.79 秒** |
| 既定（設定しない = 全コア） | **272.69 秒** |

**全コアは1スレッドより約2000倍遅い。** 論理コア数（128）まで使うと崖のように
落ちる。原因は、この規模のデータでは OpenMP の同期の費用が計算そのものを
圧倒するためと考えられる（2ソケット構成であることも効いている可能性がある）。

この1点が、それまでの測定の挙動を全て説明する。試行回数は 1 fold あたり **65**
（実測）なので、全コアのままだと 1 fold に 65×272 秒 ≒ **5時間**かかる。
最初に流した3 fold の測定が15分以上かかったのも、別の測定が50分で打ち切られたのも
これが理由だった。

#### Tuner は `num_threads` を設定しない（確認済み）

「自動チューニングが勝手に設定してくれるのではないか」という疑問は自然だが、**しない。**

- `optuna_integration.lightgbm` のソースに `num_threads` / `n_jobs` / `nthread` は
  **一度も現れない**。Tuner が自分で設定するのは `feature_pre_filter = False` と、
  探索対象の7項目（`lambda_l1` / `lambda_l2` / `num_leaves` / `feature_fraction` /
  `bagging_fraction` / `bagging_freq` / `min_child_samples`）だけである。
- 実際に走らせて確かめた結果（300行×256列）:

  | | `num_threads` を渡さない | `num_threads=4` を渡す |
  |---|---|---|
  | 所要時間 | **394.46 秒** | **13.71 秒** |
  | 学習後の `booster.params["num_threads"]` | **キーが存在しない** | `4` |

  渡さないとキーごと存在せず、LightGBM 自身の既定（全コア）が効く。

#### `time_budget` は試行の合間にしか判定されない（上限を突き抜ける）

上の確認で分かった副産物。`time_budget=120` を指定していたのに、`num_threads` を
渡さない回は **394 秒**かかった。**上限は1回の試行が終わってから判定される**ため、
個々の試行が遅いと上限を大きく超える。さらに2つの回は違うハイパーパラメータを
選んだ（`num_leaves` 31 対 3、`feature_fraction` 1.0 対 0.48）。

→ `time_budget` は**厳密なタイムアウトではなく、目安の上限**である。
   実際の所要時間を縛るのは1回の試行の費用であり、それを決めるのが `num_threads` である。
   安全網として上限を置く意味はあるが、「上限を置いたから最大でこの時間」とは言えない。

#### 解決: params には入れず、`OMP_NUM_THREADS` で決める（**採用した方法**）

オーナーの指示は「`num_threads` はチューナーに任せて、設定不要」である。
Tuner が面倒を見てくれないことは上で確認したが、**`num_threads` を params に
入れずに速度を出す道がある。** LightGBM は OpenMP の環境変数を尊重する。

params に `num_threads` を**入れないまま**、`OMP_NUM_THREADS` だけを変えて測った結果
（2000行×2048列、100ラウンド）:

| `OMP_NUM_THREADS` | 所要時間 | `booster.params` の `num_threads` | 予測の先頭 |
|---|---|---|---|
| 1 | 0.50 秒 | なし | -7.991280189910 |
| 4 | 0.52 秒 | なし | -7.991280189910 |
| **8** | **0.35 秒** | なし | -7.991280189910 |
| 16 | 0.50 秒 | なし | -7.991280189910 |
| **未設定** | **260.59 秒** | なし | -7.991280189910 |

**予測値は全ての場合で完全に一致する。** スレッド数はモデルを変えず、速さだけを変える。

→ したがって本ツールは **`num_threads` を params に入れない**（3.3.6 の params は
   4つのまま）。代わりに、コマンドの入口で `OMP_NUM_THREADS` が未設定なら
   既定値を設定する（`src/ankyra/threads.py`）。
   - 既定値は **8**。実測で 2000〜8000 行のとき最速だった値である
     （500行では4が最速だが差は 0.07 対 0.11 秒で小さいので、行数が増える側に合わせる）。
     使えるCPU数が少ない機械ではそれに合わせて下げる。
   - **利用者が `OMP_NUM_THREADS` を設定していれば書き換えない。** 明示された選択を尊重する。
   - `OMP_NUM_THREADS` は OpenMP ランタイムの初期化前に設定しないと効かないので、
     **LightGBM を import する前**に設定する。本ツールは LightGBM を関数の中で
     遅延 import しているので、コマンドの入口で設定すれば足りる。
   - BLAS 専用の変数（`OPENBLAS_NUM_THREADS` など）は触らない。利用者の環境を
     必要以上に書き換えないため。

   **`time_budget` の上限が発火するかどうかは、この設定で決まる。**

### 3.7 経過時間と試行回数の記録

各 fold の `train()` 前後で単調時計を読み、経過時間が設定した `time_budget` 以上なら
`budget_fired` を真にして警告する。これは時間上限に達したという観測であり、
最後の試行で完走した可能性もある。上限を設定していないときは常に偽とする。
`study` の完了試行数も `trials_per_fold` に記録する。精密化の候補が範囲外になると
試行数が変わるため、件数だけで打ち切りを判定できない。

2026-12-28 に macOS ARM64、Python 3.12、Optuna / optuna-integration 5.1.0、
LightGBM 4.7.0、`OMP_NUM_THREADS=1` で外部 study の有無を比較した。
NumPy の `default_rng(7)` から 120 行 × 64 列の 0/1 を作り float32 に変換し、
先頭6列の和に標準正規乱数を加え、先頭80行を学習、残り40行を検証に使った。
同じ `optuna_seed=7` と既定の学習設定で、内部生成と
`TPESampler(seed=7)` を渡す実行を10組比較した。全組で予測の最大絶対差は0で、
外部 study の試行数は各68回だった。この入力では外部 study に起因する差を
確認できなかった。§3.8 の能動学習全体の再現性は引き続き保証しない。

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

### 4.2 学習を見送ったサイクルの扱い

ankyra は fold ごとに新しい study を作り、`optuna_integration.lightgbm.train()`
で探索する。途中の study や booster は読み戻さない。ADMETUS で報告された
`AssertionError: Should not reach.` を含め、fold の学習中に例外が起きても
別の方法で再学習しない。残りの fold は実行し、3モデルが揃わなければ
そのサイクルのモデル更新を見送る。

学習用に分割したデータが3件未満の場合も更新を見送る。0件の場合を含め、
`cycles[].trained` は `false` になり、`training_failures` に理由を記録する。
各化合物の `Predict` と `Confidence` は前回の値（初回は初期値）を保つ。
計算結果と統計は出力し、次のサイクルに進む。

3モデルが揃った場合だけ、そのリストを `lgbm_model_{i}.pkl` に保存し、
`cycles[].outputs.model` にパスを載せる。未学習のサイクルではこのキーを省く。
同じサイクルを再実行して未学習になった場合は、同じ番号の古いモデルを削除する。
それ以前に完了したサイクルのモデルは保持する。

### 4.3 ADMETUS での復旧事例

Tuner は**各段の勝者を累積して** `best_params` に持つ。一方 study の
`trial.params` には**その試行が変えた段の値しか入らない。**
study から読むと最終段以外の選択が失われる。ADMETUS の実測では、
`feature_fraction=0.6` を落として再構築した結果、検証誤差が 14.96% → 17.32% に悪化した。

### 4.4 過去の study を再開する場合の制約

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

## 5. ADMETUS と本ツールは**同じ元実装を仕様としている**

当初このファイルには「ADMETUS は別の目的の道具なので、その設定は取り入れない」と
書いていた。**これは誤りだった。** ADMETUS を読み直して分かったことは次のとおり。

ADMETUS の `CLAUDE.md` の規則0:

> **The reference implementation is the specification.** `models.py` and the
> `Carcinogens_Lagunin` notebook define the featurization, the split, the ensemble and the
> outputs. Anything beyond them is an addition, and an addition has to be asked for and then
> measured to be worth keeping.

そして `admetus/train/cv.py` の `base_params`:

> The reference sets four things and nothing else::
>     {'boosting_type': 'gbdt', 'objective': 'binary',
>      'metric': 'binary_error', 'verbosity': -1}
> and for regression ``objective: regression`` with ``metric: rmse``.

これは **`PLAN.md` 3.3.6 の4つと完全に一致する。** さらに ADMETUS の `README.md` は
「The split is the reference implementation's: `train_test_split(test_size=0.2, random_state=0)`」
と書き、`PROGRESS.md` は出力を「the spread across the fold models, which is the reference's
`Confidence`」と呼び、`data/splits.py` は `DEFAULT_TEST_FRACTION = 0.2` と
`DEFAULT_FOLDS = 3` を「the reference implementation's default」としている。

→ **ADMETUS と本ツールは同じ元実装（`models.py`）を仕様としており、違いは
   フィンガープリント（特徴量）だけである**（オーナーの指摘。上の引用がその裏付け）。
   したがって ADMETUS は「別の道具」ではなく、**同じ仕様の独立した2つめの読み**として
   使える。3.3.6 の解釈に迷ったら ADMETUS がどう読んだかを見るのが最も確実である。

### 5.1 ADMETUS が足している「モデルを変えないつまみ」（実測で確認して採用する）

> **`num_threads` は params に入れない**（オーナーの指示）。下の表は実測の記録として
> 残すが、スレッド数は §3.6 のとおり `OMP_NUM_THREADS` で決める。

ADMETUS は元実装の4つに、モデルを変えないつまみだけを足している。
**本当に変えないかを実測した。** Morgan FP に似た疎な 0/1 行列（600行×256列、
1の割合 0.08、列の相異値数は最大2）で、3.3.6 の4つだけの場合と比較した結果:

| 足したつまみ | 予測が完全一致するか | 最大差 |
|---|---|---|
| `max_bin: 2` | **一致** | 0.000 |
| `deterministic: True` | **一致** | 0.000 |
| `force_row_wise: True` | **一致** | 0.000 |
| `seed: 0` | **一致** | 0.000 |
| `num_threads: 1` | **一致** | 0.000 |
| 上の全部を同時に | **一致** | 0.000 |

各つまみを足す理由（ADMETUS の記述と、本ツールでの意味）:

| つまみ | 理由 |
|---|---|
| `max_bin: 2` | 「every column is a 0/1 bit, so two bins hold it without loss, and the default 255 would only cost memory」。Morgan FP は 0/1 なので損失が無く、**メモリだけが減る**。100万件×2048ビットを扱う本ツールでは効く |
| `deterministic: True`、`force_row_wise: True` | 「buy bitwise reproducibility across thread counts」。スレッド数が違う機械の間でもビット単位で一致させる |
| `seed` | 元実装は LightGBM に任せているが、コマンドラインが再現性を約束しているので明示する（判断12 の `optuna_seed` と同じ理由） |
| ~~`num_threads`~~ | **params には入れない**（オーナーの指示）。スレッド数は `OMP_NUM_THREADS` で決める（§3.6） |

**3.3.6 の「パラメータは次の4つだけ。追加しない、変えない」との関係**:
上の実測のとおり、これらは**数値を1ビットも変えない**。元実装が決めた4つは4つのまま残し、
加えるのは「モデルを変えないと測って確かめたつまみ」だけである。これは ADMETUS の規則0
（「an addition has to be asked for and then measured to be worth keeping」）と同じ扱いである。

### 5.2 本ツールと ADMETUS で違うところ

| 項目 | ADMETUS | 本ツール |
|---|---|---|
| 特徴量 | `rdFingerprintGenerator.GetMorganGenerator`、列の事前刈り込みあり | Morgan FP ビットベクトル、半径は `--degrees`、幅は `--nbits`、刈り込み無し（3.3.2） |
| 目的 | 分類（`binary` / `binary_error`）と回帰の両方 | 回帰のみ（`regression` / `rmse`） |
| 早期終了 | `early_stopping(50)` | **`early_stopping(stopping_rounds=100, verbose=True)`**（3.3.6 の指定） |
| `time_budget` | fold ごとに 900 秒 | **fold ごとに 21600 秒**（6時間）。発火しない安全網として渡す（§3.5）。発火すると打ち切り位置が機械の速さに依存するので、発火を検出して結果に出す（§3.7・`cycles[].budget_fired`） |
| study の保存 | SQLite に保存して再開できる | しない。能動学習は毎サイクル学習し直す |
| 足場（scaffold）分割 | 試して捨てた（元実装の分割に戻した） | 使わない（3.3.6 の `KFold(3)`） |

### 5.3 `KFold` に渡す行の順序（**落とし穴。実装で必ず守る**）

ADMETUS の `data/splits.py` の記述:

> `KFold` is used without shuffling, as the reference does, because the rows reaching
> it are already in random order: `train_test_split` shuffles and **returns that
> order**. That last part is load-bearing. Sorting the indices back into file order
> leaves `KFold` cutting contiguous blocks of a file that is sorted by label, which
> is how a validation fold ends up entirely positive.

つまり:

1. `train_test_split(evaluated_lib, test_size=0.2, random_state=0)` は**シャッフルした順序で返す**。
2. `KFold(n_splits=3)` は `shuffle` 指定なし（3.3.6）なので、渡された順に連続した塊で切る。
3. したがって **`train_test_split` が返した順序のまま `KFold` に渡さなければならない。**
   元の行順に並べ直すと、入力ファイルの並び（たとえばスコア順や由来順）がそのまま
   分割の偏りになる。

ADMETUS ではこれを間違えた結果、held-out の ROC-AUC が 0.5121 まで落ちた事例が
記録されている。**本ツールでは、並べ直しが起きていないことを検査するテストを置く**
（段階7）。

---

## 6. `train()` に渡す引数の決定

3.3.6 の学習方法を保ち、探索の再現性、時間制限、試行回数の集計と表示に
関わる引数を以下のように設定する。

> **再現性について先に読むこと。** この表の「渡す/渡さない」は現在の実装どおりだが、
> **`optuna_seed` を渡しても Tuner は決定的にならない**（§3.8 で実測）。
> 固定シードで再現するのはドッキングのスコアまでで、`Predict`・`Confidence` と
> それに基づく選択は変わりうる。時間上限は **fold ごとに 21600 秒**である（§3.5）。

| 引数 | 渡すか | 理由 |
|---|---|---|
| `optuna_seed` | **渡す** | オーナーの承認済み。渡さないと差がさらに大きい（実測で最大 0.202 対 0.073 kcal/mol）。値は `run_manifest.json` に記録する。<br>**渡しても決定的にはならない**（§3.8。当初ここに「渡せば能動学習全体が再現する」と書いていたのは誤りで、実測で否定された）|
| `time_budget` | **渡す（fold ごとに 21600 秒）** | オーナーの指示。当初 3600 秒にしていたが、後半のサイクルで確実に発火するため 6 時間に引き上げた（§3.5）。上限が発火しない限り渡さない場合とビット単位で同一。§3.6 の設定をしていれば桁違いに余裕がある。発火したら §3.7 のとおり検出し、`cycles[].budget_fired` と `trials_per_fold` に出す |
| `study` | **渡す**（fold ごとに新しいもの） | 試行回数を記録するため。`direction="minimize"` と `TPESampler(seed=optuna_seed)` で作る（§3.7）。ただしこれで決定的になるわけではない（§3.8） |
| `num_boost_round` | 渡さない | `train()` の既定 1000 に任せる |
| `optuna_callbacks` | 渡さない | study を渡せば試行回数は読めるので不要 |
| `show_progress_bar` | **`False` を渡す** | 進捗バーは出さないという規約（PLAN.md 6.2）。既定が `True` なので明示的に止める必要がある |
| `model_dir` | **渡さない** | fold ごとに新しい study で探索するので、過去の study から booster を読み戻す必要がない（§4.4） |

params 側で必ず設定するもの（判断13。いずれも予測をビット単位で変えないことを実測済み）:
`max_bin: 2`、`deterministic: True`、`force_row_wise: True`、`seed`。
**`num_threads` は入れない。** スレッド数は `OMP_NUM_THREADS` で決める（§3.6）。

`show_progress_bar=False` は数値に影響しないので、規約を満たすために渡す。
`optuna.logging.disable_default_handler()` は 3.3.6 の指定どおり呼ぶ。

### 3.8 **`optuna_seed` を固定しても Tuner は決定的にならない**（確認日 2026-11-28）

§3.1 で「`optuna_seed` を渡すので探索も決定的になる」と書いていたが、**これは誤りだった。**
レビューで再現性のテストが時々落ちることに気づき、原因を測った結果である。

#### 測ったこと

同じ条件（`--seed 7`）の能動学習を**同一プロセスで2回**走らせ、
`EnsembleSurrogate.fit` に渡る中身と、その時点の乱数状態を記録して比べた。

| 比べたもの | 結果 |
|---|---|
| 学習データ（FP 行列と目的値）の sha256 | **20回すべて一致** |
| numpy のグローバル乱数状態の指紋 | **一致** |
| Python の `random` の状態 | **一致** |
| 学習後の予測値 | **20回のうち5回が不一致**（25%） |

つまり**入力と乱数状態が完全に同じでも、学習結果が変わる。**
変わっていたのは Tuner が選んだハイパーパラメータで、たとえば

```
fold 1 の feature_fraction: 0.5 対 0.616
fold 1 の feature_fraction: 0.8999999999999999 対 0.6
```

`0.616` は第1段の格子（0.4〜1.0）に無い値なので、**第2段の精密化まで進んだ回と
進まなかった回がある**ことを示している。予測値の差は最大 **0.073 kcal/mol**
（`-3.5896` 対 `-3.6625`）で、丸め誤差ではない。

#### 原因ではなかったもの（いずれも実測で否定）

- **`time_budget`**: 渡さない設定でも 8回中3回ずれた。
- **スレッド数**: 同一プロセスで同じ numpy 配列を6回学習させると**ビット単位で一致**する
  （`OMP_NUM_THREADS=8`）。入力が同じなら学習自体は決定的である。
- **グローバル乱数の消費**: 上の表のとおり状態は一致している。
  §3.2 の「3.3.6 の経路は numpy の乱数を消費しない」は**正しい**。
  **消費しないことと決定的であることは別**で、これを混同していたのが誤りの中身である。

#### 本ツールとしての扱い

Tuner に渡す引数を増やせば決定的にできる可能性はあるが、それは
**パラメータチューニングの方式を変えること**になるので行わない（オーナーの指示）。
したがって:

- **`--seed` を固定しても、能動学習の予測値と選択は実行ごとに変わりうる。**
  `docs/cli.md` §3 をこの事実に合わせて書き直した。
- **ドッキングのスコアは再現する**（`Docking` 列は実測で一致。Vina 側は決定的）。
  再現しないのは `Predict` と `Confidence`、およびそれに基づく選択である。
- 予測値が近い化合物同士では、この差で**選択の順序が入れ替わりうる**。
  macOS で2サイクル目の選択順が入れ替わったという報告も、
  同じ原因である可能性が高い（報告された2化合物は並べ替えの鍵が同値だった）。
