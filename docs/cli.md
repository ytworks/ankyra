# コマンド仕様

利用者は人間ではなく AI エージェントである。この文書は、**機械が読むための約束**を定める。

> この文書は実装の進行に合わせて書き足す。現時点で実装済みのコマンドは `doctor` と `schema`。
> `prep` / `dock` / `al` は段階2・3・7で実装し、そのときにここへ追記する。

---

## 1. すべてのコマンドが守る規約

### 1.1 標準出力と標準エラー出力

- **標準出力は機械が読むもの。** コマンドの結果だけを書く。
- **標準エラー出力は人間が読むもの。** 進捗・ログ・警告はすべてこちらへ。
- `--json` を付けたら、標準出力は **1個の JSON オブジェクトだけ**になる。前後に装飾を出さない。
  進捗表示を出さない。色を付けない。
- 進捗バー、確認プロンプト、対話的な入力は存在しない。端末が無くても同じ動作になる。

### 1.2 終了コード

| コード | 意味 |
|---|---|
| 0 | 全件成功 |
| 1 | 想定外の失敗 |
| 2 | 引数の誤り |
| 3 | 一部の化合物が失敗（残りは成功、結果は出力済み） |
| 4 | 実行環境の不足（エンジンが無い、GPU が無い など） |

この値は変えない。AI エージェントが分岐に使うためである。

### 1.3 エラーの形

エラーは**標準エラー出力に1行の JSON** で出る。

```json
{"code":"invalid_config_file","hint":"綴りを確認すること。使える項目は: ...","message":"知らない設定項目がある（設定ファイル c.yaml）: resultpaht"}
```

| キー | 内容 |
|---|---|
| `code` | 安定した識別子。分岐に使ってよい。既存の値は変えない |
| `message` | 何が起きたか |
| `hint` | **次に取るべき操作を1文で。** 空にはならない |
| `ligand_id` | 化合物に紐づくエラーのときだけ付く |
| `details` | 機械が使える補足（候補の一覧、問題のある行番号など） |

`code` の一覧は `src/ankyra/errors.py` の `ErrorCode` にある。

引数の誤り（argparse が検出するものも含む）もこの形で出て、終了コード 2 を返す。

### 1.4 タイムアウト

**タイムアウトの既定は1時間以上にする。** ドッキングや受容体の前処理は本番規模では
長時間かかるので、短いタイムアウトは正常な計算を殺してしまう。
疎通確認（`--version` を叩くだけのもの）は例外で、短くてよい。

予測モデルの探索にも上限を置く（fold ごとに 21600 秒＝6時間）。方針は
「**上限は置くが、発火させない**」である。

- 上限が発火しない限り、上限を置いても結果は変わらない（実測でビット単位の一致）。
- 上限が発火すると、打ち切り位置が機械の速さで変わるので**結果が機械に依存する**。
- そのため試行回数を数えて**発火を検出し、発火したら警告を出して出力に残す。**
  発火した実行について再現性を主張してはいけない。

実測値は `docs/model.md` §3.5・§3.7 にある。

### 1.5 引数の書き方

- **スネークケースとケバブケースの両方を受け付ける**（`--log-format` と `--log_format` は同じ）。
- **省略形は受け付けない。** `--js` は `--json` の略として通らない。機械が使うので曖昧さを残さない。

---

## 2. 設定の優先順位

弱い順に並べる。**下にあるものが上を上書きする。**

1. 組み込みの既定値
2. `--config FILE` に書かれた値（YAML または JSON。中身で判定するので拡張子は問わない）
3. コマンドライン引数

実装上の約束として、コマンドライン引数の既定値はすべて `None` にしてある。
これは「指定されていない」と「既定値を明示的に指定した」を区別するためである。

### 2.1 知らない設定項目はエラーにする

設定ファイルに知らないキーがあったら、**黙って無視せずエラーにする。**
エラーには間違ったキー名と、使える項目の一覧が入る。

これは Uni-Dock2 で実際に踏んだ落とし穴への対処である。Uni-Dock2 は未知の YAML キーを
無言で捨てるため、公式ドキュメントの誤記どおりに `size:` と書くと（正しくは `box_size:`）
エラーも警告も出ないまま、箱が既定の 30×30×30 で計算が走る
（`docs/engines.md` §2.6(a)）。同じことを本ツールでは起こさない。

---

## 3. 再現性について

### 3.1 `--seed` で再現するもの

`--seed` はすべてのコマンドにある。指定すると `numpy.random.seed()` を呼ぶ。

**実測により、`--seed` を指定すれば能動学習は再現する。** 根拠は4つあり、すべて
このリポジトリで測ったものである（詳細は `docs/model.md` §3）。

1. 3.3.6 の学習経路（`train_test_split` / `KFold` / LightGBM Tuner）は、
   **numpy も Python の乱数状態も一切消費しない。** 乱数状態を全体（鍵配列・位置・
   ガウス用キャッシュ）のハッシュで追跡して確認した。したがって本ツール自身が引く
   2箇所（3.3.1 の初期値生成と 3.3.3 の `rand()` 1回）以外に消費者がいない。
2. Tuner には `optuna_seed` を渡すので、ハイパーパラメータ探索も決定的になる。
   渡さないと同じ環境でも実行ごとに予測値が変わる（実測で最大 0.202 kcal/mol）。
3. LightGBM の学習は **CPU スレッド数に依存しない**（1 / 2 / 8 / 32 / 全コアで
   予測が完全に一致）。コア数の違う機械の間でも数値は一致する。
4. 探索を打ち切る `time_budget` は渡すが、**発火しない値**にしてある
   （fold ごとに 21600 秒 = 6時間）。上限が発火しない限り、渡しても渡さなくても
   予測はビット単位で一致する（実測）。発火すると打ち切り位置が機械の速さで変わって
   結果が機械に依存するので、**発火したかどうかを検出して警告と出力に残す**
   （`docs/model.md` §3.5・§3.7）。

再現しなくなるのは次の場合である。これは正直に書いておく。

| 条件 | 何が起きるか |
|---|---|
| `optuna` / `lightgbm` / `scikit-learn` / `numpy` の版が変わった | 探索の挙動が変わり、選ばれるハイパーパラメータが変わる |
| `rdkit` の版が変わった | 3次元座標の生成が変わり、エラー化合物の除去結果が変わりうる |
| `--seed` を指定しない | RDKit の座標生成が未シードになり、エラー化合物の除去結果が実行ごとに変わりうる |

版は `uv.lock` で固定されている。`uv lock --upgrade` で上げたときは、
能動学習の数値が変わることを前提にすること。

### 3.2 `--resume` の再現性

`--resume` は完了済みの化合物を再計算しない。状態ファイルに乱数状態を保存して復元する。

§3.1 の4つの根拠がそのまま効くので、**同じ版・同じ入力なら、再開した実行は
中断しなかった場合と同じ選択・同じ数値になる。**

**これは実測で確かめてある。** 2サイクルで止めて再開した実行と、4サイクル通した
実行の出力を比べ、`docked_library_iter_*.csv` / `predicted_list.csv` /
`chart_*.csv` / `model_result_*.txt` が**バイト単位で一致**した
（偽の部品での検査は `tests/test_al_resume.py`、実物の Vina と実物の
Optuna LightGBM Tuner での確認は2サイクルで実施）。

- サイクル *k* の途中で落ちた場合は、サイクル *k* を丸ごとやり直す。
  ドッキングは化合物1件ごとのキャッシュから返すので再計算しないが、学習はやり直す。
  `optuna_seed` が固定なので、やり直した学習は同じ結果になる。
- 中途半端な出力ファイルは捨てて書き直すので、出力一式の整合も保たれる。

### 3.3 `python -O` は非対応

化合物選択には件数保存の `assert` が**仕様として**含まれている（`PLAN.md` 3.3.3）。
`python -O` はこれを削除してしまうため、使ってはいけない。

---

## 4. コマンド

### 4.1 `ankyra doctor`

実行環境を検査する。

```
ankyra doctor [--json] [--workdir DIR] [--config FILE] [--log-format {text,json}] [--seed N]
```

| 引数 | 意味 |
|---|---|
| `--workdir DIR` | 書き込み可否を確かめるディレクトリ（既定は現在のディレクトリ） |

出力の形は `ankyra schema doctor` で取れる。主なキー:

| キー | 内容 |
|---|---|
| `ok` | `required` の検査がすべて通ったか |
| `capabilities` | **結局どのエンジンが使えるのか。** `{"vina": true, "unidock2": false}` の形 |
| `checks` | 検査1件ごとの結果。`status` は `ok` / `missing` / `error` |
| `gpus` | GPU の番号・モデル名・メモリ量 |
| `driver_version` / `cuda_version` | ドライバと CUDA の版 |
| `host` | OS、Python、CPU 数 |

終了コードは、`required` の検査がすべて通り、**かつ少なくとも一方のエンジンが使える**なら 0。
そうでなければ 4。

`capabilities` は正直に答える。たとえば Vina は PDBQT しか受け取らないので、
Meeko も Open Babel も無ければ `vina` は `false` になる（バイナリがあっても
SMILES から計算できないため）。

### 4.2 `ankyra prep receptor`

受容体をエンジンが受け取る形式にして、結果をキャッシュする。

```
ankyra prep receptor --pdb FILE [--format {pdbqt,dms}] [--cache-dir DIR]
                     [--no-cache] [--force] [--timeout SEC] [--dry-run] [--json]
```

| 引数 | 意味 |
|---|---|
| `--format` | `pdbqt` は Vina 用、`dms` は Uni-Dock2 用（既定 `pdbqt`） |
| `--cache-dir` | キャッシュの置き場所（既定 `~/.cache/ankyra`、`ANKYRA_CACHE_DIR` でも指定可） |
| `--no-cache` / `--force` | キャッシュを使わない / 無視して作り直す |
| `--timeout` | 外部コマンドを待つ上限（秒、既定 3600） |

既に目的の形式のファイルを渡した場合は何もせず素通しする。
DMS は Uni-Dock2 では「準備済み」として扱われ、受容体の前処理が飛ぶ
（`docs/engines.md` §2.11 に実測値がある）。

### 4.3 `ankyra prep ligands`

化合物リストを読み、エラー化合物を除いて、エンジンの入力形式で書き出す。

```
ankyra prep ligands --libpath FILE [--format {pdbqt,sdf}] [--idcol NAME]
                    [--outdir DIR] [--max-failure-rate RATE] [--seed N]
                    [--dry-run] [--json]
```

| 引数 | 意味 |
|---|---|
| `--format` | `pdbqt` は Vina 用（**1化合物1ファイル**）、`sdf` は Uni-Dock2 用（1ファイル） |
| `--idcol` | ID 列の列名（既定 `ID`） |
| `--outdir` | 出力先（既定 `./prepared`） |
| `--seed` | 3次元座標生成のシード。指定すると結果が再現する |

出力の `output.paths` は **ID から書いたファイルへの対応**である。
ドッキング結果を化合物に戻す鍵になるので、ID に記号が含まれていてファイル名を
変える必要があった場合も、別の ID が同じ名前にならないようにしている。

エラー化合物（`PLAN.md` 3.3.4）は理由つきで `failed` に出て、**残りは処理を続ける。**
1件でも失敗したら終了コードは 3 になる。

### 4.4 `ankyra dock`

```
ankyra dock --engine {vina,unidock2} --pdb FILE --libpath FILE
            (--boxfile FILE | --center X Y Z --size DX DY DZ)
            [--resultpath DIR] [--idcol NAME] [--exhaustiveness N] [--num-modes N]
            [--workers N] [--cpu-per-worker N]          # Vina
            [--gpus SPEC] [--batch-size auto|N] [--max-batch-size N]  # Uni-Dock2
            [--is-dump] [--resume] [--seed N] [--max-failure-rate R] [--dry-run] [--json]
```

`--engine` は `--sf-name` という名前でも受け付ける（能動学習と同じ引数名）。
`unidock` は `unidock2` の別名。`qvina` / `smina` / `gnina` は終了コード2で拒否する。

| 引数 | 意味 |
|---|---|
| `--exhaustiveness` / `--num-modes` / `--cpu-per-worker` | **独立した引数である。** 既存実装では1つにまとまっていた |
| `--workers` | 同時に走らせるプロセス数（既定は物理コア数）。Vina のみ |
| `--gpus` | `all`（既定）/ `0,1` のような番号 / 枚数の数値。Uni-Dock2 のみ |
| `--batch-size` | `auto`（既定、実測して調整）か整数。Uni-Dock2 のみ |
| `--template-sdf` | テンプレートドッキングの参照化合物（Uni-Dock2 のみ。Vina に渡すと終了コード2） |
| `--core-atom-mapping` | 共通骨格の原子対応を手で指定する JSON（既定は自動） |
| `--min-core-atoms` | 共通骨格とみなす最小の重原子数（既定は参照化合物の重原子数の半分、下限6） |
| `--is-dump` | ポーズファイルを保存する |
| `--resume` | 完了済みの化合物を再計算しない |

**`--gpus` の解釈には曖昧さがある**ので、どう読んだかを必ずログに出す。
加えて、**解決後の値は出力の JSON の `engine_settings` に入る**（下記）。

- `--gpus 0,1` → 0番と1番
- `--gpus 2` → 先頭から2枚
- `--gpus 0` → **0番**（「0枚」という指定は常に無意味なので、番号としか読めない）
- `--gpus 0,` → 0番だけ（末尾のカンマで番号指定であることを明示できる）

**テンプレートドッキングは、参照化合物を実行前に検証する。** 1分子だけか、
3次元座標を持つか（2D 構造でないか）、受容体のボックス内にあるか。
問題があればエンジンを呼ぶ前にエラーにする。

**共通骨格を持たない化合物は計算に投げない。** テンプレートドッキングは重ね合わせた
後に並進も回転もしないので、共通骨格が無い化合物を投げると意味のない結果が返る。
最大共通部分構造で調べて、小さすぎる化合物は理由つきの失敗として記録する
（実測の根拠は `docs/engines.md` §2.13）。

Vina はプロセス並列が `--batch` より速いことを実測で確認している
（`docs/engines.md` §1.5）。スループットは16プロセスで頭打ちになるので、
メモリが苦しければ `--workers 16` に下げてよい（速さは変わらない）。

出力:

| ファイル | 内容 |
|---|---|
| `docking_results.csv` | `ID,SMILES,Docking,mean_score,min_score,max_score,intra,n_poses,pose_path,error` |
| `progress.jsonl` | 化合物1件ごとの状態。`--resume` が読む。追記のみなので途中で落ちても壊れない |
| `poses/` | `--is-dump` のときのポーズファイル |

`Docking` 列は最良スコアで、**失敗は空欄**にする（能動学習側で NaN として読む）。

#### 失敗した化合物をやり直す（`--retry-failed` は作らない）

失敗した化合物は**計算済みとして記録され、自動では再試行されない。**
`--resume` は `progress.jsonl` を読むので、失敗した化合物も「済み」として飛ばす。
一時的な GPU のエラーなどでやり直したい場合は、**失敗一覧から別の化合物リストを
作って、別の出力先で走らせる。**

```bash
# 1. 失敗した化合物の ID を結果の JSON から取り、SMILES は**元の化合物リスト**から引く
#    （前処理の段階で落ちた化合物は docking_results.csv に行が無いため）
ankyra dock ... --libpath compounds.csv --resultpath out/ --json > out/result.json
python3 -c "
import csv, json
failed = {f['id'] for f in json.load(open('out/result.json'))['failed']}
rows = [r for r in csv.DictReader(open('compounds.csv')) if r['ID'] in failed]
with open('retry.csv', 'w', newline='') as handle:
    writer = csv.DictWriter(handle, ['ID', 'SMILES'])
    writer.writeheader()
    writer.writerows({'ID': r['ID'], 'SMILES': r['SMILES']} for r in rows)
print(len(rows), '件をやり直す')
"

# 2. 別の出力先で走らせる（同じ出力先に --resume を付けると飛ばされる）
ankyra dock ... --libpath retry.csv --resultpath retry_out/
```

`--retry-failed` のような引数は**作らない**。「何回やり直すか」「どの失敗を
やり直す対象とみなすか」は呼ぶ側が決めることで、本ツールが決めると
決め方が1つに固定されてしまう。上の2段で十分である。

能動学習の場合、失敗した化合物は `Docking` が `NaN` のまま計算済み一覧に残り、
3.3.8 の集計から除かれる（3.3.5 の外れ値除去にも引っかかるので学習にも入らない）。
選択対象には戻らないので、やり直したい場合も上と同じく別の実行にする。

#### `engine_settings`（解決後のエンジン設定）

`--json` の出力に `engine_settings` が入る。**ログは標準エラー出力に出るので、
標準出力の JSON しか読まない呼び出し側にとって、実際に何がどう走ったかを知る
手段はこれだけである。**

| エンジン | 入る鍵 |
|---|---|
| `vina` | `engine` `exhaustiveness` `num_modes` `cpu_per_worker` `workers`（**実際に立てたプロセス数**） |
| `unidock2` | `engine` `exhaustiveness` `num_pose` `search_mode` `template_docking` `gpus`（**実際に使った番号**） `batch_size` `initial_batch_size` `max_batch_size` |

`--resume` で全件が完了済みだった場合はエンジンを立てないので **`null`** になる。
鍵は常にあるので、鍵の有無で場合分けする必要はない。

### 4.5 `ankyra al`

能動学習。**引数名は既存実装 `activeLearning()` のものをそのまま使う**（`PLAN.md` 3.2）。
スネークケース（`--sample_num`）とケバブケース（`--sample-num`）の両方を受け付ける。

```
ankyra al --libpath FILE --pdb FILE
          (--boxfile FILE | --center X Y Z --size DX DY DZ)
          [--initial-libpath FILE] [--restart-path FILE|Skip]
          [--n-repeat N] [--sample-num N] [--max-iter N]
          [--max-score-cutoff F] [--min-score-cutoff F]
          [--degrees N] [--nbits N] [--idcol NAME] [--resultpath DIR]
          [--sf-name {vina,unidock2}] [--is-dump] [--debug] [--eps F]
          [--template-sdf FILE] [--seed N] [--resume] [--dry-run] [--json]
```

| 引数 | 既定 | 意味 |
|---|---|---|
| `--libpath` | （必須） | 化合物リストCSV |
| `--pdb` | （必須） | 受容体PDB |
| `--initial-libpath` | なし | 初期化合物リスト。**1サイクル目に必ずドッキングする** |
| `--restart-path` | `Skip` | 既にドッキング済みのCSV。`Skip` で無効 |
| `--n-repeat` | 8 | ドッキングの反復回数。**Vina の `--exhaustiveness` に対応する** |
| `--sample-num` | 100 | 1サイクルあたりのドッキング化合物数 |
| `--max-iter` | 10 | 最大サイクル数 |
| `--max-score-cutoff` / `--min-score-cutoff` | 0.0 / -20.0 | 学習に使うスコアの範囲（両端を含めない） |
| `--degrees` / `--nbits` | 2 / 2048 | フィンガープリントの半径とビット幅 |
| `--sf-name` | `vina` | エンジン名。`unidock` は `unidock2` の別名 |
| `--is-dump` | 偽 | ポーズファイルを保存する |
| `--eps` | — | **廃止済み。受け付けるが無視する** |

**`--n-repeat` と `--exhaustiveness` の対応**: 既存実装では `exhaustiveness` と
`--cpu` と `num_modes` が1つの引数（`n_repeat`）に連動していた。新実装では3つを
独立させたうえで、能動学習から呼ぶときは `--n-repeat` を `--exhaustiveness` に
対応させる（従来と同じ値になる）。`--cpu` と `num_modes` は連動させない。

#### 出力（`PLAN.md` 3.3.8。ファイル名と列構成を変えない）

| ファイル | 内容 |
|---|---|
| `docked_library_iter_{i}.csv` | 計算済み化合物の一覧（`FP` 列は落とす） |
| `predicted_list.csv` | 未計算化合物の一覧。毎サイクル上書き |
| `lgbm_model_{i}.pkl` | 3モデルのリスト |
| `model_result_{i}.txt` | 相関係数・R2・誤差・スコアの最大最小・件数 |
| `chart_{i}.csv` | サイクルごとの四分位点・相関係数・件数の累積表 |
| `activelearning.log` | ログ |
| `al_state.json` | 再開のための状態（`PLAN.md` 3.3.8 の一覧には無い。`--resume` が読む） |

`chart_{i}.csv` のヘッダは
`q0, q25, q50, q75, q100, coeficient, n_eval, n_remain, n_lib_total`
である。**`coeficient` の綴りは直さない**（既存実装のまま）。

`model_result_{i}.txt` の `RMSE` の行には `mean_squared_error` の値が入る
（**平方根を取らない**）。数値を変えてはいけないのでラベルの誤りは直さず、
正しい平方根の値は `RMSE_corrected` という別の行として足している。

#### `--resume`（再開）

前回の実行が書いた `al_state.json` から続ける。**完了したサイクルをやり直さない。**

- 状態ファイルは**1サイクルが完全に終わってから**書く（3.3.7 の10段の外側）。
  サイクルの途中で落ちた場合は状態が1つ前のままなので、**そのサイクルを丸ごと
  やり直す。** ドッキングは化合物1件ごとのキャッシュから返るので再計算にはならないが、
  学習はやり直す。
- 中身は サイクル番号・計算済み化合物・未計算化合物・`chart` の累積行・
  初期リスト件数・乱数状態・再開の可否に効く設定。**`pickle` は使わない**（JSON のみ）。
- **`FP` は保存しない。** SMILES から作り直す（100万件×2048ビットで 8 GB になる）。
  そのため `--degrees` と `--nbits` が変わっていたら再開を拒否する。
- **設定が変わっていたら拒否し、どの項目が変わったかを出す**（終了コード2）。
  変えてよいのは `--max-iter` と `--resultpath` だけである
  （回す回数を増やして続けるのが再開の用途だから）。
- **状態ファイルが無ければ拒否する**（終了コード2）。`chart_*.csv` から累積行を
  復元すると、浮動小数が文字列を経由して劣化する。

再現性については §3.2（出力がバイト単位で一致することを実測で確かめてある）。

`Docking` が `NaN` の化合物（ドッキングが失敗したもの）は、相関係数などの集計から
除くが、**計算済み化合物の一覧からは消さない。**

#### 学習が失敗したとき

計算済み化合物が少ないサイクルでは、LightGBM が
`Check failed: (num_data) > (0)` で失敗することがある（既定の `min_data_in_leaf`
に対して行数が足りない）。**そこで能動学習全体を止めない。**
3つの fold が揃わなければ「そのサイクルは学習しなかった」として扱い、
予測値は前のサイクルのまま残す。`--json` の出力の `cycles[].trained` と
`cycles[].training_failures` に残るので、起きたことは必ず分かる。

一部の fold だけ使わないのは、モデル数が変わると `Confidence`（標準偏差）の
意味が変わってしまうためである。

### 4.6 `ankyra schema [NAME]`

設定と出力の JSON Schema を出す。AI エージェントが自己検査に使う。

```
ankyra schema            # 全部（{"schemas": {名前: スキーマ, ...}}）
ankyra schema doctor     # 1つだけ
```

スキーマ自体が機械向けの出力なので、`--json` の有無によらず JSON で出る。
現在の名前: `box` / `common` / `doctor` / `run_manifest`。

---

## 5. 入出力の形

### 5.1 化合物リストCSV

`SMILES` 列と ID 列（列名は `--idcol`、既定 `ID`）を持つ CSV。

**全列を文字列として読む。** 型推論に任せると ID が壊れる（`007`→`7`、`1e5`→`100000.0`、
`NA`→欠損値）。ID はドッキング結果を化合物に対応付ける鍵なので、入力の字面をそのまま保つ。

**行の順番が意味を持つ。** 能動学習の初期値は「化合物リストの行数ぶんの乱数を一度に生成し、
行の順番で割り当てる」と決まっている（`PLAN.md` 3.3.1）。CSV の索引列は使わない。

読んだ時点でエラーにするもの（利用者が直せる構造的な問題）:

| 問題 | 理由 |
|---|---|
| `SMILES` 列または ID 列が無い | 必須 |
| `SMILES` か ID が空のセル | その行は使えない。行番号を出す |
| ID の重複 | 結果の対応付けが一意に決まらない。黙って1件目を選ぶと、利用者が気づかないまま別の化合物の結果を見ることになる |

一方、**SMILES として解釈できない字面はここではエラーにしない。**
それはエラー化合物の除去（`PLAN.md` 3.3.4）が理由つきで扱う。読み込みの段階で落とすと、
除去件数のログと整合しなくなる。

### 5.2 ボックスファイル

列は `X,Y,Z,DX,DY,DZ`（中心座標と各辺の長さ）の CSV。

- 読み込みは寛容にする: BOM、列名の大小、前後の空白、余分な列、空行、列の並べ替えを許す。
- **データ行は1行だけ許す。** 複数行あるとどれを使うべきか決められず、黙って1行目を選ぶと
  利用者が気づかないまま別の箱で計算してしまう。
- 書き出すときのヘッダは `X,Y,Z,DX,DY,DZ` に固定する。

### 5.3 ボックスの指定

中心とサイズの直接指定（`--center` と `--size`）か、ボックスファイル（`--boxfile`）の
**どちらか一方**を与える。

- 両方を与えるのは**引数の誤り**（終了コード2）。どちらを優先するかを黙って決めると、
  意図と違う箱で計算が走る。
- 直接指定するときは**中心とサイズの両方**が必要。
- **サイズに既定値は与えない。** 箱は計算結果を根本から変えるので、常に明示させる。

### 5.4 `run_manifest.json`

実行ごとに出力先へ書く。「この結果はどの入力・どの版・どのシードで出たのか」を
機械が後から確かめられるようにするためのもの。

解決後の設定全体、各エンジンの版、入力ファイルの SHA256、乱数シード、ホスト情報、
GPU 情報、開始終了時刻、終了コードが入る。形は `ankyra schema run_manifest` で取れる。

### 5.5 ログ

標準エラー出力に出す。`--log-format json` で1行1件の JSON（JSON Lines）になる。

```json
{"level":"WARNING","ligand_id":"C7","logger":"ankyra.engine","message":"配位子が失敗した","time":"2026-11-28T15:00:00+0000"}
```

`--json` を付けたときは、標準エラー出力への出力を警告以上に絞る（進捗を出さない）。

---

## 6. 段階3以降でここに追記する予定のもの

- `prep receptor` / `prep ligands` の引数とキャッシュの場所（段階2）
- `dock` の引数。`--workers` / `--cpu-per-worker` / `--exhaustiveness` / `--num-modes` の
  独立した指定と自動判定の規則（段階3）
- `--gpus` / `--batch-size` / `--max-batch-size` / `--vram-fraction`（段階4・5）
- `--template-sdf` / `--core-atom-mapping` / `--min-core-atoms`（段階6）
- `al` の引数（`PLAN.md` 3.2 の表のとおり）と、**`--n-repeat` を `--exhaustiveness` に
  対応させる規則**（段階7）
- `--max-failure-rate` の判定の時点、`--dry-run` の出力の形
