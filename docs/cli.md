# コマンド仕様

利用者は人間ではなく AI エージェントである。この文書は、**機械が読むための約束**を定める。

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
| 3 | 化合物の失敗あり（途中停止も含む。処理済みの結果は出力済み） |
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
- そのため fold ごとの経過時間を上限と比較し、到達したら警告と `cycles[].budget_fired` を残す。
  試行回数だけで打ち切りと判定しない。
  発火した実行について再現性を主張してはいけない。

実測値は `docs/model.md` §3.5・§3.7 にある。

### 1.5 引数の書き方

- **スネークケースとケバブケースの両方を受け付ける**（`--log-format` と `--log_format` は同じ）。
- **省略形は受け付けない。** `--js` は `--json` の略として通らない。機械が使うので曖昧さを残さない。

### 1.6 `--max-failure-rate`（`prep ligands` と `dock`）

0 以上 1 以下の割合を指定する。既定は 1.0 で、全件処理を試みる。`al` は対象外。

- 今回の確定件数が `--failure-rate-min-samples`（1以上の整数、既定20）に達してから、
  失敗率が上限を**超えた時点**で新規投入を止める。上限0なら最初の失敗で停止する。
  件数に達しないまま処理が終わった場合も、最終的な割合を `failure_rate_exceeded` に反映する。
  前処理の失敗も数える。`--resume` で再利用した結果は分母と分子の両方から除く。
- `dock` は空いたワーカや GPU ごとに次の入力を準備し、GPU の自動調整を継続する。
  停止後は実行中の結果を回収し、完了した分だけをファイルに書いて終了コード3を返す。
  先読みしただけの化合物や未投入の再試行は未処理件数に含める。
  `dock` は `progress.jsonl` を使って未処理分を再開できる。
- JSON の `failure_rate_exceeded` は上限超過の有無、`n_unprocessed` は未処理件数を示す。
  上限以下でも、失敗が1件以上あれば終了コードは3になる。

### 1.7 `--dry-run`（`dock` と `al`）

入力、ボックス、指定された参照 SDF と原子対応を検証し、解決後の `settings`、
`n_targets`、予定コマンド例 `planned_commands`、所要時間の概算 `estimated_seconds` を返す。
出力先、ログ、キャッシュや実行記録は作らない。エンジンを起動せず、能動学習の
フィンガープリント計算や乱数の消費も行わない。`al` の件数は前処理で除外される前の値。

概算はドッキング部分だけを対象にする。Uni-Dock2 では GPU 枚数、バッチサイズ、
探索条件に対応する実測値がないと `estimated_seconds` が `null` になる。理由は
`estimate_reason` に入る（`docs/engines.md` §2.12）。

---

## 2. 設定の優先順位

弱い順に並べる。**下にあるものが上を上書きする。**

1. 組み込みの既定値
2. `--config FILE` に書かれた値（YAML または JSON。中身で判定するので拡張子は問わない）
3. コマンドライン引数

実装上の約束として、コマンドライン引数の既定値はすべて `None` にしてある。
これは「指定されていない」と「既定値を明示的に指定した」を区別するためである。

`--config` の `log_format` と `json_output` も合成後の値を使う。省略できる項目の `null` は未指定と
同じ扱いにする。ファイル名や `idcol` などの文字列項目に数値や真偽値を渡すとエラーになる。
`gpus` と `batch_size` は整数でも指定できる。例えば YAML の `gpus: 2` は先頭の2枚を使い、
`gpus: "2,"` は GPU 番号2だけを使う。

### 2.1 知らない設定項目はエラーにする

設定ファイルに知らないキーがあったら、**黙って無視せずエラーにする。**
エラーには間違ったキー名と、使える項目の一覧が入る。

これは Uni-Dock2 で実際に踏んだ落とし穴への対処である。Uni-Dock2 は未知の YAML キーを
無言で捨てるため、公式ドキュメントの誤記どおりに `size:` と書くと（正しくは `box_size:`）
エラーも警告も出ないまま、箱が既定の 30×30×30 で計算が走る
（`docs/engines.md` §2.6(a)）。同じことを本ツールでは起こさない。

---

## 3. 再現性について

### 3.1 `--seed` で再現するもの、しないもの

`--seed` はすべてのコマンドにある。0 以上 2147483647 以下の整数を受け付ける。
能動学習の新規実行では指定した値で `numpy.random.seed()` を呼ぶ。

**能動学習の予測値と選択は、`--seed` を固定しても再現しない。** 以前ここには
「再現する」と書いていたが、**実測で否定された**（`docs/model.md` §3.8）。
正直に書き直したものが以下である。

| 対象 | 再現するか | 根拠 |
|---|---|---|
| ドッキングのスコア（`Docking` 列） | **する** | Vina は同じ入力・同じ正のシードで同じ値を返す。`--resume` の検査でも実測で一致 |
| エラー化合物の除去 | **する**（`--seed` 指定時） | RDKit の3次元座標生成に同じ種を渡す |
| 化合物の選択に使う乱数 | **する** | 本ツールが引くのは2箇所だけで、3.3.6 の経路は乱数を消費しない（実測） |
| 予測値 `Predict` と不確実性 `Confidence` | **しない** | **Optuna の LightGBM Tuner が `optuna_seed` を固定しても決定的でない**（実測。20回中5回、最大 0.073 kcal/mol の差） |
| 上記に基づく化合物の選択 | **しない場合がある** | 予測値が近い化合物同士で順序が入れ替わりうる |

**なぜ直さないのか。** Tuner に渡す引数を増やせば決定的にできる可能性はあるが、
それは3.3.6 の**パラメータチューニングの方式を変えること**になる。
この方式は変えない前提なので、再現しないことを**仕様として明示する**側を選んだ。

誤りの中身も残しておく。「3.3.6 の経路は numpy のグローバル乱数を消費しない」
（これは実測で正しい）から「だから再現する」と結論したのが誤りで、
**乱数を消費しないことと決定的であることは別**である。

そのほか、版が変わると当然変わる。

| 条件 | 何が起きるか |
|---|---|
| `optuna` / `lightgbm` / `scikit-learn` / `numpy` の版が変わった | 探索の挙動が変わり、選ばれるハイパーパラメータが変わる |
| `rdkit` の版が変わった | 3次元座標の生成が変わり、エラー化合物の除去結果が変わりうる |
| `--seed` を指定しない | RDKit の座標生成が未シードになり、エラー化合物の除去結果が実行ごとに変わりうる |

版は `uv.lock` で固定されている。`uv lock --upgrade` で上げたときは、
能動学習の数値が変わることを前提にすること。

**`optuna_seed` は渡し続ける。** 決定的にはならないが、渡さないと差がさらに大きい
（実測で最大 0.202 kcal/mol 対 0.073 kcal/mol。`docs/model.md` §3.1・§3.8）。

### 3.2 `--resume` の再現性

`--resume` は完了済みの化合物を再計算しない。状態ファイルに乱数状態を保存して復元する。

**再現するのは §3.1 の表で「する」と書いた範囲だけである。**
ドッキングのスコアは完了分をそのまま使うので当然一致し、やり直したサイクルの
ドッキングも化合物1件ごとのキャッシュから返るので一致する。
一方**学習はやり直すので、`Predict` と `Confidence` は中断しなかった場合と
一致しない場合がある**（§3.1 の最後の行）。

- サイクル *k* の途中で落ちた場合は、サイクル *k* を丸ごとやり直す。
  **ドッキングは `docking_progress.jsonl` から返るので再計算しない**（化合物1件ごとに
  書いてあり、スコアに効く設定と SMILES の指紋で照合する）。学習はやり直す。
- 中途半端な出力ファイルは捨てて書き直すので、出力一式の整合は保たれる。
- 偽のドッキングと偽のモデルで回した場合は**バイト単位で一致する**
  （`tests/test_al_resume.py`。状態の持ち回し自体が正しいことはこれで担保する）。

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

`capabilities.vina` には Vina 本体、配位子変換用の Meeko、受容体変換用の
`mk_prepare_receptor.py`、`mk_prepare_receptor`、`obabel` のいずれかが必要。
`checks` の `prepare_receptor` はこの受容体変換の可否を示す。
能動学習の依存は `optuna_integration.lightgbm` の import まで確認する。
`gpus` には `CUDA_VISIBLE_DEVICES` で見える GPU だけを含める。
空文字列のときは GPU が0枚になり、`capabilities.unidock2` は `false` になる。

### 4.2 `ankyra prep receptor`

受容体をエンジンが受け取る形式にして、結果をキャッシュする。
Vina 用に生 PDB を変換する際は欠損原子や非標準残基を確認する。Meeko が水素を補える場合もあり、
入力に水素が無くても変換できる。PDBFixer による自動修復は行わない。
変換失敗時は構造を修正し、必要に応じて水素を加えるか、準備済みの PDBQT を指定する。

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

キャッシュは入力の内容、出力形式、変換ツールとその版で区別する。
既に目的の形式のファイルを渡した場合は何もせず素通しする。
DMS は Uni-Dock2 では「準備済み」として扱われ、受容体の前処理が飛ぶ
（`docs/engines.md` §2.11 に実測値がある）。

### 4.3 `ankyra prep ligands`

化合物リストを読み、エラー化合物を除いて、エンジンの入力形式で書き出す。

```
ankyra prep ligands --libpath FILE [--format {pdbqt,sdf}] [--idcol NAME]
                    [--outdir DIR] [--max-failure-rate RATE] [--failure-rate-min-samples N] [--seed N]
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

エラー化合物は理由つきで `failed` に出る。PDBQT への変換失敗は `pdbqt_failed`、
SDF の書き出し失敗は `sdf_failed` になる。

### 4.4 `ankyra dock`

```
ankyra dock --engine {vina,unidock2} --pdb FILE --libpath FILE
            (--boxfile FILE | --center X Y Z --size DX DY DZ)
            [--resultpath DIR] [--idcol NAME] [--exhaustiveness N] [--num-modes N]
            [--workers N] [--cpu-per-worker N]          # Vina
            [--gpus SPEC] [--batch-size auto|N] [--max-batch-size N]  # Uni-Dock2
            [--vram-fraction R] [--cache-dir DIR] [--no-cache]
            [--template-sdf FILE] [--core-atom-mapping FILE] [--min-core-atoms N]
            [--is-dump] [--resume | --force] [--seed N] [--max-failure-rate R]
            [--failure-rate-min-samples N] [--dry-run] [--json]
```

`--engine` は `--sf-name` という名前でも受け付ける（能動学習と同じ引数名）。
`unidock` は `unidock2` の別名。`qvina` / `smina` / `gnina` は終了コード2で拒否する。

| 引数 | 意味 |
|---|---|
| `--exhaustiveness` / `--num-modes` / `--cpu-per-worker` | 探索の強さ、ポーズ数、1プロセスのスレッド数。Vina の既定は 8、9、1。Uni-Dock2 の既定は 512、10 で、スレッド数は対象外 |
| `--workers` | 同時に走らせるプロセス数（既定は物理コア数）。Vina のみ |
| `--gpus` | `all`（既定）/ `0,1` のような番号 / 枚数の数値。Uni-Dock2 のみ |
| `--batch-size` | `auto`（既定）か正の整数。整数は初期値の指定と上限を兼ねる。Uni-Dock2 のみ |
| `--max-batch-size` | バッチ件数の上限（既定 2048）。Uni-Dock2 のみ |
| `--vram-fraction` | バッチ件数の目安に使う GPU メモリの割合（0 より大きく 1 以下、既定 0.9）。Uni-Dock2 のみ |
| `--cache-dir` / `--no-cache` | 受容体と GPU 投入件数のキャッシュの場所を指定する、または両方を無効にする |
| `--template-sdf` | テンプレートドッキングの参照化合物（Uni-Dock2 のみ。Vina に渡すと終了コード2） |
| `--core-atom-mapping` | 共通骨格の原子対応を手で指定する JSON（既定は自動） |
| `--min-core-atoms` | 共通骨格とみなす最小の重原子数（既定は参照化合物の重原子数の半分、下限6） |
| `--is-dump` | ポーズファイルを保存する |
| `--resume` | 完了済みの化合物を再計算しない |

**`--gpus` の解釈には曖昧さがある**ので、どう読んだかを必ずログに出す。
加えて、**解決後の値は出力の JSON の `engine_settings` に入る**（下記）。

- `--gpus 0,1` → 0番と1番
- `--gpus 2` → 先頭から2枚
- `--gpus 2,` → 2番だけ（末尾のカンマで番号指定であることを明示できる）
- `--gpus 0` → **0番**（「0枚」という指定は常に無意味なので、番号としか読めない）

親プロセスに `CUDA_VISIBLE_DEVICES` が設定されている場合、**その範囲の中だけで
解釈する**（`nvidia-smi` はこの環境変数を見ないので、絞らないと許可されていない
GPU に計算を投げる）。UUID で指定されている場合も `nvidia-smi` に問い合わせて
番号に直す。**解決できない指定は、全GPUに広げずに終了コード4で止める。**

投入件数は GPU と重原子数の区分ごとに独立して決める。GPU ごとの総メモリ量に
`--vram-fraction` を掛けた量と、空き容量の小さい方を目安に初期値と上限を調整する。
GPU のメモリ使用量を直接制限する機能はない。成功時には増やし、メモリ不足なら
件数を半減させて再分割する。配位子に起因すると判別できた一括失敗も再分割して切り分ける。
`SIGINT`、`SIGTERM` 時は実行中の子プロセスも停止する。

`--core-atom-mapping` は化合物 ID をキーとする辞書か、`--libpath` の行順に対応する
一覧で指定する。一覧中の `null` は自動計算を示す。`al` の初期リストにだけある化合物には
辞書で指定する。除外やバッチ分割があっても ID ごとの対応は変わらない。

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
出力先に `progress.jsonl` がある場合、空ファイルでも `--resume` か `--force` が必要。
両方の指定も、両方の省略も終了コード2になる。既存の進捗を消してやり直すときにだけ
`--force` を使う。別の出力先ならそのまま新規実行できる。`--resume` のときは、
今回の入力にない ID を無視し、入力にある ID は SMILES、原子対応、受容体、ボックス、
探索条件、ポーズ保存の有無などを照合する。中断で書きかけの末尾行は読み飛ばす。
途中行の破損、設定不一致、旧形式の履歴は `resume_config_mismatch`（終了コード2）になる。
旧形式のまま続行するには以前の版を使う。新規実行には別の出力先を指定する。

`dock --resume --dry-run` では、今回の入力のうち完了済みの件数（失敗を含む）を
`n_resumed`、残件数を `n_targets` に返す。残り0件なら予定コマンドは空で見積りは0秒。
進捗の修復・受容体変換・ファイル出力はしない。準備済みの受容体は内容を直接照合する。
生 PDB のときは、履歴に保存した元の PDB と変換物の SHA-256 を使って元の入力と設定を確認する。
`receptor_check: pending_conversion` は件数が暫定であり、本実行で変換後の内容を再照合することを示す。
これらのハッシュが無い従来の形式2では、生 PDB の dry-run は終了コード2になる。
同一の変換済み受容体を渡すか、通常の `--resume` で照合できる。

#### 失敗した化合物をやり直す（`--retry-failed` は作らない）

失敗した化合物は**計算済みとして記録され、自動では再試行されない。**
`--resume` は `progress.jsonl` を読むので、失敗した化合物も「済み」として飛ばす。
一時的な GPU のエラーなどでやり直したい場合は、**失敗一覧から別の化合物リストを
作って、別の出力先で走らせる。**

```bash
# 1. 失敗した化合物の ID を結果の JSON から取り、SMILES は**元の化合物リスト**から引く
mkdir -p out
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
| `unidock2` | `engine` `exhaustiveness` `num_pose` `search_mode` `template_docking` `gpus`（**実際に使った番号**） `batch_size` `initial_batch_size` `initial_batch_sizes`（GPU 別） `max_batch_size` `vram_fraction` |

`vina` の場合は `seed`（エンジンに渡した値）と `seed_is_auto` も入る。
**`seed_is_auto` が真なら、その実行は再現しない**（`--seed` 省略または `--seed 0`。
Vina 1.2.7 は `seed == 0` で `auto_seed()` を呼ぶ）。

`ankyra al` も同じ `engine_settings` を出す。**1件も計算しなかった場合は `null`** になる
（全件が再開済みだった場合、および前処理や共通骨格で全件落ちた場合）。
`null` なら**エンジンを一度も呼んでいない**ので、GPU を使ったかどうかもこれで判別できる。
スキーマは `ankyra schema al_result` / `ankyra schema dock_result` で取れる。

`--resume` で全件が完了済みだった場合はエンジンを立てないので **`null`** になる。
鍵は常にあるので、鍵の有無で場合分けする必要はない。

**`--no-cache` のときの中間受容体は `<出力先>/.ankyra-work/` に置く。**
入力の隣や出力先の直下に置くと、`--resultpath` を省略したときに利用者の
既存ファイル（`alpha.prepared.pdbqt` など）を上書きしてしまう。
この専用ディレクトリの中は本ツールのものなので、再開時に作り直してよい。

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
          [--workers N] [--cpu-per-worker N] [--num-modes N]
          [--gpus SPEC] [--batch-size auto|N] [--max-batch-size N] [--vram-fraction R]
          [--template-sdf FILE] [--core-atom-mapping FILE] [--min-core-atoms N]
          [--cache-dir DIR] [--no-cache] [--seed N] [--resume | --force] [--dry-run] [--json]
```

| 引数 | 既定 | 意味 |
|---|---|---|
| `--libpath` | （必須） | 化合物リストCSV |
| `--pdb` | （必須） | 受容体PDB |
| `--initial-libpath` | なし | 初期化合物リスト。**1サイクル目に必ずドッキングする** |
| `--restart-path` | `Skip` | 既にドッキング済みのCSV。`Skip` で無効 |
| `--n-repeat` | Vina 8、Uni-Dock2 512 | `dock` の `--exhaustiveness` に対応する |
| `--sample-num` | 100 | 1サイクルあたりのドッキング化合物数 |
| `--max-iter` | 10 | 最大サイクル数 |
| `--max-score-cutoff` / `--min-score-cutoff` | 0.0 / -20.0 | 学習に使うスコアの範囲（両端を含めない） |
| `--degrees` / `--nbits` | 2 / 2048 | フィンガープリントの半径とビット幅 |
| `--sf-name` | `vina` | エンジン名。`unidock` は `unidock2` の別名 |
| `--is-dump` | 偽 | ポーズファイルを保存する |
| `--eps` | — | **廃止済み。受け付けるが無視する** |

`--n-repeat` を明示した場合は指定値を探索の強さに使う。ポーズ数、CPU・GPU の並列数、
バッチ、テンプレート、キャッシュの指定と既定値は §4.4 と同じ。

リスト間で ID と SMILES が同じ化合物は `--restart-path`、`--initial-libpath`、`--libpath` の順に
優先して1件にまとめる。再開用リストにある化合物を再度ドッキングしない。
同じ ID に異なる SMILES がある場合は終了コード2で拒否する。

#### `--initial-libpath` は初回に全件計算する

`--initial-libpath` に渡した化合物は、**1サイクル目に必ず全件計算する。**
3.3.3 の選択式には通さず無条件に含め、残りの枠（`--sample-num` 件）を選択式で埋める。

そうしないと初期リストが一部しか計算されない。初期化合物の3つの値は 3.3.1 により
すべて `-3.0` だが、主リストの化合物の予測がそれより低くなると、確信度順の枠を
主リストが取ってしまう（主リスト12件・初期8件・`--sample-num 2` の初回10件に
初期化合物が5件しか入らない例が報告された）。

- **選択式そのもの（3.3.3）は変えていない。** 例外はループ側に置いてある。
- エラー化合物の除去（3.3.4）は初期リストにも効く。計算に投げられない化合物を
  無条件に投げる意味は無いので、落とした件数は選択側と合わせて数える。
- 2サイクル目以降は `--sample-num` 件だけで、初期リストの扱いは特別でない。

#### `--seed 0` は Vina では再現しない

**Vina 1.2.7 は `seed == 0` のとき内部で `auto_seed()` を呼ぶ。** そのため
`--seed 0` を渡しても実行ごとに別の種が使われ、スコアが変わる
（同じ入力で最良スコアが -6.423 と -6.487 になった実測がある）。

本ツールは**この値を書き換えない**（渡された 0 をそのままエンジンに渡す）。
0 を別の値にすり替えると、利用者が指定した種と実際に使われた種が食い違う。
**自動シードになる条件は2つある。** `--seed` を指定しない場合と、`--seed 0` の場合。
どちらも出力の `engine_settings.seed_is_auto` が真になり、警告も出る。
**正の整数を指定すれば** Vina は決定的である。
能動学習側の乱数（`numpy.random.seed(0)`）は 0 でも問題なく働くので、
影響するのは Vina のドッキングのスコアだけである。

#### 出力（`PLAN.md` 3.3.8。ファイル名と列構成を変えない）

| ファイル | 内容 |
|---|---|
| `docked_library_iter_{i}.csv` | 計算済み化合物の一覧（`FP` 列は落とす） |
| `predicted_list.csv` | 未計算化合物の一覧。毎サイクル上書き |
| `lgbm_model_{i}.pkl` | 3モデルのリスト |
| `model_result_{i}.txt` | 相関係数・R2・誤差・スコアの最大最小・件数 |
| `chart_{i}.csv` | サイクルごとの四分位点・相関係数・件数の累積表 |
| `activelearning.log` | ログ |
| `al_state.json` | 再開のための状態（`PLAN.md` 3.3.8 の一覧には無い。`--resume` が読む）。落とした化合物の一覧も入るので、再開しても同じ失敗が報告される |
| `docking_progress.jsonl` | 化合物1件ごとのドッキング結果の履歴（同上）。サイクルの途中で中断しても、やり直すときに完了分を再計算しない |

`chart_{i}.csv` のヘッダは
`q0, q25, q50, q75, q100, coeficient, n_eval, n_remain, n_lib_total`
である。**`coeficient` の綴りは直さない**（既存実装のまま）。

`model_result_{i}.txt` の `RMSE` の行には `mean_squared_error` の値が入る
（**平方根を取らない**）。数値を変えてはいけないのでラベルの誤りは直さず、
正しい平方根の値は `RMSE_corrected` という別の行として足している。

#### `--resume`（再開）

`al_state.json` または `docking_progress.jsonl` がある場合は、`--resume` で再開するか、
`--force` で AL の進捗を初期化する。どちらも指定しない場合と併用した場合は終了コード2。
`--dry-run` では初期化しない。再開に使う `al_state.json` は
初回の選択前（`cycle=0`）と、各サイクルの完了時に書く。

- `--resume` は最後に完了したサイクルの次から続ける。中断したサイクルの計算済み分は
  `docking_progress.jsonl` から読み、学習はやり直す。1サイクル目の中断も同じ扱いにする。
- 状態にはサイクル番号、計算済み・未計算の化合物、`chart` の累積行、初期・再開リスト件数、
  失敗一覧、乱数状態、入力と設定を保存する。形式は JSON で、未定義の数値は `null` とする。
  フィンガープリントは SMILES から復元する。
- `--max-iter` は増やせる。結果に影響する設定（探索の強さ、ポーズ数、`--is-dump`、
  `--min-core-atoms` など）と入力ファイルの内容を照合する。
- `al_state.json` がなければ `resume_state_missing`、旧形式や設定の不一致は
  `resume_config_mismatch` で終了する（いずれも終了コード2）。
  旧形式の結果を引き継ぐには以前の版を使う。新規実行には別の出力先を指定する。

再現性については §3.2（再現するのはドッキングのスコアまでで、`Predict` と `Confidence` は再現しない）。

ドッキング失敗は計算済み一覧に残る。相関係数などの集計には `Docking` と `Predict` の
両方が有限な組だけを使う。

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
現在の名前:

| 名前 | 内容 |
|---|---|
| `common` / `box` | 共通の引数、ボックスの指定 |
| `doctor` / `run_manifest` | 環境検査の出力、実行の記録 |
| `dock_result` / `al_result` | ドッキングと能動学習の**結果**。正常終了と部分失敗で形は同じ（失敗の有無は `n_failed` と `failed` で見る） |
| `prep_receptor_result` / `prep_ligands_result` | 前処理の結果 |
| `dry_run_result` | `--dry-run` の結果。**本番とは別の形**（計算していないので `summary` も `failed` も無い） |
| `dock_arguments` / `al_arguments` / `prep_receptor_arguments` / `prep_ligands_arguments` / `doctor_arguments` | 各コマンドが受け付ける**項目**。`--config` のファイルにも同じ名前で書ける |

引数のスキーマは**コマンドの定義から自動生成する**。手で書いた一覧は引数を足した
ときに嘘になるので、実際に受け付ける引数から作る（テストで一致を検査している）。
既定値は載せない（引数の既定はすべて `None` で、実際の既定は処理側にある。§2）。

結果のスキーマは**知らないキーを許す**。出力に項目を足すことは呼び出し側を
壊さないが、スキーマで禁じると足せなくなる。逆に、ここに宣言したキーが消えたら
テストが落ちる。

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
実際に使用した GPU の情報、開始時刻、終了時刻、終了コードが入る。GPU を使わない場合の `gpus` は空配列。形は `ankyra schema run_manifest` で取れる。

### 5.5 ログ

標準エラー出力に出す。`--log-format json` で1行1件の JSON（JSON Lines）になる。

```json
{"level":"WARNING","ligand_id":"C7","logger":"ankyra.engine","message":"配位子が失敗した","time":"2026-11-28T15:00:00+0000"}
```

`--json` を付けたときは、標準エラー出力への出力を警告以上に絞る（進捗を出さない）。
