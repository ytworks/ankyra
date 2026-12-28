# ankyra

[English](README.md) | **日本語**

[![CI](https://github.com/ytworks/ankyra/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ytworks/ankyra/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![Container images](https://img.shields.io/badge/ghcr.io-ytworks%2Fankyra-blue?logo=docker)](https://github.com/ytworks/ankyra/pkgs/container/ankyra)

**ankyra は、AI エージェントやスクリプトから直接操作することを前提にしたドッキング自動化ツールである。**
機能は3つに絞っている。

1. **AutoDock Vina によるドッキング** — CPU。化合物1件ごとにプロセスを立てて並列に走らせ、設定は Vina の標準のまま
2. **Uni-Dock2 によるドッキング** — GPU。投入件数の自動調整、複数GPU並列、テンプレートドッキング
3. **能動学習** — 上の2つのどちらかをエンジンにして、次にドッキングする化合物を選ぶ

どのコマンドも標準出力に1個の JSON オブジェクトだけを出せる。終了コードは固定で、引数と結果の
JSON Schema も取り出せるので、エージェントは実行する前に自分の呼び出しを検査できる。

結合自由エネルギー計算（GBSA / FEP / MM-PBSA）はスコープ外である。
ほかのエンジン（`qvina` / `smina` / `gnina`）は終了コード2で拒否する。

## 特長

- **CPU で Vina。** 化合物1件に Vina のプロセスを1つ（`--cpu 1`）立てて並列に走らせる。Vina 自身の `--batch` より速いことを実測で確かめている（[docs/engines.md](docs/engines.md) §1.5）。探索の強さ・ポーズ数・1プロセスのスレッド数はそれぞれ独立した引数である。
- **GPU で Uni-Dock2。** Uni-Dock2 には投入件数を指定する引数が無いので、1回の呼び出しに渡す化合物の件数を ankyra が決める。控えめな件数から始め、うまくいけば1.5倍に広げ、メモリ不足なら半分にしてバッチを分割し直す。1件まで割っても失敗する化合物は、全体を止めずに理由つきの失敗として記録する。学習した件数はキャッシュし、次の実行はそこから始める。複数GPU は1枚につき1ワーカで、共通のキューから仕事を取る。
- **テンプレートドッキング（Uni-Dock2）。** 参照化合物はエンジンを呼ぶ前に検証する（1分子だけか、3次元座標を持つか、ボックスの中にあるか）。参照化合物との最大共通部分構造が小さすぎる化合物はエンジンに渡さず、失敗（`no_common_core`）として報告する。
- **能動学習。** Morgan フィンガープリントで学習した LightGBM のアンサンブルがドッキングのスコアとその不確実性を予測し、各サイクルで「予測が良い化合物」と「不確実性が大きい化合物」を混ぜてドッキングする（[能動学習の仕組み](#能動学習の仕組み)）。`--resume` で再開できる。
- **エージェントとの固定した約束。** 標準出力は JSON、標準エラー出力は人間向けのログ、固定した終了コード、ヒントつきの1行 JSON のエラー、JSON Schema、`--dry-run`、出力先ごとの `run_manifest.json`（[AI エージェントから使う](#ai-エージェントから使う)）。
- **版をすべて固定し、検証したイメージ。** ベースイメージは digest で固定し、Vina のバイナリと Uni-Dock2 のパッケージは sha256 を照合し、Python の依存は `uv.lock` から入れる。

## 動作環境

- **Linux（x86_64）。** 組んで試験しているのはこの環境だけである。イメージも `linux/amd64` のみ。
- **Docker**、またはソースから動かす場合は **Python 3.10 以上と [uv](https://docs.astral.sh/uv/)**。
- **Uni-Dock2 を使う場合:** NVIDIA の GPU、CUDA 13 に対応したドライバ（イメージは Uni-Dock2 の `cuda13` ビルドを使う）、Docker で動かすなら NVIDIA Container Toolkit。NVIDIA RTX PRO 6000 Blackwell（sm_120）の1枚と2枚で動かしている。

## クイックスタート（Docker）

ビルド済みのイメージを GitHub Container Registry に公開している。`cpu` イメージで Vina と
能動学習が動き、`gpu` イメージはそれに Uni-Dock2 を足したものである。

以下のコマンドは、コンテナを自分の利用者で動かし（書き出したファイルが自分のものになる）、
ankyra のキャッシュを作業ディレクトリに置く。`--user` を付けないとコンテナは UID 1000 で動くので、
自分の UID が 1000 でなければ作業ディレクトリに書き込めない。

### 1. この機械で何が動くかを確かめる

```bash
docker run --rm --user "$(id -u):$(id -g)" -e ANKYRA_CACHE_DIR=/work/.ankyra-cache \
  -v "$PWD:/work" ghcr.io/ytworks/ankyra:cpu doctor --json
```

出力の `capabilities` が、どのエンジンが使えるかを示す（例: `{"unidock2": false, "vina": true}`）。
少なくとも一方のエンジンが使えれば終了コードは 0、どちらも使えなければ 4 になる。

### 2. 同梱の試験データを Vina でドッキングする

リポジトリには小さな試験データが入っている。ストレプトアビジンの受容体（PDB 1STP、901原子）、
その天然リガンドであるビオチンを含む化合物5件、ビオチンの結合部位を囲むボックスである。

```bash
git clone https://github.com/ytworks/ankyra.git
cd ankyra
docker run --rm --user "$(id -u):$(id -g)" -e ANKYRA_CACHE_DIR=/work/.ankyra-cache \
  -v "$PWD:/work" ghcr.io/ytworks/ankyra:cpu \
  dock --engine vina --pdb tests/fixtures/receptor.pdb \
       --libpath tests/fixtures/compounds.csv --boxfile tests/fixtures/box.csv \
       --resultpath out/ --seed 42 --json
```

30秒ほどで終わる。標準出力の JSON は次のようになる（一部を省略した）。

```json
{
  "engine": "vina",
  "engine_settings": {"cpu_per_worker": 1, "engine": "vina", "exhaustiveness": 8,
                      "num_modes": 9, "seed": 42, "seed_is_auto": false, "workers": 5},
  "failed": [],
  "failure_rate_exceeded": false,
  "n_unprocessed": 0,
  "n_docked": 5,
  "n_failed": 0,
  "output": {"progress": "out/progress.jsonl", "results_csv": "out/docking_results.csv"},
  "summary": {"best_score": -7.46, "mean_best_score": -5.4648, "n_failed": 0,
              "n_succeeded": 5, "n_total": 5, "worst_score": -2.555}
}
```

`out/docking_results.csv` は化合物1件につき1行である。`Docking` が最良スコア（kcal/mol）。

```csv
ID,SMILES,Docking,mean_score,min_score,max_score,intra,n_poses,pose_path,error
CMP-001,CCO,-2.555,-2.163777777777778,-2.555,-1.779,0.0,9,,
CMP-004,O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12,-7.46,-5.855888888888889,-7.46,-5.423,-0.304,9,,
```

### 3. Uni-Dock2 で GPU を使ってドッキングする

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e ANKYRA_CACHE_DIR=/work/.ankyra-cache \
  -v "$PWD:/work" ghcr.io/ytworks/ankyra:gpu \
  dock --engine unidock2 --pdb receptor.pdb --libpath compounds.csv --boxfile box.csv \
       --resultpath out/ --gpus all --json
```

### 4. 能動学習を回す

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e ANKYRA_CACHE_DIR=/work/.ankyra-cache \
  -v "$PWD:/work" ghcr.io/ytworks/ankyra:gpu \
  al --libpath library.csv --pdb receptor.pdb --boxfile box.csv \
     --sf-name unidock2 --gpus all --batch-size auto --sample-num 500 --max-iter 10 \
     --resultpath out/ --seed 42 --json
```

CPU で同じループを回すなら、`cpu` イメージと `--sf-name vina` を使う。

### イメージのタグ

`main` への push で `cpu`、`gpu`、`latest` を更新する。版つきのイメージは、`pyproject.toml` の
版と一致するリリースタグ（例 `v0.1.0`）を push したときだけ公開する。どちらの場合もコミットの
短い SHA を付けたタグを公開する。

| タグ | 中身 |
|---|---|
| `cpu`, `latest` | Vina 1.2.7 と能動学習（約 2 GB） |
| `gpu` | `cpu` の全部に Uni-Dock2 0.6.3（`cuda13` ビルド）を足したもの（[コンテナ内のファイル容量は約 4 GB](docs/engines.md#54-gpu-イメージのベースは素の-ubuntu-にした実測で決定)） |
| `cpu-0.1.0`, `gpu-0.1.0` | ankyra の版を固定する |
| `cpu-<sha>`, `gpu-<sha>` | コミットを固定する（短い SHA） |

### ファイルの所有者とキャッシュの別の扱い方

`--user` の代わりに、自分の UID/GID でイメージを組み直してもよい。その場合はキャッシュを
作業ディレクトリではなく名前つきのボリュームに置ける。

```bash
docker build -f docker/Dockerfile --target cpu \
  --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t ankyra:cpu .
docker run --rm -v ankyra-cache:/home/ankyra/.cache -v "$PWD:/work" ankyra:cpu doctor --json
```

キャッシュに入るのは、前処理した受容体と、学習した GPU の投入件数である。既定の置き場所は
`~/.cache/ankyra` で、`ANKYRA_CACHE_DIR` で変えられる。Docker Compose で同じことをする例が
[docker/compose.yaml](docker/compose.yaml) にある。

`gpu` のターゲットを組むには、Uni-Dock2 の conda チャンネルに届く必要がある。このチャンネルは
**平文 HTTP のみ**で配信されている。ネットワークが遮断している場合は、届く機械で組むか、
公開済みのイメージを使う。

## ソースから導入する

CI が実行しているのと同じ手順である。

```bash
git clone https://github.com/ytworks/ankyra.git
cd ankyra
uv sync --frozen                                  # uv.lock のとおりに依存を入れる
sudo apt-get install -y --no-install-recommends libgomp1   # LightGBM が要求する OpenMP ランタイム

# AutoDock Vina 1.2.7（静的リンクのバイナリ）。sha256 は docs/engines.md §1.2 に記録してある
curl -fsSL -o vina https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64
echo "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644  vina" | sha256sum -c -
chmod 0755 vina && sudo mv vina /usr/local/bin/vina

uv run ankyra doctor --json
```

Vina 用に化合物を PDBQT にする Meeko は、Python の依存として一緒に入る。
受容体の生 PDB は欠損原子や非標準残基を確認する。Meeko が水素を補える場合もある。
変換に失敗したら構造を修正し、必要に応じて水素を加えるか、準備済みの PDBQT を渡す。
Ankyra は PDBFixer による自動修復を行わない。

Uni-Dock2 は Python 3.10 の専用環境で外部コマンドとして動く。検証済みの環境があれば、
その `bin` を `PATH` の末尾に足して `unidock2 --version` を確認する。新たに導入する場合は
[docker/Dockerfile](docker/Dockerfile) の GPU 段を参照。平文 HTTP で配布される3書庫は
固定した SHA256 と照合し、その書庫から作ったローカルチャンネルを使って導入する。
残りの依存は HTTPS で conda-forge から取得する。詳細は [docs/engines.md](docs/engines.md) §2.1 を参照。

## コマンド

| コマンド | 内容 |
|---|---|
| `ankyra doctor` | 実行環境を検査し、どのエンジンが使えるか（`capabilities`）、GPU、ドライバと CUDA の版を返す |
| `ankyra schema [NAME]` | 全コマンドの引数と結果の JSON Schema を出す |
| `ankyra prep receptor` | 受容体の PDB を PDBQT（Vina 用）か DMS（Uni-Dock2 用）にしてキャッシュする |
| `ankyra prep ligands` | 化合物 CSV を PDBQT（1化合物1ファイル）か SDF にする。前処理できない化合物は除く |
| `ankyra dock` | 化合物リストを `vina` か `unidock2` でドッキングする |
| `ankyra al` | どちらかのエンジンで能動学習を回す |

ほとんどのコマンドに共通の引数:

| 引数 | 意味 |
|---|---|
| `--json` | 標準出力を1個の JSON オブジェクトだけにする |
| `--config FILE` | YAML か JSON のファイルから引数を読む。コマンドライン引数がファイルを上書きする。知らない項目はエラーにする |
| `--log-format {text,json}` | 標準エラー出力に出すログの形式（`json` は JSON Lines） |
| `--seed N` | 乱数シード（[再現性](#再現性)を参照） |
| `--dry-run` | 何も実行せず、解決後の設定・実行予定のコマンド・見積りを出す |
| `--resume` | （`dock`、`al`）出力先で完了済みの分をやり直さない |

`dock`、`al`、`prep ligands` は今回の確定件数が `--failure-rate-min-samples`（既定20）に達してから
失敗率を判定する。`--max-failure-rate`（既定 1.0）を超えると新規投入を止め、実行中の結果を
回収して終了コード3で終わる。上限0なら最初の失敗で停止する。20件未満の実行でも
JSON の `failure_rate_exceeded` と `n_unprocessed` で超過の有無と未処理件数を確認できる。

`al` は選択後の前処理失敗も含め、今回の全サイクルの新規確定分で判定する。
再利用分と選択前の除外は数えない。`stopped_cycle` に中断したサイクル番号が入り、
`n_unprocessed` はそのサイクル内の未確定件数を示す。`--resume` で確定分を再利用し、
残りを処理してから学習する。再開時に上限と判定開始件数を変更できる。

`dock` と `al` は出力先に既存の進捗がある場合、終了コード2で止まる。`--resume` で続行するか、
別の出力先を指定する。進捗を初期化するときだけ `--force` を使う。
同じ出力先には同時に書き込めない。新規実行が1件も記録せず環境エラー（終了コード4）で
終わった場合は、環境を直して同じコマンドで再実行できる。
`dock --resume --dry-run` は進捗を変更せず残件数を返す。生 PDB の場合は本実行で変換物を照合するまで暫定値になる。

### `dock` と `al` の主な引数

| 引数 | エンジン | 意味 |
|---|---|---|
| `--sf-name`（`dock` では `--engine` も可） | 両方 | `vina` か `unidock2`（`unidock` は別名） |
| `--exhaustiveness`（`al` は `--n-repeat`）、`--num-modes` | 両方 | 探索の強さとポーズ数。既定は Vina が 8 と 9、Uni-Dock2 が 512 と 10 |
| `--workers`, `--cpu-per-worker` | Vina | 並列に走らせるプロセス数（既定は物理コア数）と、1プロセスのスレッド数（既定 1） |
| `--gpus` | Uni-Dock2 | `all`（既定）、`0,1` のような番号、`2` のような枚数。`0` は0番の意味になる。`CUDA_VISIBLE_DEVICES` が設定されていれば、その範囲の中で解釈する |
| `--batch-size`, `--max-batch-size`, `--vram-fraction` | Uni-Dock2 | 投入件数（`auto` が既定。整数を指定するとそれが上限になる）、投入件数の上限、GPU ごとの投入件数の目安となるメモリ割合（既定 0.9。使用量の上限は保証しない） |
| `--template-sdf`, `--core-atom-mapping`, `--min-core-atoms` | Uni-Dock2 | テンプレートドッキング |
| `--is-dump` | 両方 | ポーズファイルを保存する |
| `--cache-dir`、`--no-cache` | 両方 | 受容体と GPU 投入件数のキャッシュの場所を指定するか、無効にする |

`al` の全引数を含む完全な仕様は [docs/cli.md](docs/cli.md) にある。

### 入力

- **化合物リスト:** `SMILES` 列と ID 列（既定は `ID`。`--idcol` で変えられる）を持つ CSV。全列を文字列として読むので、`007` や `1e5` のような ID もそのまま保たれる。列が無い、セルが空、ID が重複している場合はエラーにする。RDKit が扱えない SMILES は読み込みの時点ではエラーにせず、後の段階で理由つきで除く。
- **ボックス:** `X,Y,Z,DX,DY,DZ`（中心座標と各辺の長さ）をヘッダに持ち、データ行がちょうど1行の CSV を `--boxfile` で渡すか、`--center X Y Z --size DX DY DZ` で指定する。どちらか一方だけを与える。ボックスは結果を根本から変えるので、サイズに既定値は無い。

### 出力

`ankyra dock`:

| ファイル | 内容 |
|---|---|
| `docking_results.csv` | `ID,SMILES,Docking,mean_score,min_score,max_score,intra,n_poses,pose_path,error`。`Docking` は最良スコアで、失敗した化合物は空欄 |
| `progress.jsonl` | 完了した化合物1件につき1行。`--resume` が読む。追記のみなので、途中で落ちても壊れない |
| `poses/` | ポーズファイル。`--is-dump` のときだけ書く |
| `run_manifest.json` | 解決後の設定、エンジンの版、入力ファイルの SHA256、シード、ホスト、GPU、開始・終了時刻、終了コード |

`ankyra al`:

| ファイル | 内容 |
|---|---|
| `docked_library_iter_{i}.csv` | それまでにドッキングした化合物 |
| `predicted_list.csv` | まだドッキングしていない化合物と予測値。毎サイクル上書きする |
| `lgbm_model_{i}.pkl` | 学習に成功したサイクル *i* の3モデルのリスト |
| `model_result_{i}.txt` | 相関係数、R²、誤差、スコアの範囲、件数 |
| `chart_{i}.csv` | サイクルごとの四分位点・相関係数・件数の累積表 |
| `activelearning.log` | ログ |
| `al_state.json`, `docking_progress.jsonl` | `--resume` が使う状態 |
| `run_manifest.json` | 上と同じ |

`model_result_{i}.txt` の `RMSE` の行の中身は平均二乗誤差で、平方根を取った値は
`RMSE_corrected` の行にある。`chart_{i}.csv` のヘッダでは、相関係数の列名は `coeficient` と綴る。

## AI エージェントから使う

ankyra は、呼び出す側のプログラムに対して次のことを約束する。

**標準出力は機械が読むもの、標準エラー出力は人間が読むもの。** `--json` を付けると、標準出力は
1個の JSON オブジェクトだけになる。進捗・ログ・警告は標準エラー出力に出る。進捗バー、色付きの出力、
確認のプロンプトは無く、入力を待つことも無い。

**終了コードは固定である。**

| コード | 意味 |
|---|---|
| 0 | 全件成功 |
| 1 | 想定外の失敗 |
| 2 | 引数または設定の誤り |
| 3 | 化合物の失敗あり（処理済みの結果は出力済み） |
| 4 | 実行環境の不足（エンジンが無い、GPU が無い、キャッシュに書けない など） |

**エラーは標準エラー出力に1行の JSON で出る。** `code` は分岐に使ってよい安定した識別子で、
`hint` には次に取るべき操作が必ず入る。

```json
{"code": "retired_engine", "details": {"retired": ["qvina", "smina", "gnina"], "supported": ["vina", "unidock2"]}, "hint": "--sf-name には vina か unidock2 を指定すること", "message": "エンジン 'gnina' は廃止した"}
```

`code` の一覧は [src/ankyra/errors.py](src/ankyra/errors.py) の `ErrorCode` にある。失敗した化合物は
結果の `failed` に、`id`、`no_common_core` のような `reason`、`detail` つきで並ぶ。

**スキーマ。** `ankyra schema` で全部、`ankyra schema NAME` で1つを出す。名前は `common`、`box`、
`doctor`、`run_manifest`、`dock_result`、`al_result`、`prep_receptor_result`、`prep_ligands_result`、
`dry_run_result` と、各コマンドの `<コマンド>_arguments` である。引数のスキーマは実際の引数定義から
生成しており、一致することをテストで検査している。結果のスキーマは知らないキーを許すので、
出力に項目が増えても呼び出し側は壊れない。`common` は共通の `json_output`、`log_format`、
`seed` だけを含む。その他の項目は各コマンドの引数スキーマで確認する。

出力先の確定後に変換失敗などで実行が終了した場合は、前回の `run_manifest.json` を保持し、
`run_manifest.failed.json` に記録する。入力の検証失敗や `--dry-run` ではどちらも変更しない。

**実際に何が走ったか。** 結果の `engine_settings` に解決後のエンジン設定が入る。実際に立てた Vina の
プロセス数、実際に使った GPU の番号、投入件数、Vina が自動シードを使ったか（`seed_is_auto`）などである。
エンジンを一度も呼ばなかった場合（`--resume` で全件が完了済みだった場合など）は `null` になる。

**引数。** `--sample-num` と `--sample_num` のどちらも通る。省略形は通らない。`--js` は `--json` の
略としては受け付けず、エラーにする。

**タイムアウト。** ドッキングや受容体の前処理は、本番規模では何時間もかかる。ankyra が外部コマンドに
置くタイムアウトの既定は1時間以上である。呼び出す側で短いタイムアウトをかけないこと。

エージェントの典型的な手順:

1. `ankyra doctor --json` — どのエンジンが使えるかを確かめる。
2. `ankyra schema dock_arguments` — どの引数があるかを確かめる。
3. `ankyra dock ... --dry-run --json` — 解決後の設定と実行予定のコマンドを確かめる。
4. `ankyra dock ... --json` — 実行し、終了コードで分岐して `failed` を読む。

失敗した化合物は自動では再試行しない。`--resume` も完了済みとして飛ばす。やり直すときは
`failed` から新しい化合物リストを作り、別の出力先で走らせる。そのためのスクリプトは
[docs/cli.md](docs/cli.md) §4.4 にある。

## 能動学習の仕組み

化合物リストを全件ドッキングするのは高くつく。`ankyra al` は各サイクルで一部だけをドッキングし、
得られたスコアでモデルを学習し、そのモデルで次にドッキングする化合物を選ぶ。

1. **初期値。** 化合物リストの行の順に化合物1件につき1つの乱数を引き、スコア・予測値・不確実性の
   初期値にする。`--initial-libpath` の化合物は -3.0 から始まり、1サイクル目に必ずドッキングする。
   `--restart-path`（以前のドッキング結果の CSV）の化合物は、そのドッキングのスコアから始まる。
   リスト間で ID と SMILES が同じなら再開用、初期、主リストの順に優先して1件にまとめる。
   同じ ID の SMILES が異なるとエラーになる。
2. **選択。** 未計算の化合物を予測スコアの低い（良い）順に並べ、先頭から
   `top_n = int((0.5 + 0.5 × r) × n)` 件を取る（`r` は新たに引いた乱数、`n` は `--sample-num`）。
   残りの枠は不確実性の大きい化合物で埋める。つまり毎サイクル、活用と探索を混ぜる。
3. **除去。** RDKit で読めない、3次元座標を作れない、MMFF の短い最適化で例外が出る化合物と、
   C・H・O・N・F・P・S・Cl・Br 以外の元素を含む化合物を除き、件数を数える。
4. **ドッキング。** Vina か Uni-Dock2 で計算する。`--n-repeat` は探索の強さを指定する（既定は Vina 8、Uni-Dock2 512）。
5. **学習。** `--min-score-cutoff` と `--max-score-cutoff`（既定 -20 と 0。両端を含めない）の範囲外の
   スコアは学習に使わない。ドッキング済み化合物の20%を評価用に取り分け、残りを3つの fold に分ける。
   Morgan フィンガープリント（`--degrees`、`--nbits`）で LightGBM のモデルを3つ学習する。各モデルは
   別々の fold で検証し、Optuna の LightGBM Tuner でパラメータを調整する。
6. **予測。** 3つのモデルで全化合物を予測し、平均を `Predict`、標準偏差を `Confidence`（不確実性）にする。
7. `--max-iter` サイクルに達するまで繰り返す。

知っておくとよい挙動:

- ドッキング済みの化合物が少なすぎて LightGBM が学習できないサイクルでも、ループは止まらない。
  そのサイクルは `cycles[]` で `"trained": false` になり、予測値は前のサイクルのまま残る。
  `training_failures` に理由を残し、`outputs.model` を省く。そのサイクルのモデルファイルは残さない。
- `--resume` には、最初の選択前と各サイクル終了時に保存した `al_state.json` が必要。
  `--max-iter` は増やせる。状態がない場合や設定の不一致は終了コード2になる。
  旧形式の結果を引き継ぐには以前の版を使う。新規実行には別の出力先を指定する。
- モデルの学習は、利用者が設定していなければ `OMP_NUM_THREADS=8` で動く。上限を置かないと LightGBM が
  全コアを使い、約750倍遅くなることを実測している（[docs/model.md](docs/model.md) §3.6）。

選択式、手順の順序、乱数の使い方は変えてはいけない不変条件である。照合用の実装との一致、
ゴールデンファイル、乱数の呼び出し列の記録をテストで検査している。[PLAN.md](PLAN.md) §4 を参照。

## 再現性

| 対象 | 同じ `--seed` で再現するか |
|---|---|
| ドッキングのスコア（`Docking`） | **する**（シードが 0 でなければ） |
| 除去される化合物 | **する**（シードを RDKit の3次元座標生成に渡す） |
| 選択に使う乱数 | **する** |
| 予測値（`Predict`、`Confidence`） | **しない。** Optuna の LightGBM Tuner はシードを固定しても決定的でない。20回の繰り返しで5回ずれ、差は最大 0.073 kcal/mol だった |
| その予測に基づく化合物の選択 | **しない場合がある。** 予測値が近い化合物同士は順序が入れ替わりうる |

- **`--seed 0` では Vina は再現しない。** Vina 1.2.7 は 0 を受け取ると自分で乱数の種を選ぶ。
  `--seed` を省略した場合も同じである。ankyra は値を書き換えずにそのまま渡し、
  `engine_settings.seed_is_auto` を `true` にして警告を出す。正のシードを使うこと。負の値は受け付けない。
- `optuna` / `lightgbm` / `scikit-learn` / `numpy` / `rdkit` の版が変わると数値は変わる。
  版は `uv.lock` で固定している。
- パラメータ調整の方式は仕様の一部なので、予測を決定的にするために変えることはしない。

詳細は [docs/cli.md](docs/cli.md) §3 と [docs/model.md](docs/model.md) §3.8 にある。

## 制約

- **`python -O` では動かない。** 選択の段には、化合物が1件も失われていないことを確かめる `assert` が
  仕様として含まれている。`-O` はそれを削除してしまう。
- CLI のメッセージ、ログ、`docs/` の文書は日本語のみである。
- 対応する環境は Linux（x86_64）だけである。
- GPU のテストは CI では走らない（GitHub の走らせ手に GPU が無いため）。1枚と2枚の実機で手動で
  走らせている（[開発](#開発)を参照）。
- `gpu` イメージを組むには、Uni-Dock2 の conda チャンネルに平文 HTTP で届く必要がある。
- 失敗した化合物は自動では再試行しない（[AI エージェントから使う](#ai-エージェントから使う)の末尾を参照）。

## 文書

| ファイル | 内容 |
|---|---|
| [docs/cli.md](docs/cli.md) | コマンド仕様、設定の優先順位、出力の形式、再現性の限界 |
| [docs/engines.md](docs/engines.md) | Vina 1.2.7 と Uni-Dock2 0.6.3 の、実機で確かめた挙動。確認日・版・実出力つき |
| [docs/model.md](docs/model.md) | 予測モデルの根拠になる実測値。スレッド数、`optuna_seed`、時間の上限 |
| [PLAN.md](PLAN.md) | 実装計画と設計判断。能動学習の不変条件と、それを守らせるテストは §4 にある |

## 開発

```bash
uv sync                    # uv.lock のとおりに依存を入れる
uv run ankyra doctor       # 実行環境の検査
uv run pytest              # 必要な機材や道具が無いテストは飛ばされる
uv run ruff format --check .
uv run ruff check .
uv run mypy                # strict。設定は pyproject.toml にある
```

機材や実行時間に応じてテストに印を付けている。

| 印 | 必要なもの |
|---|---|
| `gpu` | Uni-Dock2 と GPU 1枚 |
| `multigpu` | Uni-Dock2 と GPU 2枚以上 |
| `slow` | 実物の Vina と実物のモデル学習（3件、約23秒） |

CI では `uv run pytest -m "not gpu and not multigpu"` を走らせる。
`slow` のテストは、`vina` と Meeko の `mk_prepare_receptor.py` / `mk_prepare_ligand.py` が `PATH` に無いと
**黙って飛ばされる**。走らせたいときは `PATH` を確認すること。

Uni-Dock2 を導入した機械で GPU のテストを走らせる手順:

```bash
CUDA_VISIBLE_DEVICES=0   uv run pytest -m gpu -v        # 1枚
CUDA_VISIBLE_DEVICES=0,1 uv run pytest -m multigpu -v   # 2枚
nvidia-smi                 # GPU を掴んだままのプロセスが残っていないことを確かめる
```

`tests/golden/` のゴールデンファイルは、能動学習のループの出力を固定している。更新は環境変数を
与えたときにしかできず、更新した回のテストは必ず失敗する。出力が変わった理由を書かずに
更新しないこと（[tests/golden/README.md](tests/golden/README.md)）。

## ライセンス

[Apache License 2.0](LICENSE)
