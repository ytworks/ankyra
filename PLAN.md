# ドッキング自動化ツール `ankyra` 実装計画

## Context

既存の雑多なドッキング実行コードを捨て、**AIエージェントが直接操作する前提**の整理されたドッキング自動化ツールを、空のリポジトリ `ytworks/ankyra`（現在 `LICENSE` のみ）に新規で作る。提供する機能は3つに限定する。

1. Vina によるドッキング（CPU、コア並列で標準設定のまま最高速）
2. Uni-Dock2 によるドッキング（GPU、バッチ数の自動最適化、複数GPU並列、テンプレートドッキング）
3. 上記2つをエンジンとして使う能動学習（アルゴリズムは指示書3章から一切変えない）

加えて公式 Docker イメージ（cpu / gpu）を用意する。

**制約の出典**：指示書3章が能動学習の仕様の唯一の出典。既存実装のソースは作業環境に無い。ytworks の他リポジトリは参照も依存もしない。結合自由エネルギー計算（GBSA/FEP/MM-PBSA）はスコープ外。ラッパライブラリ（pyscreener 等）は使わない。

**確定した指示**（この会話で owner が決定）
- パッケージ名・コマンド名は `ankyra`（リポジトリ名に合わせる）
- optuna は最新版を使い `integration` 経由で LightGBM Tuner を使う。**学習方式とパラメータチューニング方式は 3.3.6 のまま絶対に変えない**
- Uni-Dock2 は `cuda13` ビルドを採用する
- ゴールデンテストは「偽のモデル」で数値を固定する（下記 §4）

---

## 1. 5章の確認結果（実測した事実のみ。推測は「未確認」と明記）

確認日 2026-11-28。この節の内容は段階0で実機の `--help` と突き合わせ、`docs/engines.md` に確認日・版・実出力つきで記録する。

### 1.1 実行ホスト（実測）

| 項目 | 実測値 |
|---|---|
| OS / Python | Ubuntu 24.04.4 LTS / Python 3.12.3（システム） |
| CPU | INTEL XEON GOLD 6530 ×2ソケット、32コア/ソケット、2スレッド/コア = **64物理コア / 128論理** |
| メモリ | 1007 GiB |
| GPU | **NVIDIA RTX PRO 6000 Blackwell Server Edition ×8枚**、各 97887 MiB、driver 595.99.02、CUDA 13.2 |
| ディスク | / に 93 GB 空き（436G中322G使用） |
| 導入済み | docker 29.6.1、PyYAML 6.0.1 |
| **未導入** | uv、conda/micromamba/pixi、nvcc、vina、unidock2、obabel、Meeko、ADFR、rdkit、lightgbm、optuna、sklearn、numpy、pandas、pynvml、ray |

10章により**GPU の検証は1枚と2枚のみ**。8枚あるが、テストは `CUDA_VISIBLE_DEVICES` で2枚に固定する。コードに 2 を定数として書かない。

### 1.2 AutoDock Vina（実測）

- **リポジトリは移管済み**：`ccsb-scripps/AutoDock-Vina` → **`forlilab/AutoDock-Vina`**（API が 301、`full_name: forlilab/AutoDock-Vina`、default branch `develop`）。
- 最新版 **v1.2.7**、公開 **2025-02-26T02:53:41Z**。
- Linux x86_64 のアセット名は **`vina_1.2.7_linux_x86_64`（4,056,088 bytes）**。他に `vina_1.2.7_linux_aarch64` / `_mac_aarch64` / `_mac_x86_64` / `_win.exe`、および `vina_split_1.2.7_*`。
  - 指示書の「`vina_1.2.x_linux_x86-64`」という綴りは**誤り**（実際はアンダースコア）。
  - GitHub API は `digest: None` を返すため **SHA256 は段階0で自前計算**し、Dockerfile に固定する。
- PyPI `vina` **1.2.7**：wheel は manylinux_2_17_x86_64 と musllinux_1_2_x86_64 の cp38〜cp312 のみ。**macOS / Windows の wheel は無い**（指示書の「Linux と macOS のみ」は、macOS は sdist のみの意）。
- CLI 引数（`develop` の `src/main/main.cpp` の Boost program_options 定義より）。**既定値つき**：

  | 群 | 引数 |
  |---|---|
  | Input | `--receptor` `--flex` `--ligand`(multi) `--batch`(multi, ディレクトリ可) `--scoring`(既定 `vina`; ad4/vina/vinardo) |
  | Search space | `--maps` `--center_x/y/z` `--size_x/y/z` `--autobox` |
  | Output | `--out` `--dir`(batch 出力先) `--write_maps` |
  | Misc | `--cpu`(既定 **0**=全コア) `--seed`(0) `--exhaustiveness`(**8**) `--max_evals`(0) `--num_modes`(**9**) `--min_rmsd`(1.0) `--energy_range`(**3.0**) `--spacing`(0.375) `--verbosity`(1) |
  | Advanced | `--score_only` `--local_only` `--no_refine` `--randomize_only` `--force_even_voxels` `--unbound_energy` 各重み |
  | 情報 | `--config` `--help` `--help_advanced` `--version` |

  v1.2.7 のリリースノートに「Add suport to --batch directories」があり、ディレクトリ指定は 1.2.7 で入った機能。
- **未確認**：`develop` ブランチと v1.2.7 タグは別物。インストールした 1.2.7 バイナリの `--help` / `--version` 実出力は段階0で取得する。

### 1.3 Uni-Dock2（実測）

> **【段階0での訂正】この節は main ブランチ（`VERSION` = 0.6.4.dev3）のソースを読んだ結果であり、
> 実際にリリースされている 0.6.3 とは複数の点で異なることが実測で判明した。
> 正は `docs/engines.md` §2 である。** 主な相違：サブコマンドは `docking` / `protein_prep` / `help`
> の3つ（`prepare_ligands` は無い）。`docking` のCLI引数は `-r` `-l` `-lb` `-c` `-o` `-cf` だけで、
> `--box_size` / `--seed` / `--gpu_device_id` / `--search_mode` / `--exhaustiveness` /
> `--keep_workdir` / `--dump_config` はいずれも無い。YAML に `bias` / `bias_k` / `max_gpu_memory` /
> `keep_workdir` は無く、代わりに `temp_dir_name` と `output_receptor_dms_file_name` がある。
> なお「バッチ数の引数は存在しない」「`num_pose` が YAML 専用」「複数GPU非対応」「`compute_center`
> 既定True」は 0.6.3 でも**そのとおり**だった。

- 配布：conda チャンネル **`http://quetz.dp.tech:8088/get/baymax`**。**HTTPS は不可**（TLS ハンドシェイク失敗＝平文HTTPのみ）。linux-64 に `unidock*` が46パッケージ、チャンネル全体で70。
- 最新は **0.6.3**（ビルド `cuda12_py310_2` / **`cuda13_py310_2`**、`.conda` 形式）。**全ビルドが py310 固定**。main ブランチの `VERSION` は `0.6.4.dev3`（未リリース）。repodata に各パッケージの sha256 がある。
- 要件（README）：Linux x86_64 + NVIDIA GPU、**Python = 3.10**、CUDA >= 12.0。手動ビルドは CMake >= 3.27 + Pybind11。**pixi は README に記載なし**（指示書の想定と異なる）。
- サブコマンド：**`docking` / `prepare_protein` / `prepare_ligands`**（+ `help`）。entry point は `unidock2.main:main`。
- CLI フラグと既定値（`unidock2/config/models.py` のフィールドメタデータから生成、`cli/_arguments.py`）：

  | 用途 | フラグ | 既定 |
  |---|---|---|
  | 受容体 | `-r` `--receptor` | None（PDB または DMS） |
  | 配位子 | `-l` `--ligand` / `-lb` `--ligand_batch` | None |
  | 中心 | `-c` `--center`(3値) | [0,0,0] |
  | 箱 | `--box_size`(3値) | [30,30,30] |
  | 出力 | **`-o` `--output_sdf`** | `unidock2_pose.sdf` |
  | 乱数 | `--seed` | **1234567** |
  | GPU | `--gpu_device_id` | 0 |
  | 探索 | `--search_mode` / `-e` `--exhaustiveness` | `balance` / **512** |
  | 作業dir | `--keep_workdir` / `--no-keep_workdir` | False |
  | 設定 | `-cf` `--config` / `--dump_config [FILE]` | — |

  優先順位は **Pydantic 既定 → YAML → コマンドライン**。未知キーは `UnknownConfigurationWarning` で無視される。
- **バッチ数を指定する引数は存在しない**（スキーマにもフラグにも該当フィールドなし）→ 7.2 の方式、すなわち **`-lb` のリストファイルを自分で刻む**方式で代替する。
- **`num_modes` 相当は `num_pose`（既定10）だが、YAML 専用でCLIフラグが無い。** → ポーズ数を制御するには必ず YAML を書く必要がある。
- YAML の全キー（5区分。README は Required/Settings/Preprocessing しか書いていないが、コードには Advanced と Hardware もある）：
  - **Required**: `receptor` `ligand` `ligand_batch` `center`
  - **Advanced**: `exhaustiveness`512 `randomize`True `mc_steps`40 `opt_steps`-1 `refine_steps`5 **`num_pose`10** `rmsd_limit`1.0 `energy_range`5.0 `seed`1234567 `bias`"no" `bias_k`0.1 `use_tor_lib`False `energy_decomp`False
  - **Hardware**: `n_cpu`None **`max_gpu_memory`0（0=利用可能量の上限を使う）** `gpu_device_id`0
  - **Settings**: `box_size`[30,30,30] `task`"screen" `search_mode`"balance"
  - **Preprocessing**: `construct_ff`False `template_docking`False `reference_sdf_file_name`None **`compute_center`True** `core_atom_mapping_dict_list`None `covalent_ligand`False `covalent_residue_atom_info_list`None `preserve_receptor_hydrogen`False `keep_workdir`False `engine_checkpoint`True `output_sdf`"unidock2_pose.sdf"
- テンプレートドッキング：`template_docking` / `reference_sdf_file_name` / `core_atom_mapping_dict_list` は **すべて YAML 専用（CLIフラグ無し）**。README「整列後、並進も回転もできない。非コアのねじれ角のみ動く」「原子対応は自動計算。`core_atom_mapping_dict_list` が配位子数より短ければ残りは自動計算」。
- 入力形式：受容体は PDB または **DMS（準備済みとして前処理をスキップ）**。配位子は単一SDF / SDFディレクトリ（非再帰 `*.sdf`）/ UD2LIG（`manifest.json`、前処理スキップ）。`ligand_batch` は1行1SDFパスのテキストで、SDF やディレクトリと併用可、UD2LIG とは併用不可。
- 複数GPU：**ドキュメントに記載なし**、`gpu_device_id` は単一 int → 7章どおり本ツール側で1GPU=1ワーカを実装する。
- **未確認**（段階0・段階4で確認し `docs/engines.md` に記録）：
  - ランタイム内部でのバッチ分割の有無（`unidocktools/unidock_protocol_runner.py` 未読）
  - `prepare_protein` / `prepare_ligands` のフラグ
  - `--dump_config` の既定ファイル名（`unidock2/io/yaml.py` 未読）
  - **Blackwell（sm_120）での動作**。cuda13 ビルドを選ぶ理由はこれ。最大のリスク（§6）
  - conda チャンネルの `unidock2` と README の対応版

### 1.4 補助ツールの配布（実測）

| パッケージ | 実測 | 本計画での扱い |
|---|---|---|
| `rdkit` | PyPI 2026.9.2（cp312 wheel あり）/ conda-forge 2026.09.3 | 両経路で導入可 |
| `meeko` | PyPI 0.8.0 / conda-forge 0.8.0 | **配位子 PDBQT 化の第一選択** |
| `openbabel` | conda-forge 3.2.1 | フォールバック（Gasteiger 電荷） |
| `pdbfixer` | conda-forge 1.12 | 受容体の水素付加 |
| **`adfr-suite`** | **conda-forge に無い**（`autodock-vina` も無い） | ADFR の `prepare_receptor` は **PATH にあれば使う任意経路**に格下げ |
| `reduce` | conda-forge に無い | 使わない |
| `micromamba` | conda-forge 2.10.0 | Docker の導入手段 |
| `optuna` / `optuna-integration` / `lightgbm` | 5.1.0 / 5.1.0 / 4.7.0 | §3.3.6 の経路に使う |
| `pynvml` / `nvidia-ml-py` | 13.0.1 / 13.615.71 | GPU メモリ取得 |

**受容体 PDBQT 化の方針**（ADFR が conda に無いという実測事実による）：`mk_prepare_receptor`（Meeko 0.8）を主経路、水素が無い PDB には pdbfixer を前段に置く、どちらも使えなければ Open Babel。ADFR の `prepare_receptor` が PATH にあればそれを優先して使えるようにするが、Docker には入れない。

### 1.5 optuna の経路（実測）

- optuna 5.1.0 の `optuna/integration/lightgbm.py` は現存するが、中身は `optuna_integration.lightgbm` への**委譲シム**で、import すると `FutureWarning`（4.9.0 で deprecated、6.0.0 で削除予定）を出す。
- `optuna-integration` 5.1.0 は `optuna_integration*` のみを配布（`optuna/integration/` の shim は 4.0.0 以降どの版にも無い）。
- `optuna.logging` は core に現存。
- → **`optuna_integration.lightgbm as lgb` を直接 import して `lgb.train(...)`（= LightGBM Tuner 経路）を使う。** 学習データの分割、params 4つ、callbacks 2つ、3モデルのアンサンブル、平均/標準偏差、pickle 保存、`optuna.logging.disable_default_handler()` は 3.3.6 のまま一切変えない。

---

## 2. 確定した設計判断

| # | 判断 | 理由 |
|---|---|---|
| 1 | パッケージ名・コマンド名 `ankyra`。定義は `pyproject.toml` と `src/ankyra/__init__.py` の2箇所のみ | owner の決定。リポジトリ名に一致させ改名作業を無くす |
| 2 | `requires-python = ">=3.10"` | unidock2 の配布が **py310 固定**という実測事実。CPU 側だけなら 3.12 でよいが、gpu イメージで同居させるため下限を 3.10 にする |
| 3 | gpu イメージは micromamba の**単一 py3.10 env** に unidock2 と ankyra を同居。cpu イメージは py3.12 | 環境を1つにして PATH 問題を消す。ankyra は unidock2 を **import せず外部コマンドとして呼ぶ**ので、将来 env を分けても壊れない<br>**【段階8で訂正】env を分けた。** ankyra は `/opt/venv`（py3.12、`uv sync --frozen`）、unidock2 は micromamba の専用 env（py3.10）。同居させる理由は「PATH 問題を消す」だったが、実際に組んでみると同居の方が面倒だった: ankyra を py3.10 に落とすと `uv.lock` の解決がもう1系統必要になり、Uni-Dock2 の 199 パッケージ（rdkit / numpy / pandas を含む）と ankyra の依存が同じ env で衝突しうる。分ければ `unidock2` を PATH の**末尾**に足すだけで済み（ambertools 等の実行ファイルが系の道具を隠さない）、この判断が元から認めていた「import せず外部コマンドとして呼ぶ」が効く |
| 4 | **CUDA 13 系**（unidock2 `cuda13_py310` + nvidia/cuda 13.x runtime ベース） | owner の決定。CUDA 12.0 向けビルドは sm_120 のコードを持たない可能性が高く、このホスト（Blackwell）で動かないおそれがある。指示書8章の「CUDA 12 系」からの逸脱はこの事実による |
| 5 | Vina は**ビルド済みバイナリを subprocess で呼ぶ**。pip の python binding は使わない | 7.1 の「1化合物1プロセス、`--cpu 1`」設計と `doctor` の検査対象がバイナリであるため、2経路を持つ理由がない |
| 6 | Uni-Dock2 は**常に YAML を全項目明示して書き出し `-cf` で渡す**（CLI フラグは使わない） | `num_pose`・テンプレート関連・`max_gpu_memory`・`compute_center` に CLI フラグが無い。「YAML に書かなかった項目は既定値」という仕様に対し、全項目明示が指示書5.2の要求 |
| 7 | ~~`max_gpu_memory` と~~ `compute_center` を必ず明示設定する。**【段階0で訂正】`max_gpu_memory` は 0.6.3 の Python 層に存在しないため設定できない**（エンジン層にはあるが `unidock2 docking` 経由では届かない）。GPUメモリは「1回に渡す化合物の件数」でしか制御できない | `compute_center` 既定True は拘束モードで**ボックス中心を勝手に再計算する**ため、指定した中心が無視される危険がある（0.6.3 でも既定Trueを確認） |
| 8 | ゴールデンテストは**偽のモデル**で数値を固定。実モデル経路は別テストで検査 | owner の決定。Tuner の探索は版とスレッド数で数値が動くため、実モデルでの数値固定は「同じ環境以外では必ず失敗するテスト」になる |
| 9 | 並列は標準ライブラリ（`ProcessPoolExecutor`）。`ray` は任意追加依存で `--executor {process,ray}` のみ用意 | 指示書6.1・7.1 |
| 10 | **乱数は `numpy.random` のグローバル状態のまま**。`--seed` は `numpy.random.seed()` を呼ぶのみ。専用の乱数列に隔離しない | owner の決定。3.3.1/3.3.3 の `numpy.random.rand()` と 3.3.9-3 の「グローバル状態に依存する」に忠実。**【段階1で訂正】私が提示した「引き換えに `--seed` を固定しても再現しない」という代償は実測により存在しないことが判明した。** 3.3.6 の学習経路は numpy も Python の乱数も一切消費しない（状態全体のハッシュで確認）。判断12 と併せれば、仕様どおりグローバル状態を使ったまま 6.2 の「`--seed` 指定時は再現する」を満たす。6.2 への例外は不要。`docs/model.md` §3.2 |
| 11 | 並べ替えは**安定ソート**（`sorted`）を使う。`pandas.sort_values` の既定（quicksort、非安定）は使わない | 初期化合物リストは `Predict` が全件 `-3.0`、再開リストも同値が並ぶため**同値は例外でなく常態**。非安定ソートだと同じ入力で選択結果が変わり、3.3.9-2 のゴールデンテストが環境依存で壊れる。3.3.9 が決定性を要求している以上、安定ソート以外に選択肢がない |
| 12 | **`train()` に `optuna_seed` を渡す**（3.3.6 に無い引数の追加。params 4つと callbacks 2つは変えない）。シード値は `run_manifest.json` に記録する。`show_progress_bar=False` と、fold ごとに新しい `study` を渡す | owner の決定。社内の既存実装（`ytworks/admetus`）も `optuna_seed` と `TPESampler(seed=...)` を渡し `sampler_seed` を記録している。渡さないと同じ環境・同じ版・同じデータでも予測値が実行ごとに変わる（実測で最大 0.202 kcal/mol）。LightGBM の学習自体はスレッド数に依存しないので、コア数の違う機械の間でも一致する。`study` を渡すのは試行回数（実測で65）を数えて `time_budget` の発火を検出するためで、`direction="minimize"` と `TPESampler(seed=optuna_seed)` で作れば結果はビット単位で同一であることを実測した。`docs/model.md` §3・§6 |
| 13 | **LightGBM の params は元実装の4つ＋「モデルを変えないと実測で確かめたつまみ」**（`max_bin: 2`、`deterministic: True`、`force_row_wise: True`、`seed`）。**`num_threads` は params に入れない**（owner の指示「num_thread はチューナーに任せて、設定不要」）。スレッド数は `OMP_NUM_THREADS` で決める | owner の指摘「finger print の違い以外は同じ」により、社内の既存実装（`ytworks/admetus`）と本ツールは**同じ元実装 `models.py` を仕様としている**ことが判明した（ADMETUS の `CLAUDE.md` 規則0「The reference implementation is the specification」、`base_params` の「The reference sets four things and nothing else」が 3.3.6 の4つと一致）。ADMETUS が足しているつまみを Morgan FP に似た 0/1 行列で実測し、**全て単独でも全部同時でも予測がビット単位で完全一致**することを確認した（最大差 0.000）。`max_bin: 2` は 0/1 列では損失が無くメモリだけ減る（100万件×2048ビットで効く）。`deterministic`/`force_row_wise` はスレッド数が違う機械の間でもビット一致させる。**スレッド数の扱いは別途必要である: 設定しないと全コアが使われ、1回の学習が 0.35 秒から 260 秒へ約750倍遅くなる（実測）。Optuna の Tuner は `num_threads` を設定しない（ソースに一度も現れず、渡さないと `booster.params` にキーが無い）。そこで params ではなく `OMP_NUM_THREADS` で決める。params に入れないまま環境変数だけで速度が出ること、かつ予測値が全ての場合で完全に一致することを実測した。既定は 8（実測で 2000〜8000 行のとき最速）で、利用者が設定していれば書き換えない。`docs/model.md` §3.6** `docs/model.md` §5.1・§3.6 |
| 14 | **タイムアウトの既定は1時間以上**にする。外部コマンド（エンジンの実行、長い前処理）と、**予測モデルの `time_budget`（fold ごとに 21600 秒＝6時間）の両方を含む**。`--version` のような疎通確認だけは短くてよい | owner の指示（「time_budget も含む」）。**`time_budget` の既定は当初 3600 秒にしていたが、owner の実績「スクリーニングが進むと再学習で3時間以上かかることもあった」により 21600 秒に引き上げた**（1サイクル3時間を超えるなら 1 fold 1時間の上限は後半で確実に発火し、「発火させない」方針が崩れる）。ドッキングや前処理は本番規模では長時間かかるため、短いタイムアウトは正常な計算を殺す。`time_budget` については「上限は置くが発火させない」方針にする。**上限が発火しない限り、渡しても予測はビット単位で変わらない**（実測。3600 / 7200 / 渡さない の3通りで最大差 0.000）。発火すると機械の速さに依存するので（実測で最大差 1.148）、fold ごとに `study` を渡して試行回数を数え、**発火を検出したら警告を出して出力に残す**。1サイクルの上限は 3×21600 秒＝18時間で、「普通には絶対に届かない値」として選んでいる。段階7で、`num_threads` を明示した状態の実データでの所要時間を測って確定する（owner が見た3時間がスレッド数の崖を含んでいた可能性があるため）。`docs/model.md` §3.5・§3.7 |

---

## 3. リポジトリ構成

指示書4章の構成を `ankyra` に置き換えたもの。過度に細分化しない。

```
pyproject.toml            # 名前の定義箇所①
uv.lock
README.md
docs/engines.md           # 外部エンジンの検証済み仕様（確認日・版・実出力つき）
docs/model.md             # 予測モデルの検証済み仕様（実測値と既存実装からの知見）
docs/cli.md               # コマンド仕様、設定の優先順位、n_repeat の対応関係
src/ankyra/
  __init__.py             # 名前の定義箇所②
  cli.py                  # 引数定義のみ。処理は書かない
  config.py               # 設定データクラスと JSON Schema 生成
  errors.py               # 終了コードと1行JSONエラー
  io/{library,box,results}.py
  prep/{receptor,ligand}.py
  engines/{base,vina,unidock2}.py
  parallel/{cpu,gpu}.py
  al/{loop,model,sampling}.py
  report.py
tests/{reference,golden,fixtures}/
docker/{Dockerfile,compose.yaml}
```

---

## 4. 3章の不変条件をどう担保するか

### 4.1 不変条件の実装方針

- **化合物の内部表現**：`ID` `SMILES` `FP` `Docking` `Predict` `Confidence` `Libname` の7キーを持つ辞書。キー名を変えない。`TypedDict` で型注釈だけ付ける（実体は dict のまま）。
- **初期化（3.3.1）**：`numpy.random.rand(len(df))` を**1回**呼び、**行の順番**で割り当てる（`df.itertuples()` / `zip(range(len(df)), ...)`。`df.index` は使わない＝3.3.8 が認めたバグ修正）。初期リストは `-3.0`×3、再開リストは `Docking` 列の値を3つに入れ `Libname` は列があればその値、無ければ `'Restart'`。
- **特徴量（3.3.2）**：Morgan FP ビットベクトルのみ、`float32`。記述子は作らない。
- **選択（3.3.3）**：`al/sampling.py` に疑似コードと1対1で実装。`top_n` の係数 `(0.5 + 0.5*rand())`、`Predict` 昇順・`Confidence` 降順、件数保存の `assert` をそのまま残す。エラー化合物で落ちた分は `base` に戻さず捨て、**除去件数だけログに出す**。
- **エラー化合物除去（3.3.4）**：読み込み→`AddHs`→3D 埋め込み→MMFF 最大1反復→許容元素 {C,H,O,N,F,P,S,Cl,Br} 判定→例外も除去。
- **外れ値（3.3.5）**：`min < Docking < max` の**厳密不等号**。学習用データにのみ適用し、計算済み一覧からは消さない。
- **モデル（3.3.6）**：`train_test_split(evaluated_lib, test_size=0.2, random_state=0)` → 学習側を `KFold(n_splits=3)`（shuffle 指定なし）→ 各 fold を `optuna_integration.lightgbm.train` で学習。params は元実装の4つ＋判断13 のつまみ、callbacks は `early_stopping(stopping_rounds=100, verbose=True)` と `log_evaluation(100)` だけ。3モデル保持、平均=`Predict`、標準偏差=`Confidence`（ddof=0）、`optuna.logging.disable_default_handler()`、pickle で3モデルのリストを保存。`optuna_seed` を渡す（判断12）。
  - **`KFold` には `train_test_split` が返した順序のまま渡す。元の行順に並べ直してはいけない。** `train_test_split` はシャッフルした順序で返し、`KFold` は shuffle 指定なしで連続した塊に切るため、並べ直すと入力ファイルの並びがそのまま分割の偏りになる。社内の既存実装ではこれを間違えて held-out の ROC-AUC が 0.5121 まで落ちた事例が記録されている。`docs/model.md` §5.3
- **処理順序（3.3.7）**：1→10 の順序を `al/loop.py` の1関数内に**上から下へ素直に**書く。特に 5→6→7 と、計算済み化合物にも毎サイクル予測を上書きする点。
- **出力（3.3.8）**：`report.py` に閉じる。`chart_{i}.csv` のヘッダは `q0, q25, q50, q75, q100, coeficient, n_eval, n_remain, n_lib_total` の**リテラル文字列**として書く（pandas の `to_csv` に列名を任せない）。`RMSE` ラベルの値は `mean_squared_error`（平方根を取らない）。正しい RMSE は**別の行として追加するだけ**。`Docking` が NaN の化合物は集計から除く。パス連結は `os.path.join`。
- **CLI（3.2）**：引数名の表を `cli.py` に**テーブルとして定義**し、スネーク/ケバブ両方を option string に持たせる（`allow_abbrev=False`）。`--eps` は受けて無視。`--sf-name` は `vina` / `unidock2`（`unidock` は別名）のみ、`qvina`/`smina`/`gnina` は終了コード2で明示エラー。

### 4.2 回帰テスト（最重要）

**差し替え口（seam）を2つだけ用意する。** どちらも本番経路を特別扱いしない形にする。

1. **ドッキングの差し替え**：`engines/base.py` のエンジン protocol（入力＝化合物レコードの一覧、出力＝スコアと任意のポーズ、化合物ごとの失敗を記録できる戻り値）。テストは SMILES のハッシュから再現可能な値を返す偽のスコア関数を注入する（3.3.9-2 の指定どおり）。
2. **モデルの差し替え**：`al/model.py` の surrogate protocol（`fit(records) -> None` / `predict(records) -> (mean, std)` / `save(path)`）。本番は 3.3.6 の Tuner 実装、テストは FP から決まった式で `Predict`/`Confidence` を返す**偽のモデル**。

この2つの seam の上に、指示書 3.3.9 の3テストを作る。

| # | テスト | 内容 | 置き場所 |
|---|---|---|---|
| 1 | 照合用実装との一致 | 3.3.3 の疑似コードを効率を考えず写経した関数を置き、本体の選択結果と**完全一致**を検査。件数・シード・`mols` の構成を振って多数ケースで比較 | `tests/reference/` |
| 2 | ゴールデン | 偽のドッキング＋**偽のモデル**、固定シードで数サイクル。**選ばれたIDの並び**と**出力CSVの全数値**（`docked_library_iter_{i}.csv` / `predicted_list.csv` / `chart_{i}.csv` / `model_result_{i}.txt`）を固定。差分が出たら失敗 | `tests/golden/` |
| 3 | 乱数の消費順序 | グローバル `numpy.random.mtrand._rand` を**呼び出しを記録するプロキシ**で包み、呼ばれたメソッド名と引数の列が期待列（初期化の `rand(N)` 1回＋選択ごとの `rand()` 1回）と**完全一致**することを検査。`randint`/`shuffle`/`choice` 等が呼ばれたら即失敗 | `tests/` |

- ゴールデンファイルの更新は、変わった理由を書いて承認を得る。黙って上書きしない（CI でも `--golden-update` を既定で無効にする）。
- 実モデル経路（3.3.6）は**別テスト**で担保する：`train_test_split` と `KFold` の引数、params 4つ、callbacks 2つが指定どおりの値で呼ばれたことを呼び出し記録で突き合わせ、3モデルが返ること、`Predict`=平均 / `Confidence`=標準偏差、pickle が3モデルのリストであること、`disable_default_handler()` が呼ばれること。小さなデータで1回だけ走らせる。
- CLI 引数名は 3.2 の表と `cli.py` のテーブルが一致することをテストで検査する。
- `chart` のヘッダ文字列と `RMSE` ラベルは literal 比較で固定する。
- 既存実装の出力CSVが後から手に入った場合に照合する任意テストを用意し、既定では skip する。

**乱数消費テストの実装方法**：グローバルの `numpy.random.mtrand._rand` を**呼び出しを記録するプロキシ**で包み、(a) 呼ばれたメソッド名と引数の列が期待列（初期化の `rand(N)` 1回＋選択ごとの `rand()` 1回）と完全一致すること、(b) `randint`/`shuffle`/`choice`/`normal` 等が1度も呼ばれないこと、を検査する。消費した乱数の個数だけでは `rand(100)` と `rand()`×100 を区別できないため、呼び出しの形まで固定する。

### 4.3 不変条件を壊しにくくする構造的な歯止め

- `numpy.random` への参照を1ファイルに閉じ、**他のファイルからの `numpy.random` 参照を AST 検査テストで失敗させる**。
- 化合物レコードの辞書は**同一オブジェクトを使い回す**（手順5→6→7 の予測伝播がエイリアスに依存しており、`copy`/`deepcopy` が1つ入ると何のテストも落ちないまま予測が伝播しなくなる）。同一性（`is`）を検査するテストを置く。
- 1サイクルの各段を小関数に分け、実行順を記録して 3.3.7 の10段と一致することを検査する（順序の制約を実行時に守らせる）。
- CSV の列名と順序は 7キーの定義1箇所から導出する。`pd.DataFrame(records)` を素で呼ばない（最初の辞書の挿入順に依存するため）。
- 偽のスコア関数は組み込み `hash()` を使わない（`PYTHONHASHSEED` でプロセスごとに変わる）。`sha256` を使い、小数桁を丸めて CSV の文字列表現を安定させる。
- 選択部（3.3.3）は RDKit も乱数も I/O も import しない純粋な関数にし、乱数値は**引数として渡す**。これで照合用実装との総当たり比較が、重い依存の無い環境で高速に回せる。
- **`KFold` に渡す行の順序が `train_test_split` の返した順序のままであることを検査する**テストを置く（`docs/model.md` §5.3 の落とし穴。並べ直しても例外は出ず、分割が静かに偏るだけなので、テストでしか捕まえられない）。

### 4.4 仕様の空白と、その埋め方（**計画の承認＝この表の承認**）

指示書3章に書かれていない点は推測で埋めないのが原則だが、実装には判断が必要な箇所が残る。以下は「指示書の他の記述から一意に決まるもの」と「決まらないので決めたもの」を分けて明記したもの。**異議があればこの表の行を指定して差し戻してほしい。**

| # | 空白 | 判断 | 根拠 |
|---|---|---|---|
| 1 | 同値のときの並び順 | 安定ソート | §2-11。3.3.9 が決定性を要求 |
| 2 | `Confidence` の標準偏差 | `numpy` 既定の母標準偏差（ddof=0） | `np.std` の既定。**【段階1で裏付け】社内の既存実装（`ytworks/admetus`）もアンサンブル予測のばらつきに `stacked.std(axis=1)`（= ddof=0）と、別の箇所では明示的に `std(ddof=0)` を使っている。推測ではなく実装の裏付けを得た**（同実装は「fold 間のばらつき」という別の量には `ddof=1` を使っており、本ツールの `Confidence` は予測のばらつきなので ddof=0 側） |
| 3 | `n_sample >= len(mols)` の分岐で `rand()` を引くか | **引かない**（0回） | 3.3.3 の疑似コードが `if` の中でしか `rand()` を呼んでいない。疑似コードを文面より優先 |
| 4 | 外れ値除去と `train_test_split` の順序 | 除去してから分割 | 3.3.7 の手順4「外れ値を除いて予測モデルを学習」と 3.3.6 の引数名 `evaluated_lib` |
| 5 | ドッキング失敗の表現 | `Docking` に NaN を入れ、計算済み一覧に残す。再試行しない | 3.3.8 が「`Docking` が NaN の化合物は集計から除く」と書いている＝NaN 行が存在する前提。計算済みに入った化合物は選択対象に戻らない |
| 6 | `chart` の四分位点の母集団 | 計算済み化合物全体（累積）の `Docking`、NaN 除外。`np.percentile` の `method` は明示指定 | 同じ行の `n_eval`/`n_remain`/`n_lib_total` が累積値であることと整合 |
| 7 | `chart` のデータ行の区切りと数値書式 | ヘッダに合わせて `", "`、数値は `repr` 相当。定数1箇所に置く | 照合相手の既存ファイルが無いので、一貫性だけを固定する |
| 8 | 主リスト・初期リストの `Libname` | CSV に `Libname` 列があればその値、無ければファイル名（拡張子なし） | 3.3.1 は再開リストの `Libname` しか規定していない |
| 9 | RDKit の3次元座標生成が既定で非決定的 | `--seed` 指定時は `EmbedMolecule` の `randomSeed` に渡す。未指定時は未シード（従来どおり）。ゴールデンテストは必ずシードを渡す | 3.3.4 はシードに言及していない。6.2 の `--seed` 要求を満たすにはこうするしかない。これを決めないとエラー化合物の除去結果が実行ごとに変わり、ゴールデンが固定できない |
| 10 | `MMFFOptimizeMolecule` の戻り値1（未収束） | 失敗とみなさない。例外のみ除去 | 最大1反復では未収束が正常。3.3.4 は「例外が出た化合物も除く」とだけ書いている |
| 11 | `--libpath` に複数ファイル | 1ファイルのみ受け付ける。乱数は1回のまとめ生成 | 3.3.1「化合物リストの行数ぶんの乱数を一度に生成」 |
| 12 | `python -O` で `assert` が消える | 非対応と README に明記 | 3.3.3 が件数保存の `assert` を残すよう要求している |
| 13 | 手順6と手順7の重複 | 順序はそのまま。削除されないよう理由を docstring に書く | `train_test_split` はリストをスライスするだけなので検証用データは計算済み化合物と同一オブジェクト。手順7は手順6と同じ値を書き直すだけで、観測できる効果は `model_result` の統計のみ |
| 14 | 検証用データが毎サイクル引き直される | 直さない。`docs/cli.md` に明記 | 3サイクル目に検証だった化合物が4サイクル目に学習側へ入る（リーク）。仕様どおり |

---

## 5. 段階分けと受け入れ条件

各段階の終わりにテストを通し、コミットを分ける。

**進行（2026-11-28 時点）: 段階0〜8 すべて完了。** 実機で確認した内容は各段階の
コミットメッセージと `docs/engines.md`・`docs/model.md` にある。
`PLAN.md` のうち実測で覆った箇所は【段階Nで訂正】として本文に残している
（判断を黙って書き換えない）。

段階8の途中で、**`--resume` が `dock` にしかなく `al` に無い**ことが分かった
（§7.1 が設計を書いていて §7 の検証項目にも挙げていたのに、実装が無かった）。
設計のとおり実装し、再開した実行の出力が中断しなかった実行と**バイト単位で
一致する**ことを、偽の部品と実物の Vina・実物の Tuner の両方で確かめた。

| 段階 | 内容 | 受け入れ条件 |
|---|---|---|
| **0** | この計画を `PLAN.md` としてリポジトリにコミット。外部エンジンの実測：uv 導入、micromamba 導入、Vina 1.2.7 バイナリ取得＋SHA256 記録、unidock2 (cuda13_py310) 導入、`--help` / `--version` / `--dump_config` の実出力取得 | `PLAN.md` がリポジトリにある。`docs/engines.md` に確認日・版・実出力が入る。§1 の「未確認」が埋まるか、埋まらない理由が書かれる。**`unidock2 docking` が Blackwell で1化合物動くことを確認**（動かなければここで停止して相談） |
| **1** | 骨組み：`pyproject.toml`、パッケージ構成、`doctor`、`schema`、CSV/ボックスファイル入出力、JSON出力の規約、終了コード、`--config` の優先順位、`run_manifest.json`、JSON Lines ログ | `ankyra doctor --json` が §6.3 の全項目を1個のJSONで返す。`ankyra schema` が設定と出力のスキーマを出す。ボックスの直接指定とボックスファイルの両方が解釈できる単体テストが通る。`ruff` と `mypy` が通る |
| **2** | 前処理：PDB→PDBQT/DMS、SMILES→PDBQT/SDF、エラー化合物除去、キャッシュ | `tests/fixtures/` の小さな受容体と5化合物で、PDBQT と SDF と DMS が生成される。3.3.4 の除去ロジックの単体テストが通る。同じ入力で2回目はキャッシュが効く |
| **3** | Vina エンジン＋CPU並列＋性能測定 | 5化合物で `REMARK VINA RESULT` からスコア（平均/最小/最大）と `intra` が取れる。プロセス並列と `--batch` を数十件で測り、速い方を既定にした根拠が `docs/engines.md` に数値で残る。コア数に対するスループット曲線も記録 |
| **4** | Uni-Dock2（1GPU）＋バッチ数の自動調整 | 1GPUで数十件が完走し、入力順に並びが戻る。メモリ量を偽装した単体テストでバッチ調整ロジック（1.5倍の拡大、OOM時の半減と再分割、1件まで割っても失敗する化合物は理由つき失敗で全体は止めない）が検査される。`~/.cache/ankyra/batch_tuning.json` にキャッシュが残る |
| **5** | 複数GPU並列 | **1枚と2枚**で完走（10章の制約）。動的キュー方式、GPUごとに独立したバッチ調整、ワーカごとに分離した作業ディレクトリ。中断（SIGINT/SIGTERM）で全ワーカが落ち、`nvidia-smi` に残留プロセスが無いことを測定前後で確認。`--gpus 0,1` / `all` / `1` が効く |
| **6** | テンプレートドッキング | `--template-sdf` で動く。参照SDFの検証（1分子か、3次元座標を持つか、ボックス内か）が実行前に効く。MCS で共通骨格が閾値未満の化合物を理由つき失敗にして投げない。`--min-core-atoms` の既定値を実測で決めて記録。`--engine vina` と併用したら終了コード2 |
| **7** | **能動学習＋回帰テスト** | §4.2 の3テストすべてが通る。CLI 引数名が 3.2 と一致。出力6種のファイル名・列構成・ヘッダ文字列・RMSE ラベルが固定される。偽のエンジンで数サイクル、実エンジン（vina）で小規模1〜2サイクルが完走 |
| **8** | Docker（cpu/gpu）＋CI＋ドキュメント | `docker build --target cpu/gpu` が通り、`ENTRYPOINT ["ankyra"]`・`/work`・非rootユーザ・UID/GID ビルド引数・`HEALTHCHECK ankyra doctor`・OCI ラベルが入る。版は全て固定（ベースイメージは digest、Vina は SHA256 検証、unidock2 はパッケージ版＋sha256、Python は `uv sync --frozen`）。GitHub Actions で CPU テストと cpu イメージビルドが回り、GHCR に `latest`/版/コミットSHA の3種タグで publish。README に1行で動く例と GPU テスト手順 |

**段階0で停止して相談する条件**：unidock2 が Blackwell で動かない場合。**段階の途中で3章の不変条件に触れたくなった場合は、実装せずに停止して相談する。**

---

## 6. リスクと対処

| リスク | 対処 |
|---|---|
| ~~unidock2 が Blackwell (sm_120) で動かない~~ → **【段階0で解消】** | 1STP＋ビオチン1件で確認し、`unidock2 0.6.3 cuda13_py310_2` が Blackwell で正常動作した（終了コード0、最良 -7.664 kcal/mol、682.7 ms、残留GPUプロセス無し）。`docs/engines.md` §2.9 |
| **unidock2 の conda チャンネルが平文 HTTP のみ** | パッケージのファイル名と **sha256 を repodata から取って固定**し、取得後に検証する。Dockerfile にその値を書く。HTTPS が使えないという事実を `docs/engines.md` に明記<br>**【段階8で確定】**固定したのは3パッケージ（`unidock2` / `ambertools_stable` / `msys_viparr_lpsolve55`）。199 パッケージを解決して数えたところ、平文で来るのはこの3つだけで残り196は conda-forge（HTTPS）だった。**検証した手元のファイルから導入する方法は使えない**（依存を解決せず26パッケージしか入らない）。**導入後の `ud2` の sha256 照合も使えない**（conda が埋め込み prefix を書き換えるので必ず不一致。実際にビルドが落ちた）。詳細は `docs/engines.md` §2.1.1・§2.1.2 |
| GitHub の Vina アセットに digest が無い | 段階0で自前計算した SHA256 を Dockerfile に固定し、取得時に検証 |
| `compute_center` 既定 True が指定した中心を上書きする | YAML に全項目明示（判断7）。段階4/6でボックス中心が守られることを実測で確認 |
| Tuner が `numpy.random` のグローバル状態を引く可能性 | 乱数消費テストは偽のモデル・偽のドッキングで回す（これが正）。実モデル経路では loop 自身の消費が2箇所であることをプロキシで担保する |
| ディスク 93GB、gpu イメージが大きい | マルチステージでビルド中間物を最終段に持ち込まない。ビルド後に不要イメージを掃除する |
| 長時間計算 | 性能測定は数十件まで。それ以上が必要になったら先に相談（10章） |

---

## 7. 検証方法（エンドツーエンド）

```bash
# 段階1
ankyra doctor --json | python3 -m json.tool
ankyra schema | python3 -m json.tool
echo $?   # 不足があれば 4

# 段階3（CPU）
ankyra dock --engine vina --pdb tests/fixtures/receptor.pdb \
  --libpath tests/fixtures/compounds.csv --boxfile tests/fixtures/box.csv \
  --json --dry-run        # 解決後の設定・実行予定コマンド・件数・見積りが出る
ankyra dock --engine vina ... --json     # 終了コード 0 / 3 を確認

# 段階4-5（GPU。10章により2枚まで）
CUDA_VISIBLE_DEVICES=0   ankyra dock --engine unidock2 ... --json
CUDA_VISIBLE_DEVICES=0,1 ankyra dock --engine unidock2 --gpus all ... --json
nvidia-smi               # 測定前後で残留プロセスが無いこと

# 段階6
ankyra dock --engine unidock2 --template-sdf tests/fixtures/reference.sdf ... --json
ankyra dock --engine vina --template-sdf ... ; echo $?   # 2 を期待

# 段階7（不変条件）
pytest tests/ -v                         # 照合用実装・ゴールデン・乱数消費
pytest tests/ -m "not gpu and not multigpu"
ankyra al --libpath ... --pdb ... --boxfile ... --sf-name vina \
  --sample-num 5 --max-iter 2 --resultpath out/ --json
ls out/   # docked_library_iter_*.csv predicted_list.csv lgbm_model_*.pkl
          # model_result_*.txt chart_*.csv activelearning.log
head -1 out/chart_1.csv   # "q0, q25, q50, q75, q100, coeficient, n_eval, n_remain, n_lib_total"

# 段階8
docker build -f docker/Dockerfile --target cpu -t ankyra:cpu .
docker run --rm ankyra:cpu doctor --json
docker run --rm --gpus '"device=0,1"' -v "$PWD:/work" ankyra:gpu doctor --json
```

`--resume` は各コマンドで、1回目を途中で中断→2回目で完了分を再計算しないことを確認する。

### 7.1 再開（`--resume`）の設計と、再現性についての正直な記述

- 状態ファイルは**1サイクルの手順10が終わった後**に書く（3.3.7 の10段の外側）。内容は サイクル番号・計算済み化合物・未計算化合物・chart の累積行・初期リスト件数・失敗一覧・シード・乱数状態・解決後設定のハッシュ。
- `FP` は保存しない（SMILES から再計算する。100万件×2048ビットで 8GB になるため）。形式は **JSON + 小さな npz。`pickle` は使わない**（パッケージ名やフィールドを変えると古い状態ファイルが読めなくなるため）。<br>**【段階8で訂正】npz は使わず JSON だけにした。** 保存するのは乱数状態（32ビット整数 624 個）と化合物の表だけで、どちらも整数と文字列として正確に書ける。配列を別形式で持つ理由が無い。
- 設定ハッシュが違えば再開を**拒否**し、どの項目が変わったかを出す。<br>**【段階8で訂正】ハッシュではなく設定そのものを保存して突き合わせる。** ハッシュでは「どの項目が変わったか」を出せない（それが同じ行の要求である）。保存した値と今回の値を項目ごとに比べて `sample_num: 2 → 3` の形で出す。比較するのは `al/checkpoint.py` の `RESUME_CRITICAL_KEYS` に挙げた項目で、`--max-iter` と `--resultpath` は**含めない**（回す回数を増やして続けるのが再開の用途だから）。
- 状態ファイルが無い場合も再開を**拒否**する（`chart_*.csv` を読み返して累積行を復元すると浮動小数が文字列経由で劣化するため）。
- サイクル *k* の途中で落ちた場合、状態ファイルは *k-1* のままなので**サイクル *k* を丸ごとやり直す**。ドッキングは化合物1件ごとのキャッシュから返すので再計算しないが、**学習はやり直す**。落ちた側の中途ファイルは捨てるので出力一式の整合は保たれる。<br>**【段階8で確定】当初の記述が正しかった。** 「実モデル経路では Tuner が別のハイパーパラメータを選ぶ可能性があるためサイクル *k* の出力は一致するとは限らない」——段階1でこれを「`optuna_seed` を固定するので一致する」と書き換えたが、**実測でそれが誤りだと分かった**（同じ入力・同じ乱数状態で Tuner が別の `feature_fraction` を選ぶ。20回中5回、最大 0.073 kcal/mol。`docs/model.md` §3.8）。段階8で一度「7ファイルすべてバイト単位で一致した」と確認したのは**たまたま一致した回**を見ていた（10回中5回はずれる）。偽の部品で回した場合は状態の持ち回しが正しいので一致する（`tests/test_al_resume.py`）。
- **【段階8で再訂正】§3.1 の「再現する」は誤りだった。** 下の【段階1で訂正】は取り消す。実測により、**Optuna の LightGBM Tuner は `optuna_seed` を固定しても決定的でない**（同じ入力・同じ乱数状態で20回中5回、最大 0.073 kcal/mol の差。`docs/model.md` §3.8）。「3.3.6 の経路がグローバル乱数を消費しない」ことは正しいが、そこから決定性を結論したのが誤り。再現するのはドッキングのスコアまでで、`Predict`・`Confidence`・それに基づく選択は再現しない。Tuner に渡す引数を増やせば直る可能性はあるが、それはチューニング方式の変更なので行わない。
- **【段階1で訂正、段階8で取り消し】再開した実行は乱数列を再生する。** 当初は「Optuna/LightGBM が引く回数が中断前と同じである保証がない」と書いていたが、実測で 3.3.6 の学習経路がグローバル乱数を一切消費しないことが判明した。`numpy.random.set_state()` で状態を戻し、判断12 で `optuna_seed` を固定するので、**同じ版・同じ入力なら再開後の選択と数値は中断しなかった場合と一致する。** 再現しなくなるのは依存ライブラリの版を上げたときだけで、それを `docs/cli.md` §3 に明記する。
- 失敗した化合物は計算済みに入るので**再試行されない**。`--retry-failed` のような引数は作らない（指示書「使っていない抽象化は書かない」）。一時的なGPUエラーで落ちた化合物を再計算したい場合は、失敗一覧を使って再実行する手順を `docs/cli.md` に書く。
