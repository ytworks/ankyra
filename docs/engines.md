# 外部エンジンの検証済み仕様

このファイルは**実機で確認した事実だけ**を書く。推測は書かない。確認できていない項目は「未確認」と明記する。
PLAN.md の5章に相当する内容の、実測による確定版である。**PLAN.md §1.3 は main ブランチ（0.6.4.dev3）のソースを読んだ結果であり、リリース版 0.6.3 とは複数の点で異なる。本ファイルが正である。**

| | |
|---|---|
| 確認日 | 2026-11-28 |
| 確認ホスト | Ubuntu 24.04.4 LTS / Linux 6.8.0-147-generic / x86_64 |
| CPU | INTEL XEON GOLD 6530 ×2ソケット（32コア/ソケット、2スレッド/コア＝64物理コア / 128論理） |
| メモリ | 1007 GiB |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition ×8枚、各 97887 MiB、**sm_120** |
| ドライバ | 595.99.02（CUDA 13.2） |
| 備考 | **このマシンは共有**。確認中、他プロセスが GPU0 を 558 MiB 使用していた |

---

## 1. AutoDock Vina 1.2.7

### 1.1 入手経路（確認済み）

**リポジトリは移管されている。** `https://api.github.com/repos/ccsb-scripps/AutoDock-Vina` は 301 を返し、
`full_name` は **`forlilab/AutoDock-Vina`**（default branch `develop`）。

- リリース: **v1.2.7**、`published_at` = **2025-02-26T02:53:41Z**
- Linux x86_64 のアセット名は **`vina_1.2.7_linux_x86_64`**（ハイフンではなくアンダースコア）
- GitHub API はアセットの `digest` を返さない（`digest: None`）ため、**SHA256 は自前で計算した**

```
https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64
  size   : 4056088
  sha256 : f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644

https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/vina_split_1.2.7_linux_x86_64
  size   : 2830368
  sha256 : d130866ea79d5ca37507d27d239a72dafb7062a0154e034a6ec1292841e22ab7
```

公開されているアセットは全10件：`vina_1.2.7_{linux_aarch64,linux_x86_64,mac_aarch64,mac_x86_64,win.exe}` と
`vina_split_1.2.7_{同じ5種}`。

**バイナリは静的リンクである**（Docker で実行時依存なしに置ける。これは実測で確認した重要な性質）:

```
$ file vina_1.2.7_linux_x86_64
ELF 64-bit LSB executable, x86-64, version 1 (GNU/Linux), statically linked,
BuildID[sha1]=7bce3f3b0faca37af2ed09f81ca05589c5dc84a0, for GNU/Linux 3.2.0, not stripped
```

PyPI の `vina` も 1.2.7。wheel は manylinux_2_17_x86_64 と musllinux_1_2_x86_64 の cp38〜cp312 のみで、
**macOS / Windows の wheel は無い**（macOS は sdist のみ）。**本ツールは python binding を使わず、バイナリを subprocess で呼ぶ。**

### 1.2 `vina --version`（実出力）

```
$ vina --version
AutoDock Vina v1.2.7
```

### 1.3 `vina --help`（実出力。既定値つき）

develop ブランチの `src/main/main.cpp` から読み取った定義と、**インストールした v1.2.7 バイナリの実出力は完全に一致した**。
PLAN.md §1.2 にあった「develop と v1.2.7 タグは別物」という未確認項目は解消。

```
AutoDock Vina v1.2.7

Input:
  --receptor arg             rigid part of the receptor (PDBQT)
  --flex arg                 flexible side chains, if any (PDBQT)
  --ligand arg               ligand (PDBQT)
  --batch arg                batch directory or ligands (PDBQT)
  --scoring arg (=vina)      scoring function (ad4, vina or vinardo)

Search space (required):
  --maps arg                 affinity maps for the autodock4.2 (ad4) or vina scoring function
  --center_x arg             X coordinate of the center (Angstrom)
  --center_y arg             Y coordinate of the center (Angstrom)
  --center_z arg             Z coordinate of the center (Angstrom)
  --size_x arg               size in the X dimension (Angstrom)
  --size_y arg               size in the Y dimension (Angstrom)
  --size_z arg               size in the Z dimension (Angstrom)
  --autobox                  set maps dimensions based on input ligand(s) (for --score_only and --local_only)

Output (optional):
  --out arg                  output models (PDBQT), the default is chosen based on the ligand file name
  --dir arg                  output directory for batch mode
  --write_maps arg           output filename (directory + prefix name) for maps.

Misc (optional):
  --cpu arg (=0)             the number of CPUs to use (the default is to try to detect
                             the number of CPUs or, failing that, use 1)
  --seed arg (=0)            explicit random seed
  --exhaustiveness arg (=8)  exhaustiveness of the global search (roughly proportional to time): 1+
  --max_evals arg (=0)       number of evaluations in each MC run (if zero, which is the default,
                             the number of MC steps is based on heuristics)
  --num_modes arg (=9)       maximum number of binding modes to generate
  --min_rmsd arg (=1)        minimum RMSD between output poses
  --energy_range arg (=3)    maximum energy difference between the best binding mode
                             and the worst one displayed (kcal/mol)
  --spacing arg (=0.375)     grid spacing (Angstrom)
  --verbosity arg (=1)       verbosity (0=no output, 1=normal, 2=verbose)

Configuration file (optional):
  --config arg               the above options can be put here

Information (optional):
  --help / --help_advanced / --version
```

`--help_advanced` で追加されるもの（実出力で確認）：`--score_only`、`--local_only`、
`--unbound_energy arg (=nan)`、`--no_refine`、`--force_even_voxels`、`--randomize_only`、
および各スコアリング項の重み（`--weight_gauss1` 等）。

`vina_split --help`（実出力）：

```
AutoDock Vina PDBQT Split v1.2.7
Input:
  --input arg            input to split (PDBQT)
Output (optional) - defaults are chosen based on the input file name:
  --ligand arg           prefix for ligands
  --flex arg             prefix for side chains
```

### 1.4 出力の書式（実測）

1化合物の出力 PDBQT の先頭（受容体 901原子、ビオチン、既定の exhaustiveness 8）:

```
MODEL 1
REMARK VINA RESULT:    -7.460      0.000      0.000
REMARK INTER + INTRA:         -10.163
REMARK INTER:                  -9.859
REMARK INTRA:                  -0.304
REMARK UNBOUND:                -0.304
REMARK SMILES O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@@H]21
ROOT
ATOM      1  C   UNL     1       2.147  -0.461  -0.075  1.00  0.00    +0.012 C
ENDROOT
TORSDOF 5
ENDMDL
```

- `REMARK VINA RESULT:` の3つの数値は（親和性、最良ポーズからの RMSD 下限、同上限）。
- `MODEL` ごとに1ポーズ。既定では9ポーズ出る。
- **`REMARK INTRA` が分子内エネルギーである**（PLAN.md 7.1 が「同じく `intra` として出す」
  と言っているもの）。ビオチンで -0.304。
- 9ポーズの親和性は 最小 -7.460 / 平均 -5.8559 / 最大 -5.423。
- 同じ受容体・同じ配位子で Uni-Dock2 は -7.664（§2.9）。別のエンジンとして妥当に近い。

### 1.5 プロセス並列と `--batch` の比較（実測。**プロセス並列が速い**）

受容体 901原子、化合物32件、exhaustiveness 8（既定）、64物理コア / 128論理の機械。

| 方式 | 実時間 | 1件あたり | スループット |
|---|---|---|---|
| プロセス並列 4ワーカ（各 `--cpu 1`） | 122.6 s | 3.83 s | 15.7 件/分 |
| プロセス並列 8ワーカ | 73.1 s | 2.28 s | 26.3 件/分 |
| **プロセス並列 16ワーカ** | **50.9 s** | **1.59 s** | **37.7 件/分** |
| プロセス並列 32ワーカ | 52.0 s | 1.62 s | 37.0 件/分 |
| プロセス並列 64ワーカ | 52.4 s | 1.64 s | 36.7 件/分 |
| プロセス並列 128ワーカ | 50.9 s | 1.59 s | 37.7 件/分 |
| `vina --batch`（全件を1プロセス、`--cpu 0`=全コア） | 57.2 s | 1.79 s | 33.6 件/分 |
| `vina --batch`（`--cpu 64`） | 56.9 s | 1.78 s | 33.8 件/分 |

**結論: プロセス並列を既定にする。** `--batch` より約12%速い（50.9 対 56.9 秒）。
指示書7.1 の見込みが実測で裏付けられた。

**スループットは16プロセスで頭打ちになる。** 32以上に増やしても改善しない。
1化合物を1プロセスで `--cpu 1` で回すと単体では 14.92 秒だが、32並列では
1件あたり 52 秒かかっている。各プロセスが受容体のグリッドを個別に計算するため、
メモリ帯域で律速していると考えられる。

既定のワーカ数は**物理コア数**にしてある。この機械では 64 で、頭打ちより多いが
スループットは落ちない。メモリが苦しい場合は `--workers 16` 程度に下げてよい
（スループットは変わらない）。

---

## 2. Uni-Dock2 0.6.3

### 2.1 入手経路（確認済み）

conda チャンネル **`http://quetz.dp.tech:8088/get/baymax`**。

- **HTTPS は使えない。** `https://quetz.dp.tech:8088/...` は TLS ハンドシェイクで失敗する
  （`OpenSSL/3.0.13: error:0A00010B:SSL routines::wrong version number`）。平文 HTTP のみ。
- → repodata 自体に完全性の保証が無い。**パッケージのファイル名と sha256 を固定して検証する**こと。
- チャンネル内に `unidock*` が46パッケージ（チャンネル全体で70）。
- **全ビルドが Python 3.10 固定**（ビルド文字列 `cuda12_py310_*` / `cuda13_py310_*`）。
- 採用したパッケージ:

```
unidock2-0.6.3-cuda13_py310_2.conda
  sha256 : 57223f7d7f08f4ec1493be3d0a588e173c472bdf647752f5c93857bce5ab91a0
  size   : 8819112
  depends: ambertools_stable, cuda-cudart >=13.0.96,<14.0a0, cuda-version >=13.0,<14,
           libcurand >=10.4.0.35,<11.0a0, libgcc(-ng >=12), libstdcxx(-ng >=12),
           mdanalysis, msys_viparr_lpsolve55, networkx, numpy, openmm, pandas, pathos,
           pdbfixer, pydantic, python_abi 3.10.* *_cp310, pyyaml, rdkit, scipy
```

初期の測定では上記チャンネルを直接使用した。現在の導入には §2.1.1 の検証済み
ローカルチャンネルを使用する。

同時に入った主要パッケージ（実測）: `rdkit-2025.09.5-py310`、`ambertools_stable-22.5-py310`、
`pdbfixer-1.12`、`mdanalysis-2.9.0`、`msys_viparr_lpsolve55-1.7.359`、`pathos-0.3.5`、`scikit-learn-1.7.2`。
**環境サイズは 3.3 GB。**

#### 2.1.1 平文 HTTP で来るのは3パッケージだけ（確認日 2026-11-28）

`--dry-run` で解決結果を数えた。**199 パッケージのうち、この平文チャンネルから来るのは3つだけ**で、
残り196は conda-forge（HTTPS）から来る。固定して検証する必要があるのはこの3つ。

```
unidock2-0.6.3-cuda13_py310_2.conda               57223f7d7f08f4ec1493be3d0a588e173c472bdf647752f5c93857bce5ab91a0   8819112
ambertools_stable-22.5-py310hf0f9f84_0.tar.bz2    958e8949611e1da7424b236dc994585f74506553d16aa4f7089c1ebc67cd1fd0  106157262
msys_viparr_lpsolve55-1.7.359-py310h1eb418a_4.tar.bz2  ead5ba97f73aec73bdc9874446081bb0ea90811affa6e8996a97dc558133b6da   62039024
```

3つとも直接 `curl` して自分で sha256 を計算し、repodata の値と一致することを確かめた。
`docker/Dockerfile` の gpu 段は固定した上記のハッシュと照合し、不一致なら導入前に停止する。
`docker/build_channel.py` は検証済みの各書庫から `info/index.json` を抽出し、
依存関係と SHA256 を含む `repodata.json` をローカルに作る。解決に使うチャンネルは
この `file://` と HTTPS の conda-forge に限定する。3件は名前・版・ビルドを指定し、
導入後には `conda-meta` にある取得元と SHA256 も検査する。
平文 HTTP のチャンネルは最初の書庫の取得にだけ使う。

#### 2.1.2 検証で**できなかった**こと2つ（どちらも実際に試した）

段階8で Dockerfile を書くときに2回失敗した。どちらも同じ罠に当たる人が出るので記録する。

1. **書庫を直接引数に渡すと依存が解決されない。**
   `micromamba create -c conda-forge ./unidock2-0.6.3-cuda13_py310_2.conda python=3.10` は
   成功するが、**依存を解決しない**。入るのは 26 パッケージだけ（正しくは 199）で、
   `rdkit` も `ambertools_stable` も `openmm` も入らない。エラーも警告も出ないので、
   壊れた unidock2 が黙って入る。**このためローカルチャンネルを使う。**

2. **導入後に `ud2` バイナリの sha256 を照合することはできない。**
   パッケージの `info/paths.json` が、この 37 MB のバイナリについて
   `"file_mode": "binary"` と `prefix_placeholder`（`/usr/share/miniconda/envs/conda-build/...`
   で始まる 255 文字の埋め草）を宣言している。conda は導入時にこの埋め込み文字列を
   実際の導入先のパスに書き換えるので、**導入後の中身は書庫の中身と必ず違う**。
   最初に書いた Dockerfile はこれを照合しようとしてビルドが落ちた（落ちたのは正しい）。

   ```
   書庫の中（info/paths.json の sha256 とも一致）:
     7d47dde1659c6af388c1c5c13c0557e2e1ea7e1f17672db65d95c60c336e62a4  (37650232 B)
   導入後: 上と一致しない
   ```

   **大きさは変わらない**（埋め草が長い文字列で確保されているため）。そこで Dockerfile は
   書庫を照合し、導入後には大きさ（37,650,232 B）と `unidock2 --version` の出力も確認する。

3. **`ud2` バイナリの実行は、組む側の機械に GPU が無いと試せない。**
   CUDA の driver 側のライブラリは実行時に差し込まれるものなので、ビルド中には無い。
   Dockerfile では `unidock2 --version`（Python 側）までにとどめ、`ud2` 自体の実行は
   実機での確認に回す。

**`pixi` は README に記載が無い。** 指示書5.2 の「pixi を使ったビルド」は（少なくとも 0.6.3 では）該当しない。

### 2.2 版（実出力）

```
$ unidock2 --version
unidock2 0.6.3

$ ud2 --version
UD2 C++ Engine Version: 0.6.3
```

Python 側のパッケージは `unidock_engine` 0.6.3 と `unidock_processing` 0.6.3 の2つ。
**`ud2` バイナリは PATH に出ない。** 実体は
`$ENV/lib/python3.10/site-packages/unidock_engine/api/python/bin/ud2`（37,650,232 B、動的リンク、stripped）で、
Python 層から呼ばれる。

### 2.3 サブコマンド（**指示書と違う**）

```
$ unidock2 --help
usage: unidock2 [-h] [-v] {help,docking,protein_prep} ...
```

**リリース版 0.6.3 のサブコマンドは `help` / `docking` / `protein_prep` の3つ。**
指示書5.2 と main ブランチにある `prepare_protein` / `prepare_ligands` は**存在しない**。
配位子の前処理に対応する独立したサブコマンドは無く、`docking` が内部で行う。

### 2.4 `unidock2 docking` のコマンドライン引数（実出力）

```
usage: unidock2 docking [-h] [-r RECEPTOR] [-l LIGAND] [-lb LIGAND_BATCH]
                        [-c center_x center_y center_z]
                        [-o OUTPUT_DOCKING_POSE_SDF_FILE_NAME]
                        [-cf CONFIGURATIONS]

  -r, --receptor RECEPTOR            Receptor structure file in PDB or DMS format
  -l, --ligand LIGAND                Single ligand structure file in SDF format
  -lb, --ligand_batch LIGAND_BATCH   Recorded batch text file of ligand SDF file path
  -c, --center center_x center_y center_z
  -o, --output_docking_pose_sdf_file_name
  -cf, --configurations              Uni-Dock2 configuration YAML file recording all other options
```

**これで全部である。** 指示書5.2 が挙げていた `--box_size`、`--seed`、`--gpu_device_id`、
`--search_mode`、`--exhaustiveness`、`--keep_workdir`、`--dump_config` は
**`unidock2 docking` には存在しない**（main ブランチにはあるが 0.6.3 には無い）。
`--dump_config` も無い。

→ **設定は YAML 以外から渡せない。本ツールは常に YAML を全項目明示して書き出し `-cf` で渡す**
（PLAN.md の判断6が、想定より強い根拠で裏付けられた）。

`unidock2 protein_prep` の引数（実出力）:

```
  -r, --receptor RECEPTOR
  -o, --output_receptor_dms_file_name
  -cf, --configurations
```

### 2.5 YAML の正式なキーと既定値（導入済みソースより）

出典は実際にインストールされた `unidock_processing/io/yaml.py`。**`unidock2 docking --help` の例は
誤りを含むので、こちらが正。** 区分は `Required` / `Advanced` / `Hardware` / `Settings` / `Preprocessing`。

| 区分 | キー | 既定値 |
|---|---|---|
| Required | `receptor` | `None`（PDB または DMS） |
| Required | `ligand` | `None` |
| Required | `ligand_batch` | `None` |
| Required | `center` | `[0.0, 0.0, 0.0]`（要素3個のバリデータあり） |
| Advanced | `exhaustiveness` | `512` |
| Advanced | `randomize` | `True` |
| Advanced | `mc_steps` | `40` |
| Advanced | `opt_steps` | `-1` |
| Advanced | `refine_steps` | `5` |
| Advanced | **`num_pose`** | `10` ← Vina の `--num_modes` に相当。CLI からは渡せない |
| Advanced | `rmsd_limit` | `1.0` |
| Advanced | `energy_range` | `5.0` |
| Advanced | `seed` | `1234567` |
| Advanced | `use_tor_lib` | `False` |
| Advanced | `energy_decomp` | `False` |
| Hardware | `n_cpu` | `None` |
| Hardware | `gpu_device_id` | `0` |
| Settings | **`box_size`** | `[30.0, 30.0, 30.0]`（要素3個のバリデータあり） |
| Settings | `task` | `'screen'` |
| Settings | `search_mode` | `'balance'` |
| Preprocessing | `construct_ff` | `False` |
| Preprocessing | `template_docking` | `False` |
| Preprocessing | `reference_sdf_file_name` | `None` |
| Preprocessing | **`compute_center`** | **`True`** |
| Preprocessing | `core_atom_mapping_dict_list` | `None` |
| Preprocessing | `covalent_ligand` | `False` |
| Preprocessing | `covalent_residue_atom_info_list` | `None` |
| Preprocessing | `preserve_receptor_hydrogen` | `False` |
| Preprocessing | **`temp_dir_name`** | `'/tmp'` |
| Preprocessing | `engine_checkpoint` | `False` |
| Preprocessing | `output_receptor_dms_file_name` | `'receptor_parameterized.dms'` |
| Preprocessing | `output_docking_pose_sdf_file_name` | `'unidock2_pose.sdf'` |

main ブランチにあって **0.6.3 には無い**キー: `bias`、`bias_k`、`max_gpu_memory`、`keep_workdir`、`output_sdf`。
0.6.3 にあって main ブランチには無いキー: `temp_dir_name`、`output_receptor_dms_file_name`。

### 2.6 既知の落とし穴（実測で確認した。本ツールはこれらを回避する）

#### (a) 未知のキーは黙って捨てられる — 公式 `--help` の例が間違っている

`unidock2 docking --help` が表示する例は `Settings: size: [30.0, 30.0, 30.0]` と書いているが、
実際のフィールド名は **`box_size`** である。pydantic の既定が `extra='ignore'` なので、
**例のとおり `size:` と書くとエラーも警告も出ず、箱は既定の 30×30×30 のままになる。**

```python
>>> UnidockConfig.from_dict({'Settings': {'size': [12.0, 12.0, 12.0]}}).settings.box_size
[30.0, 30.0, 30.0]          # ← 無視された
>>> UnidockConfig.from_dict({'Settings': {'box_size': [12.0, 12.0, 12.0]}}).settings.box_size
[12.0, 12.0, 12.0]          # ← 正しいキー
>>> UnidockConfig.from_dict({'Settings': {'totally_bogus_key': 1}}).settings.model_dump()
{'box_size': [30.0, 30.0, 30.0], 'task': 'screen', 'search_mode': 'balance'}   # ← 無言で捨てる
```

→ **本ツールは YAML を書き出す前に自分でキー名を検証する。** エンジンの検証に頼らない。

#### (b) `compute_center` の既定が `True`

説明は「拘束モードでは参照分子または先頭の配位子からドッキング中心を再計算する」。
**明示した `center` が上書きされる危険がある。** 本ツールは常に明示的に設定する。

#### (c) 中間ディレクトリは成功しても消えない

指示書5.2 は「成功時に消え、失敗時に残る」と書いているが、**0.6.3 ではそうならない。**
`engine_checkpoint: false` でも残る。

作業ディレクトリは `{temp_dir_name}/docking_{ホスト名}_{PID}_{日時}_{乱数}/` という形で、
**実行ごとに一意**（複数GPU並列でも名前は衝突しない）。1回の実行で 1.7 MB。中身（実測）:

```
leap.log  tleap.in  tleap.log
receptor_cleaned.pdb  receptor_fixed.pdb  receptor_final.pdb
receptor.prmtop  receptor.inpcrd  receptor_parameterized.dms
ligand_batch_0/ligand_batch.sdf
unidock2_output/from_python_obj_1.json
```

→ **本ツールが掃除する。** `temp_dir_name` をワーカごとに分けて指定し、終了時に削除する。

#### (d) `docking` の `output_receptor_dms_file_name` は絶対パスを無視する

絶対パスを与えても、DMS は**中間ディレクトリの中**に出力される。
受容体 DMS をキャッシュしたいなら `unidock2 protein_prep` を使う（そちらは `-o` のパスを尊重する）。

### 2.7 バッチ数の制御（**7.2 の方式が確定**）

**どちらの層にもバッチ数を指定する引数は無い。**

- Python 層（`unidock_processing/io/yaml.py`）: 該当フィールド無し。
- エンジン層（`ud2`）: コマンドライン引数は `--version` / `--help` / `--dump_config [path]` /
  `--log <path>` と位置引数 `[config_path]` **のみ**。`--dump_config` で出した既定設定にも
  バッチ数のキーは無い（区分は `Settings` / `Advanced` / `Hardware` / `Outputs` / `Inputs`）。

→ **PLAN.md 7.2 の代替案（`-lb` のリストファイルに渡す化合物の件数を自分で刻む）で確定。**

ただし実測で分かった重要な事実が2つある。

1. **エンジンは配位子を大きさで分類して内部でバッチ処理している。** 実行ログに
   `@@@@@@@@@@@@@@ Tackling Group: medium @@@@@@@@@@@@@@` のような行が出て、
   グループは `medium` / `large` / `extra` / `overflow`（および先行する小サイズ群）があり、
   `Batch 1 running time: 468.8 ms` のようにバッチ単位の時間が出る。
   Python 層も `ligand_batch_0/` という番号付きディレクトリを作る。
   → **本ツールの件数調整はエンジン内部の分類と二重になる。** PLAN.md 7.2 の
   「化合物の大きさで並べ替えてから刻む」は、エンジンが既にやっていることを部分的に重複させる。
   段階4で、刻む件数だけを調整し、大きさでの並べ替えが本当に効くかを実測で判断する。

2. **エンジン層には `max_gpu_memory`（MB単位、0 = 利用可能な全量）があるが、0.6.3 の
   Python 層は公開していない。** `Hardware` は `n_cpu` と `gpu_device_id` だけ。
   → `unidock2 docking` 経由では GPU メモリ上限を設定できない。エンジンは常に
   「利用可能な全量」を上限として動く。**PLAN.md の判断7のうち `max_gpu_memory` の部分は 0.6.3 では成立しない。**
   メモリは「1回に渡す化合物の件数」でしか制御できない。

`ud2 --dump_config` の実出力（エンジン層の全設定）:

```yaml
Settings:
  task: screen  # (str) Docking task type. Options: screen, score, mc
  search_mode: balance  # (str) Search mode. Options: fast, balance, detail, free
  constraint_docking: false  # (bool) Enable constraint docking (disable translation & orientation DOFs)
  center_x: 0 / center_y: 0 / center_z: 0   # REQUIRED
  size_x: 30 / size_y: 30 / size_z: 30      # REQUIRED
Advanced:
  seed: 12345            exhaustiveness: 512     randomize: true
  mc_steps: 20           opt_steps: -1           refine_steps: 5
  rmsd_limit: 1          num_pose: 10            energy_range: 10
  bias: no               bias_k: 0.1             use_tor_lib: false
  energy_decomp: false
Hardware:
  gpu_device_id: 0
  max_gpu_memory: 0  # (int) Max GPU memory in MB (0 for all available)
Outputs:
  output_dir: ./res_ud2
Inputs:
  json:  # str: Input JSON file - REQUIRED
```

エンジンは入力として **JSON ファイル**を取る（Python 層が生成する
`unidock2_output/from_python_obj_1.json` 等）。`ud2` を直接叩くには、この JSON を自分で作る必要がある。
**本ツールは `unidock2 docking` を経由する**（サポートされている経路であり、受容体の
パラメータ化と配位子の前処理を自前で再実装しない）。

### 2.8 複数GPU（確認済み）

`gpu_device_id` は単一の int。複数GPU を使う仕組みはエンジンにも Python 層にも無い。
→ **PLAN.md 7章どおり、本ツール側で 1GPU = 1ワーカを実装する。**
作業ディレクトリは実行ごとに一意な名前になるので（2.6(c)）、`temp_dir_name` を分ければ衝突しない。

### 2.9 動作確認：Blackwell (sm_120) で動く（**段階0の関門。通過**）

PLAN.md §6 で最大のリスクとしていた項目。**cuda13 ビルドは Blackwell 世代で正常に動作した。**

試験内容：1STP（ストレプトアビジン）から `ATOM` 行のみを抜いた受容体（901原子）に、
RDKit で SMILES から生成したビオチン（重原子16個）を1件ドッキング。
ボックス中心は PDB の `BTN` ヘテロ原子16個の重心 `[11.118, 1.68, -10.755]`、箱は 20³。
`CUDA_VISIBLE_DEVICES=0`（10章により1枚に限定）、`exhaustiveness: 512`、`search_mode: balance`。

結果（終了コード 0）:

```
Rank      Affinity (kcal/mol)
1         -7.664201
2         -7.092824
3         -6.7086186
...
10        -5.776077
UD2 Total Cost: 682.7 ms
```

ビオチン／ストレプトアビジンとして妥当なスコアであり、計算が成立していることを示す。
**実行後に GPU に残留プロセスは無い**（`nvidia-smi --query-compute-apps` で確認。
残っていた 558 MiB のプロセスは実行前から存在した他人のもの）。

### 2.10 出力の読み方（確認済み）

出力 SDF には1化合物あたり `num_pose` 個のポーズが入り、各ポーズに次のタグが付く（実測）:

| タグ | 例 | 用途 |
|---|---|---|
| `vina_binding_free_energy` | `-7.664` | **これがスコア** |
| `vina_inter` | `-9.904` | 分子間エネルギー |
| `vina_intra` | `-0.259` | 分子内エネルギー |
| `vina_intra_inter` | `-10.163` | 合計 |
| `vina_torsion_number_energy` | `2.24` | ねじれ項 |
| `vina_box_penalty` | `0.0` | 箱の外に出た罰則 |
| `source_mol_idx` | `0` | **入力 SDF 内の分子の添字** |
| `source_sdf_file_name` | `/path/to/ligand.sdf` | **入力ファイル** |
| `ud2_molecule_name` | `MOL_0_unidock2_pose_0` | `MOL_{mol_idx}_unidock2_pose_{pose_idx}` |

タグの値はログより丸められている（ログ `-7.664201` に対しタグ `-7.664`）。
**`source_mol_idx` と `source_sdf_file_name` の組で入力順に戻せる**（PLAN.md 7.2 の
「並べ替えても IDとの対応は必ず保つ」の実装手段がこれ）。
SDF のタイトル行には入力分子の名前（`biotin`）が保持される。

### 2.11 実測した所要時間（901原子の受容体、1化合物）

| 経路 | 実時間 | エンジン時間 |
|---|---|---|
| 受容体に PDB を渡す | 6.93 s | 577 ms |
| 受容体に DMS を渡す | 5.19 s | 733 ms |
| `protein_prep` で PDB → DMS | 3.61 s（maxrss 727 MB） | — |

**DMS を渡すと受容体の前処理が本当にスキップされる**ことを中間生成物で確認した。
PDB 経路では `tleap.in` / `tleap.log` / `receptor.prmtop` / `receptor.inpcrd` /
`receptor_cleaned.pdb` / `receptor_fixed.pdb` / `receptor_final.pdb` /
`receptor_parameterized.dms` が作られるが、**DMS 経路では `ligand_batch_0/ligand_batch.sdf` と
`unidock2_output/from_python_obj_1.json` だけ**で、ambertools の痕跡が無い。

生成された DMS は 634,880 B（901原子の受容体）。
→ **受容体を一度 `protein_prep` で DMS にしてキャッシュする**方針（指示書5.2）は正しい。
今回の受容体は小さいので差は 1.7 秒だが、実際の標的ではこの差は大きくなる。

なお、同じ `seed: 1234567` でもエンジンの所要時間は実行ごとに 577〜747 ms とばらついた。
**スコアが実行間で一致するかは未確認**（段階4で確認する）。

### 2.12 複数GPU と投入件数の実測（段階4・5）

受容体 901原子（DMS 化してキャッシュ済み）、化合物32件、`--batch-size 8`、
`search_mode: balance`、`exhaustiveness: 512`（既定）。

| 使った GPU | 実時間 | 最良スコア |
|---|---|---|
| 1枚（`--gpus 0`） | 25.49 s | -7.99 |
| 2枚（`--gpus 0,1`） | **15.43 s** | -7.99 |

**2枚で 1.65 倍になった。** そして**最良スコアは枚数に依らず同じ**である
（結果が GPU の枚数に影響されないことの確認）。

段階4・5の測定時には、初期 8 から 1.5 倍に広げて **12** を学習し、次のように記録した。

```json
{
  "NVIDIA RTX PRO 6000 Blackwell Server Edition|97887|balance|unknown|0.6.3": 12
}
```

鍵は GPU モデル名、メモリ量、`search_mode`、化合物の大きさの区分、エンジン版。
現在は GPU と重原子数の区分ごとに投入件数を調整する。区分は 20 個までが `small`、
35 個までが `medium`、50 個までが `large`、それ以上が `extra`。件数を明示した場合は
自動調整の履歴を使わない。`--vram-fraction` は投入件数を決める目安である（`docs/cli.md` §4.4）。

実行後に **ankyra の `ud2` プロセスは残っていない**ことを確認した
（`ps -u $USER | grep 'bin/ud[2]'` が0件）。なお同じ機械では別プロジェクトが
GPU を使っていることがあるので、`nvidia-smi` に見えるプロセスの持ち主と
コマンド行を必ず確認すること。`pgrep -f 'bin/ud2'` のような書き方は
**自分自身のコマンド行に一致する**ので使ってはいけない。

### 2.13 テンプレートドッキングの実測（段階6）

参照化合物は 1STP の結晶構造中のビオチン（`HETATM` の `BTN` 16原子から
`AssignBondOrdersFromTemplate` で結合次数を復元したもの）。
重心 (11.046, 1.664, -10.876) はボックス中心 (11.118, 1.68, -10.755) とほぼ一致する。

**共通骨格の大きさ（最大共通部分構造、水素を除く）**

| 化合物 | 共通骨格 | 参照に対する割合 |
|---|---|---|
| ビオチン自身 | 16 原子 | 100% |
| 酸を外した類縁体 | 14 原子 | 88% |
| 鎖を伸ばした類縁体 | 14 原子 | 88% |
| メチルエステル | 16 原子 | 100% |
| デチオビオチン | 11 原子 | 69% |
| アスピリン | 5 原子 | 31% |
| イブプロフェン | 7 原子 | 44% |
| カフェイン | 7 原子 | 44% |
| 他の無関係な医薬品9件 | 4〜7 原子 | 25〜44% |

**真の類縁体（11〜16原子）と無関係な化合物（4〜7原子）はきれいに分かれる。**
参照化合物の重原子数の **50%** で切ると、ちょうどその間に入る（16原子なら8原子）。

したがって `--min-core-atoms` の既定値は**固定の絶対値にしない。**
`max(6, ceil(0.5 × 参照化合物の重原子数))` にする。固定値にすると、
参照化合物が小さいと達成不可能になり、大きいと偶然の一致を通してしまう。

**実行の結果**（類縁体3件＋無関係3件、GPU 1枚）

```
n_docked=3/6  骨格で除去=3  最良=-7.763
  OFF-1  no_common_core: 共通骨格が重原子 5 個しかない（下限 8）
  OFF-2  no_common_core: 共通骨格が重原子 7 個しかない（下限 8）
  OFF-3  no_common_core: 共通骨格が重原子 7 個しかない（下限 8）
```

無関係な化合物は計算に投げずに落とし、終了コード3を返す。

**実装中に踏んだ不具合（記録）**

1. **設定内のパスは絶対パスにしなければならない。** `unidock2 docking` は
   作業ディレクトリを移して走らせるので、相対パスで渡した参照化合物が
   `OSError: File error: Bad input file <作業ディレクトリ>/tests/fixtures/reference.sdf`
   になった。`build_config` が全てのパスを `resolve()` する。
2. **SDF は 2D 構造でも座標ブロックを持つ。** 「3次元座標があるか」を
   `GetNumConformers()` だけでは判定できない。RDKit の `Is3D()` と座標の有限性を確認し、
   全原子が同じ位置に重なる入力を拒否する。特定の軸上の広がりに依存せず、平面分子の
   3D ポーズも受け付ける。SDF に 2D と明記された構造は、Z 座標が非ゼロでも拒否する。
3. **入力の検証は、環境に依存する処理より前に行う。** 受容体の DMS 変換が
   参照化合物の検証より先だったため、unidock2 が無い環境では「エンジンが無い」
   が先に出て、参照化合物の不備という最も有用なエラーが隠れていた。

### 2.14 まだ未確認の項目

- エンジン内部の配位子サイズ分類の境界値（`small`/`medium`/`large`/`extra`/`overflow` の定義）
- `search_mode` の `fast`/`balance`/`detail`/`free` が実際に設定する探索パラメータ
- `template_docking: true` の動作と `core_atom_mapping_dict_list` の書式
- 配位子 SDF の前処理で何が許容され何が落とされるか（`construct_ff` の効果を含む）
- UD2LIG ディレクトリ形式（`manifest.json`）の作り方。0.6.3 に該当サブコマンドが無いため作る手段が不明

---

## 3. 補助ツールの配布状況（確認済み）

| パッケージ | 確認結果 |
|---|---|
| `rdkit` | PyPI 2026.9.2（cp312 wheel あり）/ conda-forge 2026.09.3。ud2 環境には 2025.09.5 が入った |
| `meeko` | PyPI 0.8.0 / conda-forge 0.8.0。**依存を1つも宣言していないのに `gemmi` を import するため、`gemmi` を入れないと meeko 自体が import できない**（§3.1） |
| `openbabel` | conda-forge 3.2.1 |
| `pdbfixer` | conda-forge 1.12（ud2 環境に同梱された） |
| **`adfr-suite`** | **conda-forge に存在しない。** `autodock-vina` も conda-forge に無い |
| `reduce` | conda-forge に存在しない |
| `micromamba` | 2.10.0 ビルド 0（§5.2）。tar.bz2 の sha256 = `9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b` |
| `uv` | 0.13.10（`https://astral.sh/uv/install.sh` の sha256 = `51781aafe6950cc659f79873e1bdca55fbb9da6e0ef650bf98093a0f0aaaf453`） |
| `optuna` / `optuna-integration` / `lightgbm` | 5.1.0 / 5.1.0 / 4.7.0 |

受容体の PDBQT 化には Meeko の `mk_prepare_receptor.py` または `mk_prepare_receptor` を使う。
どちらも見つからなければ Open Babel の `obabel` を使う。
配位子の変換には常に Meeko を使う。受容体変換コマンドが残っていて Meeko を import できない場合、
`doctor` は受容体の変換もエラーと判定する。
ADFRsuite の `prepare_receptor` と pdbfixer による前処理は対象外。
Uni-Dock2 専用環境の pdbfixer は Uni-Dock2 自身の依存である。

### 3.1 Meeko は `gemmi` を宣言していないのに必要とする（実測）

`pip install meeko` だけでは **meeko が import できない。**

```
$ mk_prepare_receptor.py --help
  File ".../meeko/chemtempgen.py", line 1, in <module>
    import gemmi
ModuleNotFoundError: No module named 'gemmi'
```

meeko 0.8.0 の `Requires-Dist` は**空**である（`importlib.metadata.requires("meeko")` が
何も返さない）のに、`meeko/__init__.py` が `polymer` → `chemtempgen` → `gemmi` と
import する。上流のパッケージ宣言の不備なので、本ツールの依存に `gemmi` を足して補う。

これは LightGBM の OpenMP（§3 の `lightgbm` の行）と**同じ型の落とし穴**である:
「入っているのに動かない」状態を、版だけ見る検査は OK と報告してしまう。
`ankyra doctor` は meeko も**実際に import して**確かめる。

### 3.2 受容体を PDBQT にする実コマンド（実測）

```
$ mk_prepare_receptor.py --read_pdb receptor.pdb -p receptor.pdbqt
Template padding will be used.
 gasteiger charges will be read from template file
Files written:
receptor.pdbqt <-- static (i.e., rigid) receptor input file
```

- 901原子の受容体で **1.30 秒**、出力は 88,960 バイト、1,112 原子（水素が付加される）。
- `--read_pdb` を使うと ProDy は要らない（`-i` / `--read_with_prody` は ProDy が必要）。
- 電荷は Gasteiger がテンプレートから読まれる。
- 出力先は**作業ディレクトリ基準**で書かれるので、呼ぶ側で作業ディレクトリを指定する。

### 3.3 optuna の経路

`optuna` の経路（確認済み）: optuna 5.1.0 の `optuna/integration/lightgbm.py` は現存するが、
中身は `optuna_integration.lightgbm` への委譲シムで、import 時に `FutureWarning`
（4.9.0 で deprecated、6.0.0 で削除予定）を出す。`optuna-integration` 5.1.0 は
`optuna_integration*` のみを配布する。→ **`optuna_integration.lightgbm` を直接 import する。**
学習方式とパラメータチューニング方式は PLAN.md 3.3.6 のまま変えない。

---

## 4. 指示書（5章）との差異の一覧

| 指示書の記述 | 実際 |
|---|---|
| Vina のリポジトリは `ccsb-scripps/AutoDock-Vina` | `forlilab/AutoDock-Vina` に移管（301） |
| アセット名は `vina_1.2.x_linux_x86-64` | `vina_1.2.7_linux_x86_64`（アンダースコア） |
| python binding は Linux と macOS のみ | wheel は Linux のみ。macOS は sdist |
| Uni-Dock2 のサブコマンドは `docking`/`prepare_protein`/`prepare_ligands` | **`docking`/`protein_prep`/`help`** |
| `unidock2 docking --dump_config` でひな型を出せる | **`docking` に `--dump_config` は無い**（`ud2` にはある） |
| `--box_size`、`--seed`、`--gpu_device_id`、`--search_mode`、`--exhaustiveness`、`--keep_workdir` がCLIにある | **いずれも `docking` には無い。** YAML のみ |
| 箱の大きさは `box_size`、既定 `[30,30,30]` | キー名は正しいが、**公式 `--help` の例は `size:` と誤記**しており、そう書くと無視される |
| `keep_workdir` で作業ディレクトリを残せる | 0.6.3 に `keep_workdir` は無い。`temp_dir_name` がある |
| 中間ファイルは成功時に消え、失敗時に残る | **成功しても残る** |
| 中間ファイルは出力先の隣の `unidock2_temp` に置かれる | `{temp_dir_name}/docking_{host}_{pid}_{日時}_{乱数}/` |
| 導入は pixi を使ったビルドまたは conda チャンネル | README に pixi の記載は無い。conda チャンネルのみ |
| バッチ数の引数があるか未確認 | **両層に無いことを確認。** ただしエンジンは内部で大きさ別にバッチ処理する |
| `num_modes` 相当があるか未確認 | **`num_pose`（既定10）。YAML のみ** |
| 結合自由エネルギー計算はスコープ外 | （変更なし。本ツールでも実装しない） |

---

## 5. 公式イメージで固定したもの（確認日 2026-11-28）

`docker/Dockerfile` は版をすべて固定する。ここはその値の出典である。
上流が同じタグの中身を差し替えたらビルドは失敗する。それは意図した動作で、
黙って別の中身が入るより良い。

### 5.1 ベースイメージの digest

**覚えている値を書いてはいけない。** 最初に記憶から書いた
`python:3.12-slim-bookworm` の digest は実際の値と違っていた（ビルドする前に
registry に問い合わせて気づいた）。すべて `docker buildx imagetools inspect` で
取り直した値である。

| 参照 | digest（manifest list） |
|---|---|
| `debian:bookworm-slim` | `sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e` |
| `python:3.12-slim-bookworm` | `sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64` |
| `ubuntu:24.04` | `sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b` |
| `ghcr.io/astral-sh/uv:0.13.10` | `sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f` |

```bash
docker buildx imagetools inspect debian:bookworm-slim | awk '/^Digest:/{print $2; exit}'
```

**gpu のベースに CUDA のイメージを使っていない**理由は §5.4 にある（実測で
使われていないことを確かめた）。この機械のドライバは 595.99.02 / CUDA 13.2 で、
Uni-Dock2 の CUDA ランタイム（`cuda-cudart` / `libcurand`）は conda-forge から入る。

### 5.2 micromamba

2026-12-28 の再確認で、`micro.mamba.pm` の版だけを指定する URL は下の SHA256 と
異なる書庫を返した。固定した SHA256 に一致する conda-forge のビルド 0 を直接取得する。

```
https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2
  sha256 : 9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b
  size   : 7317886
```

### 5.3 `vina_split` は入れない

本ツールは複数モデルの PDBQT を自分で解析するので `vina_split` を呼ばない。
固定する対象を1つ増やす理由が無いため、イメージには入れない。

### 5.4 gpu イメージのベースは素の Ubuntu にした（実測で決定）

最初は `nvidia/cuda:13.2.1-runtime-ubuntu24.04` をベースにしたが、
**CUDA のランタイム（2.2 GB）が使われていない**ことが分かったので素の
`ubuntu:24.04` に替えた。

根拠:

```
$ ldd .../unidock_engine/api/python/bin/ud2
libc.so.6       => /lib/x86_64-linux-gnu/libc.so.6
libdl.so.2      => /lib/x86_64-linux-gnu/libdl.so.2
libgcc_s.so.1   => <conda env>/libgcc_s.so.1
libm.so.6       => /lib/x86_64-linux-gnu/libm.so.6
libstdc++.so.6  => <conda env>/libstdc++.so.6
```

**CUDA のライブラリが1つも動的リンクされていない。** `/usr/local/cuda-13.2` に
解決される依存は無い。Uni-Dock2 が要求する `cuda-cudart` と `libcurand` は
conda-forge から conda 環境に入り、`libcuda.so.1` は実行時に NVIDIA の
container toolkit が driver 側から差し込む。

替える前と後で同じドッキング（5化合物、GPU 2枚、`--gpus all`）を流して確認した。

| | ベース | 中身の大きさ | 最良スコア | `docking_results.csv` |
|---|---|---|---|---|
| 替える前 | `nvidia/cuda:13.2.1-runtime-ubuntu24.04` | 6.2 GB | -7.622 | （基準） |
| 替えた後 | `ubuntu:24.04` | **4.0 GB** | -7.622 | **完全に一致** |

README の約 4 GB はコンテナ内のファイル容量の目安である。2026-12-28 の
`linux/amd64` ビルドで、コンテナ内の `du -sx -B1 /` は 4,198,326,272 バイト、
Docker Desktop の `docker image ls` は 6.24 GB と表示した。ホスト側の空き容量を
見積もる場合は Docker の保存領域やビルドキャッシュも考慮する。

替わりに、`nvidia/cuda` のイメージが設定していた環境変数2つを自分で設定する。

```
NVIDIA_VISIBLE_DEVICES=all
NVIDIA_DRIVER_CAPABILITIES=compute,utility
```

`compute` が無いと `libcuda.so.1` が差し込まれず GPU の計算ができない。
