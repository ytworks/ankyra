# ankyra

AIエージェントが直接操作することを前提にしたドッキング自動化ツール。

提供する機能は3つだけである。

1. **AutoDock Vina によるドッキング** — CPU、プロセス並列で標準設定のまま最高速
2. **Uni-Dock2 によるドッキング** — GPU、投入件数の自動調整、複数GPU並列、テンプレートドッキング
3. **上記2つをエンジンとして使う能動学習**

結合自由エネルギー計算（GBSA / FEP / MM-PBSA）はスコープ外である。

## 1行で動かす

公式イメージには Vina が入っているので、何も導入しなくてもドッキングが走る。

```bash
docker run --rm -v "$PWD:/work" ghcr.io/ytworks/ankyra:cpu \
  dock --engine vina --pdb receptor.pdb --libpath compounds.csv --boxfile box.csv \
       --resultpath out/ --json
```

GPU（Uni-Dock2）を使う場合:

```bash
docker run --rm --gpus all -v "$PWD:/work" ghcr.io/ytworks/ankyra:gpu \
  dock --engine unidock2 --pdb receptor.pdb --libpath compounds.csv --boxfile box.csv \
       --resultpath out/ --gpus all --json
```

能動学習は `al` を使う。引数の一覧は `docs/cli.md` §4 にある。

```bash
docker run --rm --gpus all -v "$PWD:/work" ghcr.io/ytworks/ankyra:gpu \
  al --libpath library.csv --pdb receptor.pdb --boxfile box.csv \
     --sf-name unidock2 --sample-num 500 --max-iter 10 --resultpath out/ --seed 0 --json
```

まず `doctor` を叩けば、そのイメージでどのエンジンが使えるかが1個の JSON で返る。

```bash
docker run --rm ghcr.io/ytworks/ankyra:cpu doctor --json
```

イメージは `main` への push で GHCR に上がる（`:cpu` / `:gpu` / `:cpu-0.1.0` /
`:cpu-<コミットSHA>` と、cpu の別名として `:latest`）。手元で組むこともできる。

```bash
docker build -f docker/Dockerfile --target cpu -t ankyra:cpu .
docker build -f docker/Dockerfile --target gpu -t ankyra:gpu .
```

gpu の段は Uni-Dock2 の配布元（**平文 HTTP のみ**）に届く必要がある。
届かない環境では組めないので、その場合は届く機械で組む。

### 書き込み先の所有者を合わせる

イメージの中の利用者は UID/GID 1000 である。`-v "$PWD:/work"` で書いた出力を
自分のものにしたい場合は、自分の UID/GID で組み直す。

```bash
docker build -f docker/Dockerfile --target cpu \
  --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t ankyra:cpu .
```

受容体の前処理と GPU の投入件数のキャッシュは `~/.cache/ankyra`（イメージの中では
`/home/ankyra/.cache`）に置く。次の実行に残したければそこに名前つきの置き場所を割り当てる。

```bash
docker run --rm -v ankyra-cache:/home/ankyra/.cache -v "$PWD:/work" ankyra:cpu ...
```

`docker/compose.yaml` にも同じことを書いた例がある。

## 設計の前提

利用者は人間ではなく AI エージェントである。したがって、

- **標準出力は機械が読むもの、標準エラー出力は人間が読むもの。** `--json` を付けると標準出力は1個の JSON オブジェクトだけになる。
- 終了コードを固定する（`0` 全件成功 / `1` 想定外の失敗 / `2` 引数の誤り / `3` 一部の化合物が失敗 / `4` 実行環境の不足）。
- 対話的な入力を求めない。進捗バー、色付き出力、確認プロンプトは無い。
- 設定と出力に JSON Schema があり、`ankyra schema` で取り出せる（各コマンドの引数と結果を含む）。引数のスキーマはコマンドの定義から自動生成するので、実物とずれない。

## 文書

| ファイル | 内容 |
|---|---|
| `PLAN.md` | 実装計画。能動学習の不変条件（3章）はここが唯一の出典 |
| `docs/engines.md` | 外部エンジンの**実機で確認した**仕様。確認日・版・実出力つき |
| `docs/cli.md` | コマンド仕様、設定の優先順位、再現性の限界 |
| `docs/model.md` | 予測モデル（3.3.6）の実測値。スレッド数・`optuna_seed`・`time_budget` |

## 開発

```bash
uv sync                 # 依存を uv.lock のとおりに入れる
uv run ankyra doctor    # 実行環境の検査
uv run pytest           # CPU のみのテスト
uv run ruff check .
uv run mypy
```

GPU を使うテストは印で分かれている。実行には GPU と Uni-Dock2 の導入が必要である。

```bash
uv run pytest -m "not gpu and not multigpu and not legacy_compare"   # CI で回すもの
uv run pytest -m gpu                          # GPU 1枚
uv run pytest -m multigpu                     # GPU 2枚
```

`slow` の印がついた3件は**実物の Vina と実物の予測モデル**で通す（約23秒）。
`vina` と Meeko の実行ファイルが PATH に無いと**黙って飛ばされる**ので、
この3件を走らせたいときは PATH を確認すること。

### GPU のテストを実機で走らせる

Uni-Dock2 を導入した環境が必要である（導入手順と確認済みの版は `docs/engines.md` §2.1）。

```bash
# 1枚
CUDA_VISIBLE_DEVICES=0   uv run pytest -m gpu -v
# 2枚
CUDA_VISIBLE_DEVICES=0,1 uv run pytest -m multigpu -v
# 測定の前後で GPU を掴んだままのプロセスが残っていないことを確かめる
nvidia-smi
```

イメージの中で動かす場合は、組んだイメージをそのまま使える。

```bash
docker run --rm --gpus '"device=0,1"' -v "$PWD:/work" ankyra:gpu doctor --json
```

## 注意

**`python -O` では動作しない。** 能動学習の化合物選択には件数保存の `assert` が仕様として
含まれており（`PLAN.md` 3.3.3）、`-O` はそれを削除してしまう。

能動学習は `numpy.random` のグローバル乱数状態を使う（`PLAN.md` 3.3.1 / 3.3.3）。
`--seed` に **0 以外**を指定すると**ドッキングのスコアは再現する**（`--seed 0` は Vina が自動シードを使うため再現しない。出力の `engine_settings.seed_is_auto` で判別できる）が、**予測値と、それに基づく
化合物の選択は再現しない。** Optuna の LightGBM Tuner が `optuna_seed` を固定しても
決定的でないことを実測した（20回中5回、最大 0.073 kcal/mol の差）。
パラメータチューニングの方式は変えない前提なので、これは仕様として明示している。
範囲と根拠は `docs/cli.md` §3 と `docs/model.md` §3.8 にある。
