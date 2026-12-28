# syntax=docker/dockerfile:1.7
#
# ankyra の公式イメージ（PLAN.md 段階8）。ターゲットは2つ。
#
#   cpu : Vina と能動学習が動く。CUDA 不要
#   gpu : 上記に加えて Uni-Dock2 が動く
#
# 使い方:
#   # 出力ファイルが自分のものになるよう UID/GID を合わせる（既定は 1000）
#   docker build -f docker/Dockerfile --target cpu \
#       --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t ankyra:cpu .
#   docker run --rm -v "$PWD:/work" ankyra:cpu doctor --json
#   docker build -f docker/Dockerfile --target gpu \
#       --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t ankyra:gpu .
#   docker run --rm --gpus all -v "$PWD:/work" ankyra:gpu doctor --json
#
# キャッシュ（受容体の前処理の結果と GPU の投入件数）は利用者の家の
# `~/.cache/ankyra` に置く。次の実行に残したければそこに名前つきの場所を割り当てる:
#   docker run --rm -v ankyra-cache:/home/ankyra/.cache -v "$PWD:/work" ankyra:cpu ...
# `/work` の中に置かないのは、マウント元が別の利用者のもので書けない場合があるため。
#
# **版はすべて固定する。** ベースイメージはダイジェスト、Vina と micromamba と
# Uni-Dock2 は sha256 を検証、Python 依存は uv.lock（`uv sync --frozen`）。
# ここに書いた sha256 は 2026-11-28 にこのリポジトリで自分で計算した値で、
# 根拠は docs/engines.md にある。上流が同じ版を差し替えたらビルドは失敗する。
# それは意図した動作で、黙って別の中身が入るより良い。
#
# 実測に基づく判断（docs/engines.md）:
#
# - Vina の Linux バイナリは**静的リンク**なので、実行時依存なしで置ける（§1.1）。
#   `vina_split` は本ツールが使わない（複数モデルの PDBQT は自分で解析する）ので入れない。
# - Uni-Dock2 の配布は **py310 固定**で、チャンネルは**平文 HTTP のみ**（§2.1）。
#   そのため平文で来る3パッケージだけは sha256 を固定して検証する（下の gpu 段の注記）。
# - **CUDA 13 系**を使う。cuda12 向けビルドは sm_120（Blackwell）のコードを
#   持たない可能性が高い（PLAN.md 判断4）。
# - LightGBM の wheel は同梱していない OpenMP ランタイムを要求するので
#   `libgomp1` を入れる（§3。これが無いと import の時点で落ちる）。
# - Meeko 0.8 は依存を1つも宣言していないのに `gemmi` を import するので、
#   pyproject.toml 側で補っている（§3.1）。

# ---------------------------------------------------------------------------
# vina-fetch: Vina のバイナリを取ってきて検証するだけの段
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS vina-fetch

ARG VINA_VERSION=1.2.7
# GitHub の API はアセットの digest を返さないので、docs/engines.md §1.2 で自分で計算した値
ARG VINA_SHA256=f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644
# リポジトリは ccsb-scripps から forlilab に移管されている（§1.1）
ARG VINA_URL=https://github.com/forlilab/AutoDock-Vina/releases/download

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl; \
    rm -rf /var/lib/apt/lists/*; \
    cd /tmp; \
    curl -fsSL --retry 4 --retry-delay 3 \
        -o vina "${VINA_URL}/v${VINA_VERSION}/vina_${VINA_VERSION}_linux_x86_64"; \
    echo "${VINA_SHA256}  vina" | sha256sum -c -; \
    chmod 0755 vina; \
    # 静的リンクであることを確かめる。動的リンクなら実行時依存を入れる必要がある
    ldd vina 2>&1 | grep -q "not a dynamic executable"; \
    ./vina --version

# ---------------------------------------------------------------------------
# cpu: Vina と能動学習
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS cpu

ARG UID=1000
ARG GID=1000

LABEL org.opencontainers.image.title="ankyra" \
      org.opencontainers.image.description="ドッキング自動化ツール（CPU: Vina と能動学習）" \
      org.opencontainers.image.source="https://github.com/ytworks/ankyra" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH" \
    HOME=/home/ankyra

# libgomp1: LightGBM の wheel が要求する OpenMP ランタイム（docs/engines.md §3）
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates libgomp1; \
    rm -rf /var/lib/apt/lists/*

COPY --from=vina-fetch /tmp/vina /usr/local/bin/vina
COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /usr/local/bin/uv

WORKDIR /src
# 依存だけを先に入れて層を分ける。ソースを変えても依存の層は作り直されない
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# 非 root で動かす。マウントしたディレクトリの所有者に合わせられるよう UID/GID を引数にする。
# 既に同じ UID/GID を持つ利用者がいる場合（ubuntu 系のベースイメージ）は先に消す。
RUN set -eux; \
    # **利用者を先に消し、グループは消さずに使い回す。** 順序と方針の両方に理由がある。
    # ubuntu のイメージには UID 1000 の `ubuntu` がいて、その主グループが GID 1000
    # なので、グループを先に消そうとすると
    # `groupdel: cannot remove the primary group of user 'ubuntu'` で止まる
    # （既定の UID/GID で組めなかった原因がこれ）。
    if getent passwd "${UID}" >/dev/null; then userdel -r "$(getent passwd "${UID}" | cut -d: -f1)"; fi; \
    if ! getent group "${GID}" >/dev/null; then groupadd -g "${GID}" ankyra; fi; \
    useradd -u "${UID}" -g "${GID}" -m -s /bin/bash ankyra; \
    mkdir -p /work /home/ankyra/.cache; \
    # useradd に任せず明示的に渡す。既に別の UID のものが残っている場合がある
    chown -R "${UID}:${GID}" /work /home/ankyra

WORKDIR /work
USER ${UID}:${GID}

# 環境検査をそのまま健康診断に使う。エンジンが1つも使えなければ終了コード4で
# unhealthy になる（cpu イメージでは Vina が使えるので 0）
HEALTHCHECK --interval=10m --timeout=120s --start-period=15s --retries=2 \
    CMD ["ankyra", "doctor", "--json"]

ENTRYPOINT ["ankyra"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# gpu: 上記に加えて Uni-Dock2
#
# Uni-Dock2 は Python 3.10 固定の conda パッケージなので、micromamba の専用環境に
# 入れる。ankyra は unidock2 を **import せず外部コマンドとして呼ぶ**ので、
# ankyra 側（python3.12）と環境を分けても壊れない（PLAN.md 判断3 からの変更点:
# 単一環境に同居させる必要が無いことが段階4で分かったため分けた）。
#
# 完全性の検証について: 配布チャンネルが平文 HTTP で、repodata 自体に真正性の
# 保証が無い（docs/engines.md §2.1）。199 パッケージのうち平文で来るのは
# `unidock2` / `ambertools_stable` / `msys_viparr_lpsolve55` の3つだけで、
# 残りは conda-forge（HTTPS）から来る。検証済み書庫からローカルチャンネルを作り、
# 依存の解決にも導入にも同じ書庫を使う（docs/engines.md §2.1）。
#
# **ベースは素の Ubuntu である（`nvidia/cuda` ランタイムではない）。** 実測で決めた。
# `ud2` バイナリは CUDA のライブラリを1つも動的リンクしておらず（`ldd` で確認）、
# Uni-Dock2 が要求する `cuda-cudart` と `libcurand` は conda-forge から入る。
# `libcuda.so.1` は実行時に driver 側から差し込まれる。つまり
# `nvidia/cuda:13.2.1-runtime` の CUDA ランタイム 2.2 GB は使われていない。
# 素の Ubuntu に替えて同じドッキングを流し、`docking_results.csv` が**完全に一致**
# することを確かめたうえで替えた（6.2 GB → 4.0 GB）。
# 代わりに、`nvidia/cuda` が設定していた2つの環境変数を自分で設定する。
# ---------------------------------------------------------------------------
FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS gpu

ARG UID=1000
ARG GID=1000
ARG UNIDOCK2_VERSION=0.6.3
ARG UNIDOCK2_BUILD=cuda13_py310_2
ARG UNIDOCK2_CHANNEL=http://quetz.dp.tech:8088/get/baymax
ARG MICROMAMBA_VERSION=2.10.0
ARG MICROMAMBA_SHA256=9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b
# 平文 HTTP で来る3パッケージの sha256（docs/engines.md §2.1）
ARG UNIDOCK2_SHA256=57223f7d7f08f4ec1493be3d0a588e173c472bdf647752f5c93857bce5ab91a0
ARG AMBERTOOLS_SHA256=958e8949611e1da7424b236dc994585f74506553d16aa4f7089c1ebc67cd1fd0
ARG MSYS_SHA256=ead5ba97f73aec73bdc9874446081bb0ea90811affa6e8996a97dc558133b6da
# 導入後に照合する `ud2` エンジン本体の大きさ（sha256 は prefix の書き換えで変わる）
ARG UD2_BINARY_BYTES=37650232

LABEL org.opencontainers.image.title="ankyra" \
      org.opencontainers.image.description="ドッキング自動化ツール（GPU: Vina・Uni-Dock2・能動学習）" \
      org.opencontainers.image.source="https://github.com/ytworks/ankyra" \
      org.opencontainers.image.licenses="Apache-2.0"

# 素の Ubuntu を使うので、driver を差し込ませるための設定を自分で書く
# （`nvidia/cuda` のイメージはこれを持っている）。`compute` が無いと
# `libcuda.so.1` が入らず GPU の計算ができない。
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=/usr/bin/python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    MAMBA_ROOT_PREFIX=/opt/micromamba \
    # Uni-Dock2 の環境は**末尾**に足す。そこから欲しいのは `unidock2` だけで、
    # 中には ambertools などの実行ファイルが大量にあり、前に置くと系の道具を隠す。
    # ベースイメージの PATH は丸ごと残す（/usr/sbin を落とすと groupadd が無くなる）。
    PATH="/opt/venv/bin:$PATH:/opt/micromamba/envs/ud2/bin" \
    HOME=/home/ankyra

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates curl bzip2 libgomp1 python3.12 python3.12-venv; \
    rm -rf /var/lib/apt/lists/*

COPY --from=vina-fetch /tmp/vina /usr/local/bin/vina
COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /usr/local/bin/uv

RUN set -eux; \
    curl -fsSL --retry 4 --retry-delay 3 -o /tmp/micromamba.tar.bz2 \
        "https://conda.anaconda.org/conda-forge/linux-64/micromamba-${MICROMAMBA_VERSION}-0.tar.bz2"; \
    echo "${MICROMAMBA_SHA256}  /tmp/micromamba.tar.bz2" | sha256sum -c -; \
    tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local bin/micromamba; \
    rm -f /tmp/micromamba.tar.bz2; \
    micromamba --version

# 書庫を直接 micromamba create に渡すと依存が入らないため、file:// で公開する。
RUN --mount=type=bind,source=docker/build_channel.py,target=/tmp/build_channel.py \
    set -eux; \
    base="${UNIDOCK2_CHANNEL}/linux-64"; \
    mkdir -p /tmp/ud2-channel/linux-64; cd /tmp/ud2-channel/linux-64; \
    curl -fsSL --retry 4 --retry-delay 3 \
        -O "${base}/unidock2-${UNIDOCK2_VERSION}-${UNIDOCK2_BUILD}.conda" \
        -O "${base}/ambertools_stable-22.5-py310hf0f9f84_0.tar.bz2" \
        -O "${base}/msys_viparr_lpsolve55-1.7.359-py310h1eb418a_4.tar.bz2"; \
    { \
      echo "${UNIDOCK2_SHA256}  unidock2-${UNIDOCK2_VERSION}-${UNIDOCK2_BUILD}.conda"; \
      echo "${AMBERTOOLS_SHA256}  ambertools_stable-22.5-py310hf0f9f84_0.tar.bz2"; \
      echo "${MSYS_SHA256}  msys_viparr_lpsolve55-1.7.359-py310h1eb418a_4.tar.bz2"; \
    } > SHA256SUMS; \
    sha256sum -c SHA256SUMS; \
    cd /tmp/ud2-channel; \
    python3.12 /tmp/build_channel.py; \
    micromamba create -y -r "${MAMBA_ROOT_PREFIX}" -n ud2 \
        --override-channels --strict-channel-priority \
        -c file:///tmp/ud2-channel -c https://conda.anaconda.org/conda-forge \
        "unidock2=${UNIDOCK2_VERSION}=${UNIDOCK2_BUILD}" "python=3.10" \
        "ambertools_stable=22.5=py310hf0f9f84_0" "msys_viparr_lpsolve55=1.7.359=py310h1eb418a_4"; \
    # 導入された3件の出所と書庫のハッシュを照合する。
    while read -r digest archive; do \
        stem="${archive%.conda}"; \
        record="${MAMBA_ROOT_PREFIX}/envs/ud2/conda-meta/${stem%.tar.bz2}.json"; \
        grep -Fq "file:///tmp/ud2-channel/linux-64/${archive}" "${record}"; \
        grep -Fq "${digest}" "${record}"; \
    done < linux-64/SHA256SUMS; \
    cd /; rm -rf /tmp/ud2-channel; \
    ud2_bin="${MAMBA_ROOT_PREFIX}/envs/ud2/lib/python3.10/site-packages/unidock_engine/api/python/bin/ud2"; \
    actual_bytes="$(stat -c %s "${ud2_bin}")"; \
    test "${actual_bytes}" = "${UD2_BINARY_BYTES}" \
      || { echo "ud2 の大きさが ${UD2_BINARY_BYTES} でなく ${actual_bytes}"; exit 1; }; \
    micromamba clean -y --all; \
    # `ud2` 本体の実行はここでは試さない。CUDA の driver のライブラリは
    # 実行時に差し込まれるもので、組む側の機械に GPU が無い場合（CI）に失敗する。
    unidock2 --version | grep -qx "unidock2 ${UNIDOCK2_VERSION}"

WORKDIR /src
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

RUN set -eux; \
    # **利用者を先に消し、グループは消さずに使い回す。** 順序と方針の両方に理由がある。
    # ubuntu のイメージには UID 1000 の `ubuntu` がいて、その主グループが GID 1000
    # なので、グループを先に消そうとすると
    # `groupdel: cannot remove the primary group of user 'ubuntu'` で止まる
    # （既定の UID/GID で組めなかった原因がこれ）。
    if getent passwd "${UID}" >/dev/null; then userdel -r "$(getent passwd "${UID}" | cut -d: -f1)"; fi; \
    if ! getent group "${GID}" >/dev/null; then groupadd -g "${GID}" ankyra; fi; \
    useradd -u "${UID}" -g "${GID}" -m -s /bin/bash ankyra; \
    mkdir -p /work /home/ankyra/.cache; \
    # useradd に任せず明示的に渡す。既に別の UID のものが残っている場合がある
    chown -R "${UID}:${GID}" /work /home/ankyra

WORKDIR /work
USER ${UID}:${GID}

HEALTHCHECK --interval=10m --timeout=180s --start-period=15s --retries=2 \
    CMD ["ankyra", "doctor", "--json"]

ENTRYPOINT ["ankyra"]
CMD ["--help"]
