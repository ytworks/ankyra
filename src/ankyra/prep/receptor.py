"""受容体の前処理。PDB から、エンジンが受け取る形式に変換してキャッシュする。

エンジンごとに要る形式が違う（docs/engines.md）。

- **Vina** は PDBQT しか受け取らない。
- **Uni-Dock2** は PDB か DMS を受け取る。DMS は「準備済み」として扱われ、
  受容体の前処理（ambertools によるパラメータ化）が飛ぶ。同じ受容体を何度も
  使うので、一度 DMS にしてキャッシュする（指示書5.2）。

実コマンドは段階0・段階2で実機で確認したものだけを使う。

| 形式 | コマンド | 実測の所要時間 |
|---|---|---|
| PDBQT | ``mk_prepare_receptor.py --read_pdb <pdb> -p <out.pdbqt>`` | 1.30 秒（901原子） |
| DMS | ``unidock2 protein_prep -r <pdb> -o <out.dms>`` | 3.61 秒（901原子） |

タイムアウトの既定は1時間（判断14）。本番規模の受容体は時間がかかるので、
短いタイムアウトは正常な計算を殺す。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Final, Literal

from ankyra.errors import AnkyraError, EnvironmentNotReady, ErrorCode, InputError
from ankyra.io.atomic import atomic_copy
from ankyra.logging_setup import get_logger
from ankyra.prep.cache import PrepCache, file_sha256

log = get_logger("prep.receptor")

#: エンジンが受け取る受容体の形式。
ReceptorFormat = Literal["pdbqt", "dms"]

#: 外部コマンドを待つ上限（秒）。判断14 により1時間以上にする。
DEFAULT_TIMEOUT_S: Final[float] = 3600.0

#: キャッシュに置くファイル名。形式ごとに1つ。
_CACHE_FILENAME: Final[dict[str, str]] = {
    "pdbqt": "receptor.pdbqt",
    "dms": "receptor.dms",
}


@dataclass(frozen=True)
class PreparedReceptor:
    """変換済みの受容体。"""

    path: Path
    format: ReceptorFormat
    source: Path
    #: どの道具で作ったか。``passthrough`` は入力が既にその形式だった場合。
    tool: str
    from_cache: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "format": self.format,
            "source": str(self.source),
            "tool": self.tool,
            "from_cache": self.from_cache,
        }


_PDB_HINT = (
    "PDB の欠損・非標準残基を確認し、必要に応じて構造の修正や水素付加を行うか、"
    "準備済みの受容体を指定すること"
)


def _run_tool(command: list[str], *, timeout_s: float, what: str, cwd: Path | None = None) -> str:
    """外部コマンドを走らせる。失敗したら理由つきで投げる。

    作業ディレクトリは ``cwd`` で渡す。``os.chdir`` は使わない
    （プロセス全体に効く副作用なので、並列実行で互いを壊す）。
    """
    log.debug("実行: %s", " ".join(command), extra={"command": command})
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            cwd=None if cwd is None else str(cwd),
        )
    except FileNotFoundError as exc:
        raise EnvironmentNotReady(
            ErrorCode.ENGINE_NOT_FOUND,
            f"{what} に必要なコマンドが見つからない: {command[0]}",
            "`ankyra doctor --json` で不足している道具と導入方法を確認すること",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AnkyraError(
            ErrorCode.RECEPTOR_PREPARATION_FAILED,
            f"{what} が {timeout_s:.0f} 秒を超えた",
            "受容体が非常に大きい場合は timeout を延ばすこと",
        ) from exc

    output = (completed.stdout + completed.stderr).strip()
    if completed.returncode != 0:
        raise AnkyraError(
            ErrorCode.RECEPTOR_PREPARATION_FAILED,
            f"{what} が失敗した（終了コード {completed.returncode}）",
            _PDB_HINT,
            details={"command": command, "output": output[-4000:]},
        )
    return output


def receptor_tool(fmt: ReceptorFormat) -> tuple[str, str] | None:
    """doctor と変換・キャッシュ判定で同じ実行ファイルを選ぶ。"""
    candidates = (
        (("unidock2", "unidock2"),)
        if fmt == "dms"
        else (
            ("meeko", "mk_prepare_receptor.py"),
            ("meeko", "mk_prepare_receptor"),
            ("openbabel", "obabel"),
        )
    )
    for tool, binary in candidates:
        path = shutil.which(binary)
        if path is not None:
            return tool, str(Path(path).absolute())
    return None


def _tool_version(tool: str, path: str) -> str:
    if tool == "meeko":
        try:
            return metadata.version("meeko")
        except metadata.PackageNotFoundError:
            pass
    try:
        arg = "-V" if tool == "openbabel" else "--version"
        version = subprocess.run(
            [path, arg], capture_output=True, text=True, timeout=15, check=False
        )
        output = (version.stdout or version.stderr).strip()
        if version.returncode == 0 and output:
            return output.splitlines()[-1]
    except (OSError, subprocess.SubprocessError):
        pass
    return "sha256:" + file_sha256(path)


def _convert(
    pdb: Path,
    outdir: Path,
    fmt: ReceptorFormat,
    tool: str,
    executable: str,
    *,
    timeout_s: float,
) -> Path:
    """キャッシュキーを決めた実行ファイルをそのまま変換にも使う。"""
    name = _CACHE_FILENAME[fmt]
    produced = outdir / name
    source = str(pdb.resolve())
    if tool == "meeko":
        command = [executable, "--read_pdb", source, "-p", name]
    elif tool == "openbabel":
        command = [executable, source, "-O", str(produced), "-xr", "--partialcharge", "gasteiger"]
    else:
        command = [executable, "protein_prep", "-r", source, "-o", str(produced)]
    _run_tool(command, timeout_s=timeout_s, what=f"受容体の {fmt.upper()} 化（{tool}）", cwd=outdir)
    if not produced.is_file():
        raise AnkyraError(
            ErrorCode.RECEPTOR_PREPARATION_FAILED,
            f"{tool} が {fmt.upper()} を出力しなかった: {produced}",
            _PDB_HINT,
        )
    return produced


def prepared_filename(source: Path, fmt: ReceptorFormat) -> str:
    """キャッシュを使わないときの保存名。**入力ごとに決まる。**

    以前は形式ごとの固定名（`receptor.pdbqt`）だったため、同じディレクトリの
    `alpha.pdb` と `beta.pdb` を前処理すると両方が同じファイルに書き、
    先に置いた内容が失われていた（戻り値も両方が後者を指す）。

    `alpha.pdb` なら `alpha.prepared.pdbqt` にする。`.prepared` を挟むのは、
    利用者が置いた `alpha.pdbqt` を壊さないためである（それ自体が入力になりうる）。
    同じ入力を2回処理したら同じ名前に書くので、ファイルが増え続けることはない。
    """
    suffix = Path(_CACHE_FILENAME[fmt]).suffix
    return f"{source.stem}.prepared{suffix}"


def prepare_receptor(
    pdb: str | Path,
    *,
    fmt: ReceptorFormat,
    cache: PrepCache | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    force: bool = False,
    private_outdir: Path | None = None,
    on_output: Callable[[Path], None] | None = None,
) -> PreparedReceptor:
    """受容体を ``fmt`` の形式にして返す。キャッシュがあれば使い回す。

    Args:
        pdb: 入力。PDB、または既に目的の形式になっているファイル。
        fmt: ``pdbqt``（Vina 用）か ``dms``（Uni-Dock2 用）。
        cache: 使うキャッシュ。``None`` なら毎回変換する。
        timeout_s: 外部コマンドを待つ上限。既定は1時間（判断14）。
        force: キャッシュを無視して作り直す。
        on_output: 変換を始める前に確定した保存先を呼び出し元へ通知する。
        private_outdir: キャッシュを使わないときの保存先。``None`` なら入力の隣
            （このとき既存ファイルは `force` が無ければ上書きしない）。
            **呼ぶ側が所有しているディレクトリだけを渡すこと。** ここに渡した
            場所の中では既存ファイルを置き換える。ドッキングの中間ファイルは
            入力の隣でも出力先の直下でもなく、実行専用の場所に置く。
    """
    source = Path(pdb)
    if not source.is_file():
        raise InputError(
            ErrorCode.INPUT_NOT_FOUND,
            f"受容体のファイルが無い: {source}",
            "--pdb に実在するファイルのパスを与えること",
        )

    # 既に目的の形式なら何もしない。DMS は「準備済み」として扱われる（docs/engines.md §2.7）
    if source.suffix.lower() == f".{fmt}":
        log.debug("受容体は既に %s なのでそのまま使う: %s", fmt, source)
        return PreparedReceptor(
            path=source.resolve(), format=fmt, source=source, tool="passthrough", from_cache=False
        )

    entry = None
    selected = receptor_tool(fmt)
    if selected is None:
        if fmt == "dms":
            raise EnvironmentNotReady(
                ErrorCode.ENGINE_NOT_FOUND,
                "unidock2 が PATH に無いので受容体を DMS にできない",
                "`ankyra doctor --json` で unidock2 の導入方法を確認すること",
            )
        raise EnvironmentNotReady(
            ErrorCode.DEPENDENCY_NOT_FOUND,
            "受容体を PDBQT にする道具が無い（Vina は PDBQT しか受け取らない）",
            "pip install meeko gemmi を入れること（または micromamba install -c conda-forge openbabel）",
        )

    tool, executable = selected
    if cache is not None:
        version = _tool_version(tool, executable)
        entry = cache.entry(
            inputs=[source],
            settings={
                "format": fmt,
                "tool": tool,
                "version": version,
                "executable": executable,
            },
        )
        name = _CACHE_FILENAME[fmt]
        if not force and entry.has(name):
            log.info(
                "受容体の %s はキャッシュにあった: %s",
                fmt,
                entry.path(name),
                extra={"format": fmt, "cache_key": entry.key},
            )
            return PreparedReceptor(
                path=entry.path(name),
                format=fmt,
                source=source,
                tool="cache",
                from_cache=True,
            )

    if on_output is not None:
        on_output(entry.directory if entry is not None else (private_outdir or source.parent))
    with tempfile.TemporaryDirectory(prefix="ankyra-receptor-") as work:
        workdir = Path(work)
        produced = _convert(source, workdir, fmt, tool, executable, timeout_s=timeout_s)
        log.info(
            "受容体を %s にした（%s）: %s",
            fmt,
            tool,
            produced.name,
            extra={"format": fmt, "tool": tool},
        )
        if cache is not None and entry is not None:
            cache.prepare_directory(
                entry,
                meta={
                    "source": str(source.resolve()),
                    "format": fmt,
                    "tool": tool,
                    "version": version,
                },
            )
            stored = cache.store(entry, _CACHE_FILENAME[fmt], produced)
            return PreparedReceptor(
                path=stored, format=fmt, source=source, tool=tool, from_cache=False
            )
        # キャッシュを使わない場合は、一時ディレクトリが消える前に残す。
        # **入力ごとに別の名前にする。** 以前は入力の隣に `receptor.pdbqt` という
        # 固定名で書いていたため、同じディレクトリの `alpha.pdb` と `beta.pdb` を
        # 前処理すると両方が同じファイルに書き、先に置いた内容が失われていた
        # （戻り値も両方が後者を指す）。入力の名前を引き継ぐ。
        destination = private_outdir or source.parent
        destination.mkdir(parents=True, exist_ok=True)
        final = destination / prepared_filename(source, fmt)
        # **既存のファイルを黙って置き換えない。** `--force` を付けずに
        # `alpha.prepared.pdbqt` が既にある状態で走らせると、前の内容が失われていた。
        #
        # 置き換えてよいのは、利用者が明示的にそう言った場合（`force`）か、
        # **呼ぶ側が持っている専用のディレクトリに書く場合**（`private_outdir`）である。
        # 後者を保護の対象にすると `dock --no-cache --resume` が前回自分で作った
        # 受容体で止まってしまうので外しているが、**これは「呼ぶ側のものだ」と
        # 言える場所に限る。** 出力先をそのまま使うと、`--resultpath` を省略した
        # ときにカレント（利用者のディレクトリ）が対象になってしまう。
        if final.exists() and not force and private_outdir is None:
            raise InputError(
                ErrorCode.INVALID_ARGUMENT,
                f"保存先が既にある: {final}",
                "上書きしてよいなら --force を付けること。"
                "残したいなら既存のファイルを移すか、--no-cache を外して"
                "キャッシュ（~/.cache/ankyra）に置くこと",
            )
        atomic_copy(produced, final)
        return PreparedReceptor(path=final, format=fmt, source=source, tool=tool, from_cache=False)


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "PreparedReceptor",
    "ReceptorFormat",
    "prepare_receptor",
    "prepared_filename",
    "receptor_tool",
]
