"""``ankyra prep`` の処理。CLI は引数の定義だけを持ち、中身はここに置く。

規約（PLAN.md 6.2）:

- 結果は標準出力へ。``--json`` のときは1個の JSON オブジェクトだけ。
- 化合物ごとの失敗は記録して続行し、終了コード3を返す。
- ``--max-failure-rate`` を超えて失敗したら途中で止める。
- ``--dry-run`` では、解決後の設定・実行予定の外部コマンド・対象件数・見積り時間を出す。
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from ankyra.config import validate_seed
from ankyra.errors import AnkyraError, ErrorCode, ExitCode, UsageError
from ankyra.io.atomic import atomic_write
from ankyra.io.library import DEFAULT_ID_COLUMN, read_library
from ankyra.logging_setup import get_logger
from ankyra.manifest import RunStarted
from ankyra.prep.cache import PrepCache
from ankyra.prep.ligand import (
    DroppedCompound,
    DropReason,
    prepare_one,
    sdf_record,
    write_pdbqt_files,
)
from ankyra.prep.receptor import DEFAULT_TIMEOUT_S, ReceptorFormat, prepare_receptor

log = get_logger("prep")

#: 1化合物あたりの前処理の実測値（秒）。見積りに使う。
#: 3次元座標生成と MMFF が大半で、PDBQT 化は 2.8 ms（実測）。
SECONDS_PER_LIGAND: Final[float] = 0.05

#: 受容体の変換の実測値（秒、901原子）。Meeko 1.3 秒、unidock2 protein_prep 3.6 秒。
SECONDS_PER_RECEPTOR: Final[dict[str, float]] = {"pdbqt": 1.3, "dms": 3.6}


@dataclass(frozen=True)
class CommandResult:
    """コマンド1回の結果。標準出力に出す中身と終了コードを持つ。"""

    payload: dict[str, Any]
    exit_code: ExitCode
    #: このコマンドが**実際に使った**出力先。実行の記録（`run_manifest.json`）を
    #: どこに書くかはこれで決める。生の引数を見ると、既定値を使った場合に
    #: 違う場所へ書いてしまう（`prep ligands` が `./prepared` に出しているのに
    #: 記録はカレントに書かれ、直前の `dock` の記録を上書きしていた）。
    output_dir: str | None = None
    resolved_settings: dict[str, Any] | None = None


DEFAULT_FAILURE_RATE_MIN_SAMPLES: Final = 20


@dataclass
class FailureLimit:
    """今回結果が確定した化合物だけで判定する。上限を一度超えたら再投入しない。"""

    maximum: float
    min_samples: int = DEFAULT_FAILURE_RATE_MIN_SAMPLES
    completed: int = 0
    failed: int = 0
    exceeded: bool = False

    def __post_init__(self) -> None:
        if type(self.min_samples) is not int or self.min_samples < 1:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                "--failure-rate-min-samples が範囲外である",
                "1 以上の整数を指定すること",
            )
        if not 0 <= self.maximum <= 1:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                "--max-failure-rate が範囲外である",
                "0 以上 1 以下の割合を指定すること",
            )

    def record(self, success: bool) -> None:
        self.completed += 1
        self.failed += int(not success)
        if self.maximum != 0 and self.completed < self.min_samples:
            return
        if not self.exceeded and self.failed / self.completed > self.maximum:
            self.exceeded = True
            log.error(
                "失敗割合が上限を超えたため新規投入を止める（%d/%d、上限 %g）",
                self.failed,
                self.completed,
                self.maximum,
                extra={"code": ErrorCode.FAILURE_RATE_EXCEEDED},
            )

    def final_exceeded(self) -> bool:
        """途中停止は取り消さない。母数に届かず完走した場合も最終比率を報告する。"""
        return self.exceeded or (self.completed > 0 and self.failed / self.completed > self.maximum)

    def stopped(self) -> bool:
        return self.exceeded


# --------------------------------------------------------------------------
# prep receptor
# --------------------------------------------------------------------------
def run_prep_receptor(
    *,
    pdb: str | Path,
    fmt: ReceptorFormat,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    force: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    on_start: RunStarted | None = None,
    dry_run: bool = False,
) -> CommandResult:
    """受容体を変換する。"""
    source = Path(pdb)
    cache = PrepCache(cache_dir, kind="receptor") if use_cache else None

    if dry_run:
        return CommandResult(
            payload={
                "dry_run": True,
                "settings": {
                    "pdb": str(source),
                    "format": fmt,
                    "use_cache": use_cache,
                    "force": force,
                    "timeout_s": timeout_s,
                },
                "planned_commands": _planned_receptor_commands(source, fmt),
                "n_targets": 1,
                "estimated_seconds": SECONDS_PER_RECEPTOR.get(fmt, 5.0),
            },
            exit_code=ExitCode.OK,
        )

    def destination(directory: Path) -> None:
        if on_start is not None:
            on_start(directory, {"fmt": fmt, "use_cache": use_cache, "timeout_s": timeout_s})

    prepared = prepare_receptor(
        source, fmt=fmt, cache=cache, timeout_s=timeout_s, force=force, on_output=destination
    )
    return CommandResult(
        payload={"receptor": prepared.to_dict(), "n_targets": 1},
        exit_code=ExitCode.OK,
        # 受容体を実際に置いた場所。記録もそこに書く
        output_dir=str(Path(prepared.path).parent),
    )


def _planned_receptor_commands(source: Path, fmt: ReceptorFormat) -> list[list[str]]:
    """``--dry-run`` で出す「実行予定の外部コマンド」。"""
    if source.suffix.lower() == f".{fmt}":
        return []
    if fmt == "dms":
        return [["unidock2", "protein_prep", "-r", str(source), "-o", "receptor.dms"]]
    return [["mk_prepare_receptor.py", "--read_pdb", str(source), "-p", "receptor.pdbqt"]]


# --------------------------------------------------------------------------
# prep ligands
# --------------------------------------------------------------------------
def run_prep_ligands(
    *,
    libpath: str | Path,
    outdir: str | Path,
    fmt: str = "pdbqt",
    idcol: str = DEFAULT_ID_COLUMN,
    seed: int | None = None,
    max_failure_rate: float = 1.0,
    failure_rate_min_samples: int = DEFAULT_FAILURE_RATE_MIN_SAMPLES,
    on_start: RunStarted | None = None,
    dry_run: bool = False,
) -> CommandResult:
    """化合物リストを読み、エラー化合物を除いて、エンジンの入力形式で書き出す。

    Args:
        libpath: 化合物リストCSV。
        outdir: 出力先。
        fmt: ``pdbqt``（Vina 用、1化合物1ファイル）か ``sdf``（Uni-Dock2 用、1ファイル）。
        idcol: ID 列の列名。
        seed: 3次元座標生成のシード。指定すると結果が再現する（§4.4 項目9）。
        max_failure_rate: この割合を超えて失敗したら次の化合物を処理しない。
        on_start: 出力先が決まった実行を記録する。
        failure_rate_min_samples: 失敗率を判定し始める件数。上限0なら初回失敗で停止。
        dry_run: 実行せずに予定を返す。
    """
    if fmt not in ("pdbqt", "sdf"):
        raise AnkyraError(
            ErrorCode.INVALID_ARGUMENT,
            f"知らない出力形式である: {fmt!r}",
            "--format には pdbqt か sdf を指定すること",
        )

    validate_seed(seed)
    limit = FailureLimit(max_failure_rate, failure_rate_min_samples)
    library = read_library(libpath, idcol=idcol)
    target = Path(outdir)

    if dry_run:
        return CommandResult(
            payload={
                "dry_run": True,
                "settings": {
                    "libpath": str(libpath),
                    "outdir": str(target),
                    "format": fmt,
                    "idcol": idcol,
                    "seed": seed,
                    "max_failure_rate": max_failure_rate,
                    "failure_rate_min_samples": failure_rate_min_samples,
                },
                # 配位子の変換は外部コマンドを呼ばない（RDKit と Meeko をライブラリとして使う）
                "planned_commands": [],
                "n_targets": len(library),
                "estimated_seconds": round(len(library) * SECONDS_PER_LIGAND, 1),
            },
            exit_code=ExitCode.OK,
        )

    if on_start is not None:
        on_start(target, {"outdir": str(target), "max_failure_rate": max_failure_rate})
    failures: list[dict[str, str]] = []
    paths: dict[str, str] = {}
    sdf_path = target / "ligands.sdf"
    target.mkdir(parents=True, exist_ok=True)
    # SDF は正常分だけを1ファイルにまとめ、途中停止の場合も原子的に公開する。
    with atomic_write(sdf_path) if fmt == "sdf" else nullcontext() as handle:
        for cid, smiles in zip(library.ids, library.smiles, strict=True):
            ligand = prepare_one(cid, smiles, embed_seed=seed)
            failure: DroppedCompound | None = None
            if isinstance(ligand, DroppedCompound):
                failure = ligand
            elif handle is not None:
                try:
                    text = sdf_record(ligand)
                except Exception as exc:
                    failure = DroppedCompound(cid, smiles, DropReason.SDF_FAILED, str(exc))
                else:
                    handle.write(text)
            else:
                files = write_pdbqt_files([ligand], target)
                if files.failed:
                    failure = files.failed[0]
                else:
                    paths[cid] = str(files.paths[cid])
            if failure is not None:
                failures.append(failure.to_dict())
            limit.record(failure is None)
            if limit.exceeded:
                break

    prepared = limit.completed - limit.failed
    outputs: dict[str, Any] = (
        {"sdf": str(sdf_path), "n_molecules": prepared}
        if fmt == "sdf"
        else {"directory": str(target), "n_files": len(paths), "paths": paths}
    )
    return CommandResult(
        output_dir=str(target),
        payload={
            "n_input": len(library),
            "n_prepared": prepared,
            "n_failed": limit.failed,
            "n_unprocessed": len(library) - limit.completed,
            "failure_rate_exceeded": limit.final_exceeded(),
            "failed": failures,
            "failed_by_reason": _count_by_reason(failures),
            "output": outputs,
        },
        exit_code=ExitCode.PARTIAL if failures else ExitCode.OK,
    )


def _count_by_reason(failures: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in failures:
        reason = item.get("reason", "unknown")
        counts[reason] = counts.get(reason, 0) + 1
    return counts


__all__ = [
    "DEFAULT_FAILURE_RATE_MIN_SAMPLES",
    "SECONDS_PER_LIGAND",
    "SECONDS_PER_RECEPTOR",
    "CommandResult",
    "FailureLimit",
    "run_prep_ligands",
    "run_prep_receptor",
]
