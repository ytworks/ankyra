"""GPU の作業分配と、投入件数の自動調整（PLAN.md 7.2）。

Uni-Dock2 には**バッチ数を指定する引数が無い**（docs/engines.md §2.7 で両層を確認）。
したがって「1回の呼び出しに渡す化合物の件数」そのものを刻むのが唯一の制御手段である。

方針:

1. 総メモリ量 × --vram-fraction（既定 0.9）と空きメモリの小さい方を目安にする。
2. **控えめな件数から始め、実測して広げる。** GPU と化合物の大きさごとに、
   指定件数が成功すれば次の件数を増やす（1.5倍）。
3. **メモリ不足が起きたら件数を半分にし、失敗したバッチを分割して再実行する。**
   1件まで割っても失敗する化合物は、理由つきで失敗として記録し、全体は止めない。
4. **学習した件数をキャッシュする。** 次回以降はその値から始める。
5. 複数GPU は **GPU1枚につき1ワーカ**で、**動的なキュー方式**で分配する。
   GPUの性能や化合物の大きさが揃わないので、事前に等分しない。
6. 枚数をハードコードしない。1枚でも8枚でも同じコードで動く。

``max_gpu_memory`` はエンジン層にしかなく、0.6.3 の Python 層からは設定できない
（docs/engines.md §2.7）。したがってメモリは**投入件数でしか制御できない。**
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import FrameType
from typing import Any, Final

from ankyra.engines.base import DockOutcome
from ankyra.errors import EnvironmentNotReady, ErrorCode, UsageError
from ankyra.logging_setup import get_logger
from ankyra.prep.cache import cache_root

log = get_logger("parallel.gpu")

#: 投入件数の既定の初期値。控えめに始めて実測で広げる。
DEFAULT_INITIAL_BATCH: Final[int] = 16

#: 投入件数の上限の既定。
DEFAULT_MAX_BATCH: Final[int] = 2048

#: GPU メモリのうち使ってよい割合の既定。
DEFAULT_VRAM_FRACTION: Final[float] = 0.9

# docs/engines.md §2.12 の機種（96 GiB 級）での既定件数を基準にする。
# 消費量は受容体や化合物でも変わるため、メモリ確保の上限を保証する値ではない。
_REFERENCE_VRAM_MIB: Final = 96 * 1024 * DEFAULT_VRAM_FRACTION

#: 件数を増やすときの倍率（PLAN.md 7.2 の「例：1.5倍」）。
GROWTH_FACTOR: Final[float] = 1.5

#: 学習した件数の置き場所。
BATCH_TUNING_FILENAME: Final[str] = "batch_tuning.json"

#: メモリ不足を示す文字列。エンジンの出力から判断する。
_OOM_MARKERS: Final[tuple[str, ...]] = (
    "out of memory",
    "outofmemory",
    "cudaerrormemoryallocation",
    "bad_alloc",
)


@dataclass(frozen=True)
class GpuInfo:
    """GPU 1枚の情報。"""

    index: int
    name: str
    memory_total_mib: int
    memory_free_mib: int | None = None


def visible_device_mask() -> list[int] | None:
    """親プロセスに許可された GPU 番号。制限が無ければ ``None``。

    **`nvidia-smi` は `CUDA_VISIBLE_DEVICES` を見ない。** 搭載されている GPU を
    すべて報告するので、これを使うだけだと共有機で
    `CUDA_VISIBLE_DEVICES=2` のように1枚だけ割り当てられていても
    `--gpus all` が全枚数を選び、**他の利用者の GPU に計算を投げる**。
    （実際にこの不具合を踏み、`CUDA_VISIBLE_DEVICES=6,7` で始めた測定が
    物理 GPU 0番・1番に投げられていた。）

    空文字列は「1枚も使わせない」という意味なので、空の一覧を返す。
    UUID 指定も物理番号へ解決する。解決できなければ制限を広げずにエラーにする。
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped == "":
        return []
    entries = [item.strip() for item in stripped.split(",") if item.strip()]
    indices: list[int] = []
    uuids: list[str] = []
    for entry in entries:
        try:
            number = int(entry)
        except ValueError:
            uuids.append(entry)
            continue
        # CUDA は -1 で可視デバイス列を打ち切る。後続の番号も許可しない。
        if number < 0:
            break
        indices.append(number)
    if uuids:
        # UUID 指定（`GPU-abcdef12`）。`nvidia-smi` に問い合わせて番号に直す。
        # **直せないものを「制限なし」として扱ってはいけない**（全GPUに広がる）。
        resolved = _indices_for_uuids(uuids)
        if resolved is None:
            raise EnvironmentNotReady(
                ErrorCode.NO_GPU,
                f"CUDA_VISIBLE_DEVICES の指定を GPU の番号に解決できない: {raw}",
                "許可されていない GPU に計算を投げないため、ここで止める。"
                "番号（例 CUDA_VISIBLE_DEVICES=0,1）で指定するか、"
                "nvidia-smi が UUID を報告できる環境で実行すること",
            )
        indices.extend(resolved)
    return sorted(set(indices))


def _indices_for_uuids(uuids: list[str]) -> list[int] | None:
    """GPU の UUID を番号に直す。1つでも解決できなければ ``None``。

    `nvidia-smi` の UUID は `GPU-<完全なUUID>` 形式だが、
    `CUDA_VISIBLE_DEVICES` には**先頭が一致する短縮形**を書ける。
    そのため前方一致で照合し、一意に決まらないものは解決できないとみなす。
    """
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    try:
        completed = subprocess.run(
            [smi, "--query-gpu=index,gpu_uuid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    table: list[tuple[int, str]] = []
    for line in completed.stdout.splitlines():
        parts = [cell.strip() for cell in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            table.append((int(parts[0]), parts[1]))
        except ValueError:
            continue

    found: list[int] = []
    for wanted in uuids:
        matches = [index for index, uuid in table if uuid.startswith(wanted)]
        if len(matches) != 1:
            log.warning(
                "CUDA_VISIBLE_DEVICES の %s を一意の GPU に解決できない（候補 %d 件）",
                wanted,
                len(matches),
                extra={"uuid": wanted, "n_matches": len(matches)},
            )
            return None
        found.append(matches[0])
    return found


def discover_gpus() -> list[GpuInfo]:
    """使える GPU を調べる。``nvidia-smi`` の出力を使う。

    **親プロセスの `CUDA_VISIBLE_DEVICES` の範囲に絞る。** `nvidia-smi` 自体は
    この環境変数を見ないので、絞らないと許可されていない GPU を使ってしまう。
    """
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return []
    try:
        completed = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    gpus: list[GpuInfo] = []
    for line in completed.stdout.splitlines():
        parts = [cell.strip() for cell in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            free = int(float(parts[3])) if len(parts) >= 4 else None
        except ValueError:
            free = None
        try:
            gpus.append(
                GpuInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    memory_total_mib=int(float(parts[2])),
                    memory_free_mib=free,
                )
            )
        except ValueError:
            continue

    mask = visible_device_mask()
    if mask is None:
        return gpus
    allowed = {index for index in mask}
    kept = [gpu for gpu in gpus if gpu.index in allowed]
    if len(kept) != len(gpus):
        log.info(
            "CUDA_VISIBLE_DEVICES により GPU %s に絞る（搭載 %d 枚）",
            [gpu.index for gpu in kept],
            len(gpus),
            extra={"allowed": [gpu.index for gpu in kept], "installed": len(gpus)},
        )
    return kept


def parse_gpu_spec(spec: str | None) -> list[int] | int | None:
    """実機を調べず --gpus を解釈する。全枚数は None、枚数は整数、番号はリスト。

    0 は番号、正の整数単体は枚数である。番号を1つだけ指定する場合は末尾に
    カンマを付けられる。途中の空欄は許さない。
    """
    if spec is None:
        return None
    text = spec.strip()
    if text.lower() == "all":
        return None
    parts = [part.strip() for part in text.removesuffix(",").split(",")]
    try:
        if not all(part.isdecimal() for part in parts):
            raise ValueError
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--gpus の指定が読めない: {spec!r}",
            "all、0,1 のような番号、または枚数の数値を指定すること",
        ) from exc
    if "," not in text and values[0] != 0:
        return values[0]
    if len(set(values)) != len(values):
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--gpus の番号が重複している: {spec!r}",
            "GPU 番号は1枚につき1回だけ指定すること",
        )
    return values


def resolve_gpus(spec: str | None = None) -> list[int]:
    """指定した GPU を親のマスクの範囲内で解決し、実際の番号をログに出す。"""
    requested = parse_gpu_spec(spec)
    indices = [gpu.index for gpu in discover_gpus()]
    if not indices:
        raise EnvironmentNotReady(
            ErrorCode.NO_GPU,
            "NVIDIA GPU を検出できない",
            "Uni-Dock2 には GPU が必要。CPU だけで動かすなら --engine vina を使うこと",
        )
    if requested is None:
        log.info("GPU %s を使う（all）", indices, extra={"gpus": indices})
        return indices
    if isinstance(requested, int):
        chosen = indices[:requested]
        log.info(
            "GPU %s を使う（%d 枚という指定として読んだ）",
            chosen,
            requested,
            extra={"gpus": chosen, "requested_count": requested},
        )
        return chosen
    for value in requested:
        if value not in indices:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                f"GPU {value} は見つからない（見つかったのは {indices}）",
                "ankyra doctor --json で見える GPU を確認すること",
            )
    log.info("GPU %s を使う（番号の指定として読んだ）", requested, extra={"gpus": requested})
    return requested


def looks_like_oom(message: str | None) -> bool:
    """エンジンの出力がメモリ不足を示しているか。"""
    if not message:
        return False
    lowered = message.lower()
    return any(marker in lowered for marker in _OOM_MARKERS) or bool(re.search(r"\boom\b", lowered))


def size_bucket(n_heavy_atoms: int | None) -> str:
    """化合物の大きさの区分。キャッシュの鍵に使う。

    Uni-Dock2 自身も配位子を大きさで分類してバッチにしているので
    （docs/engines.md §2.7）、こちらの区分も粗くしておく。
    """
    if n_heavy_atoms is None:
        return "unknown"
    if n_heavy_atoms <= 20:
        return "small"
    if n_heavy_atoms <= 35:
        return "medium"
    if n_heavy_atoms <= 50:
        return "large"
    return "extra"


@dataclass
class BatchTuner:
    """投入件数を実測で調整し、学習した値をキャッシュする。

    鍵は（GPUモデル名、メモリ量、``search_mode``、化合物の大きさの区分、エンジン版）。
    """

    gpu_name: str = "unknown"
    gpu_memory_mib: int = 0
    search_mode: str = "balance"
    bucket: str = "unknown"
    engine_version: str = "unknown"
    initial: int = DEFAULT_INITIAL_BATCH
    max_batch_size: int = DEFAULT_MAX_BATCH
    vram_fraction: float = DEFAULT_VRAM_FRACTION
    cache_path: Path | None = None
    gpu_free_mib: int | None = None
    use_cache: bool = True
    current: int = field(init=False)
    limit: int = field(init=False)
    _baseline: int | None = field(init=False)
    _grew: bool = field(default=False, init=False)
    _oom_size: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not 0 < self.vram_fraction <= 1 or self.max_batch_size < 1 or self.initial < 1:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                "GPU の投入件数または VRAM の割合が範囲外",
                "件数は正の整数、--vram-fraction は 0 より大きく 1 以下にすること",
            )
        if not self.use_cache:
            self.cache_path = None
        elif self.cache_path is None:
            self.cache_path = cache_root() / BATCH_TUNING_FILENAME

        # 初回の件数と拡大できる範囲を、利用できるメモリ量に比例させる。
        # 容量が不明なら従来の初期値を使い、以降は成功・OOM の実績で調整する。
        scale = 1.0
        if self.gpu_memory_mib > 0:
            budget = self.gpu_memory_mib * self.vram_fraction
            if self.gpu_free_mib is not None:
                budget = min(budget, max(0, self.gpu_free_mib))
            scale = budget / _REFERENCE_VRAM_MIB
        self.limit = max(1, min(self.max_batch_size, round(DEFAULT_MAX_BATCH * scale)))
        start = round(self.initial * min(1.0, scale))
        learned = self._cached_size(self._load())
        self.current = max(1, min(learned or start, self.limit))
        # 実行時の上限を適用する前の履歴を保存時の比較に使う。
        self._baseline = learned

    def _cached_size(self, records: Mapping[str, Any]) -> int | None:
        value = records.get(self.key)
        return value if type(value) is int and value > 0 else None

    def apply_batch_size(self, count: int) -> None:
        """明示した件数を初期値かつ上限にする。自動調整の履歴に混ぜない。"""
        if count > self.limit:
            reason = (
                "--max-batch-size"
                if self.limit == self.max_batch_size
                else "空き VRAM と --vram-fraction"
            )
            log.warning(
                "--batch-size %d を %s の制約で %d 件に制限する",
                count,
                reason,
                self.limit,
                extra={"requested_batch_size": count, "batch_size": self.limit, "reason": reason},
            )
        self.limit = max(1, min(count, self.limit))
        self.current = self.limit
        self.cache_path = None

    @property
    def key(self) -> str:
        """キャッシュの鍵。"""
        return "|".join(
            (
                self.gpu_name,
                str(self.gpu_memory_mib),
                self.search_mode,
                self.bucket,
                self.engine_version,
            )
        )

    def suggest(self) -> int:
        """次に投入する件数。"""
        return max(1, min(self.current, self.limit))

    def grow(self) -> int:
        """うまくいったので件数を増やす。"""
        before = self.current
        self.current = min(self.limit, max(before + 1, int(before * GROWTH_FACTOR)))
        if self.current != before:
            self._grew = True
            log.debug("投入件数を %d から %d に増やす", before, self.current)
        return self.current

    def shrink(self, attempted: int | None = None) -> int:
        """メモリ不足だったので件数を半分にする。"""
        before = self.current
        self.current = max(1, min(before, attempted or before) // 2)
        self._oom_size = min(self.current, self._oom_size or self.current)
        log.warning(
            "メモリ不足とみて投入件数を %d から %d に減らす",
            before,
            self.current,
            extra={"before": before, "after": self.current},
        )
        return self.current

    def cache_update(self) -> int | None:
        """同じ実行内での再拡大より、実際の OOM による縮小を優先する。"""
        if self.cache_path is None:
            return None
        if self._oom_size is not None:
            return self._oom_size
        if self._grew and self.current > (self._baseline or 0):
            return self.current
        return None

    def save(self) -> None:
        """学習した件数を書き出す。

        **書けなくても実行は止めない。** これは次回を速くするためだけの記録で、
        結果には影響しない。キャッシュの置き場所に書けない環境（読み取り専用で
        マウントした ``/work`` など）でドッキングそのものを失敗させるのは不当。
        """
        update = self.cache_update()
        if self.cache_path is None or update is None:
            return
        from ankyra.io.atomic import atomic_write

        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            # atomic_write は置換で inode が変わるため、隣の固定ファイルをロックする。
            # 別のプロセスがこの間に追加した他の GPU・区分の学習値も残す。
            lock = self.cache_path.with_name(self.cache_path.name + ".lock")
            with lock.open("a") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                records = self._load()
                latest = self._cached_size(records)
                if latest is not None:
                    # 別プロセスが拡大後に OOM で縮小した値は、元の値より大きい場合もある。
                    # 記録が変わっていたら古い成功記録は捨て、OOM 同士は小さい方を残す。
                    if latest != self._baseline:
                        if self._oom_size is None:
                            return
                        update = min(update, latest)
                    if latest == update:
                        return
                records[self.key] = update
                with atomic_write(self.cache_path) as output:
                    output.write(
                        json.dumps(records, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
                    )
                self._baseline = update
        except OSError as error:
            log.warning(
                "投入件数のキャッシュを書けないので記録しない: %s（%s）",
                self.cache_path,
                error.strerror or error,
                extra={"path": str(self.cache_path)},
            )

    def _load(self) -> dict[str, Any]:
        if self.cache_path is None or not self.cache_path.is_file():
            return {}
        try:
            loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            log.debug("投入件数のキャッシュが読めないので無視する: %s", self.cache_path)
            return {}
        return loaded if isinstance(loaded, dict) else {}


#: バッチを1つ処理する関数。``(化合物の組, 作業ディレクトリ, GPU番号)`` を受ける。
BatchRunner = Callable[[list[tuple[str, Path]], Path, int], list[DockOutcome]]


@contextmanager
def _watch_interrupts() -> Iterator[Callable[[], None]]:
    """シグナルをメインスレッドの待ち合わせで扱い、終了処理を中断させない。"""
    interrupted = False

    def notify(signum: int, frame: FrameType | None) -> None:
        nonlocal interrupted
        interrupted = True

    def check() -> None:
        if interrupted:
            raise KeyboardInterrupt

    main_thread = threading.current_thread() is threading.main_thread()
    if main_thread:
        previous_int = signal.signal(signal.SIGINT, notify)
        previous_term = signal.signal(signal.SIGTERM, notify)
    try:
        yield check
        check()
    finally:
        if main_thread:
            signal.signal(signal.SIGTERM, previous_term)
            signal.signal(signal.SIGINT, previous_int)


@dataclass
class _Batch:
    gpu: int
    compounds: list[tuple[str, Path]]
    tuner: BatchTuner
    retry: bool = False

    def split(self, outcomes: list[DockOutcome]) -> list[_Batch]:
        """一括失敗の原因を切り分ける。個別に得た結果は再実行しない。"""
        if len(outcomes) != len(self.compounds):
            return []
        if any(item.ok for item in outcomes):
            if (
                not self.retry
                and len(outcomes) == self.tuner.suggest()
                and all(item.ok for item in outcomes)
            ):
                self.tuner.grow()
            return []
        errors = {item.error or "" for item in outcomes}
        if any(looks_like_oom(message) for message in errors):
            self.tuner.shrink(len(self.compounds))
        elif len(errors) != 1 or not re.search(
            r"\bligands?\b|\bmolecules?\b|smiles|invalid sdf|sdf (?:parse|read)|配位子",
            next(iter(errors)),
            re.I,
        ):
            # タイムアウトや受容体・環境の異常を単一化合物まで繰り返さない。
            return []
        if len(self.compounds) < 2:
            return []
        mid = len(self.compounds) // 2
        return [
            _Batch(self.gpu, part, self.tuner, retry=True)
            for part in (self.compounds[:mid], self.compounds[mid:])
        ]


def run_batches(
    compounds: Sequence[tuple[str, Path]],
    *,
    dock: BatchRunner,
    workdir: Path,
    gpus: Sequence[int],
    batch_size: int | None = None,
    tuner: BatchTuner | None = None,
    tuner_factory: Callable[[int, str], BatchTuner] | None = None,
    heavy_atoms_by_id: Mapping[str, int] | None = None,
    remaining_compounds: Iterator[tuple[str, Path, int | None]] | None = None,
    on_progress: Callable[[DockOutcome], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
    cancelled: threading.Event | None = None,
    initial_batches: dict[int, int] | None = None,
) -> list[DockOutcome]:
    """GPU 1枚につき実行中のバッチを1つに限る。返す順序は完了順。

    分配・投入件数の調整・進捗の記録は親に集約し、ワーカには外部計算だけを任せる。
    失敗率超過では新しい投入を止め、シグナルや例外では実行中の子孫も止める。
    """
    if not compounds and remaining_compounds is None:
        return []
    if not gpus:
        raise EnvironmentNotReady(
            ErrorCode.NO_GPU, "使える GPU が無い", "ankyra doctor --json で確認すること"
        )

    pending: dict[str, deque[tuple[str, Path]]] = {}

    def enqueue(item: tuple[str, Path], size: int | None) -> None:
        bucket = size_bucket(size)
        if bucket not in pending:
            pending[bucket] = deque()
        pending[bucket].append(item)

    sizes = heavy_atoms_by_id or {}
    for item in compounds:
        enqueue(item, sizes.get(item[0]))
    devices = list(dict.fromkeys(gpus))
    dirs = {gpu: workdir / f"gpu{gpu}_slot{slot}" for slot, gpu in enumerate(devices)}
    tuners: dict[tuple[int, str], BatchTuner] = {}
    retries: dict[int, deque[_Batch]] = {gpu: deque() for gpu in devices}
    results: list[DockOutcome] = []

    def stopped() -> bool:
        return stop_requested is not None and stop_requested()

    def read_one() -> bool:
        if remaining_compounds is None:
            return False
        check_interrupt()
        if not initial:
            collect_ready()
        if stopped():
            return False
        item = next(remaining_compounds, None)
        if item is None or stopped():
            return False
        cid, path, size = item
        enqueue((cid, path), size)
        return True

    def take_batch(gpu: int) -> _Batch | None:
        if stopped():
            return None
        if retries[gpu]:
            retry = retries[gpu].popleft()
            # 最初の半分でも OOM が発生した場合は、後半にも小さい上限を適用する。
            take = retry.tuner.suggest()
            if len(retry.compounds) > take:
                retries[gpu].appendleft(replace(retry, compounds=retry.compounds[take:]))
                retry = replace(retry, compounds=retry.compounds[:take])
            return retry
        # 先頭の1件で区分を決めてから、その GPU・区分の最新の件数を使う。
        if not pending and not read_one():
            return None

        bucket = next(iter(pending))
        active = tuners.get((gpu, bucket))
        if active is None:
            if tuner_factory is not None:
                active = tuner_factory(gpu, bucket)
            elif tuner is not None:
                active = replace(tuner, bucket=bucket)
            else:
                active = BatchTuner(bucket=bucket)
            if batch_size is not None:
                active.apply_batch_size(batch_size)
            log.info(
                "GPU %d の %s は初期 %d 件、上限 %d 件で調整する",
                gpu,
                bucket,
                active.suggest(),
                active.limit,
                extra={"gpu": gpu, "batch_size": active.suggest(), "tuning_key": active.key},
            )
        target = active.suggest()
        queue = pending[bucket]
        # 対象区分だけで推奨件数を満たす。偏りがあれば、前回から残った別区分も
        # 含め、未投入の合計が推奨件数の4倍に達したところで部分バッチを送る。
        while len(queue) < target and sum(map(len, pending.values())) < 4 * target:
            if not read_one():
                break
        if stopped():
            return None
        batch = [queue.popleft() for _ in range(min(target, len(queue)))]
        if not queue:
            del pending[bucket]
        elif remaining_compounds is not None:
            # 先読み済みの別の区分を待たせ続けない。
            pending[bucket] = pending.pop(bucket)
        return _Batch(gpu, batch, active)

    def finish(job: _Batch, outcomes: list[DockOutcome]) -> None:
        parts = job.split(outcomes)
        if parts:
            # 前半がさらに分割された場合も、確定した結果をすぐ履歴に残す。
            if not stopped():
                retries[job.gpu].extendleft(reversed(parts))
            return
        kept = _relocate_poses(
            outcomes,
            workdir / "poses",
            # ID 自体に区切り文字を含められるため、各 ID の境界を保つ。
            label=_short_digest(json.dumps([cid for cid, _ in job.compounds])),
        )
        results.extend(kept)
        if on_progress is not None:
            for outcome in kept:
                on_progress(outcome)

    inflight: dict[Future[list[DockOutcome]], _Batch] = {}
    free = list(devices)
    initial = True

    def collect_ready() -> None:
        for task in tuple(inflight):
            if task.done():
                finished = inflight.pop(task)
                finish(finished, task.result())
                free.append(finished.gpu)

    with _watch_interrupts() as check_interrupt:
        pool = ThreadPoolExecutor(max_workers=len(devices), thread_name_prefix="ankyra-gpu")
        try:
            while free or inflight:
                available, free = free, []
                for gpu in available:
                    check_interrupt()
                    job = take_batch(gpu)
                    if not initial:
                        collect_ready()
                    check_interrupt()
                    if job is not None and not stopped():
                        task = pool.submit(dock, job.compounds, dirs[gpu], gpu)
                        inflight[task] = job
                        # 先読み中に止まった区分を実績や学習値に含めない。
                        tuners[gpu, job.tuner.bucket] = job.tuner
                        if initial_batches is not None:
                            initial_batches.setdefault(gpu, len(job.compounds))
                initial = False
                if free or not inflight:
                    continue
                wait(inflight, timeout=0.2, return_when=FIRST_COMPLETED)
                check_interrupt()
                collect_ready()
        except BaseException:
            # executor がスレッドの終了を待つ前に、外部プロセスを止める。
            if cancelled is not None:
                cancelled.set()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            for path in dirs.values():
                shutil.rmtree(path, ignore_errors=True)

    # 同一キーでは OOM 後の最小件数を優先し、成功だけなら最大の成長値を使う。
    updates: dict[tuple[Path | None, str], list[BatchTuner]] = {}
    for active in tuners.values():
        if active.cache_update() is not None:
            updates.setdefault((active.cache_path, active.key), []).append(active)
    for candidates in updates.values():
        reductions = [t for t in candidates if t._oom_size is not None]
        if reductions:
            min(reductions, key=lambda t: t._oom_size or t.current).save()
        else:
            max(candidates, key=lambda t: t.current).save()
    return results


def _relocate_poses(
    outcomes: list[DockOutcome], poses_dir: Path, *, label: str
) -> list[DockOutcome]:
    """ポーズファイルをワーカの作業ディレクトリから、掃除されない場所へ移す。

    ワーカの作業ディレクトリは実行の最後にまとめて消すので、そこに置いたままだと
    呼び出し側（`--is-dump` の保存処理）が触る前に消える。

    移し先の名前は**そのバッチ**を表す札から作る。
    """
    from ankyra.prep.ligand import safe_filename

    # **同じファイルを指す結果が複数ある。** Uni-Dock2 は1バッチの全化合物の
    # ポーズを1つの SDF に書くので、先頭の化合物で move すると後続の
    # `pose_path` が消えたファイルを指す（8件で残ったのは3件だった）。
    # 1つの元ファイルは**1回だけ**移し、それを指していた結果すべてを付け替える。
    moved: list[DockOutcome] = []
    relocated: dict[str, str] = {}
    for outcome in outcomes:
        if outcome.pose_path is None:
            moved.append(outcome)
            continue
        source_key = str(Path(outcome.pose_path))
        if source_key in relocated:
            moved.append(replace(outcome, pose_path=relocated[source_key]))
            continue
        source = Path(source_key)
        if not source.is_file():
            moved.append(replace(outcome, pose_path=None))
            continue
        poses_dir.mkdir(parents=True, exist_ok=True)
        # 同一バッチ内の異なるファイル名と、ワーカが使い回す同じパスの両方を区別する。
        target = (
            poses_dir
            / f"{safe_filename(source.stem)}_{label}_{_short_digest(source_key)}{source.suffix}"
        )
        shutil.move(str(source), target)
        relocated[source_key] = str(target)
        moved.append(replace(outcome, pose_path=str(target)))
    return moved


def _short_digest(text: str) -> str:
    """名前の衝突を避けるための短いハッシュ。"""
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


__all__ = [
    "BATCH_TUNING_FILENAME",
    "DEFAULT_INITIAL_BATCH",
    "DEFAULT_MAX_BATCH",
    "DEFAULT_VRAM_FRACTION",
    "GROWTH_FACTOR",
    "BatchTuner",
    "GpuInfo",
    "discover_gpus",
    "looks_like_oom",
    "parse_gpu_spec",
    "resolve_gpus",
    "run_batches",
    "size_bucket",
    "visible_device_mask",
]
