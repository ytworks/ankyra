"""GPU の作業分配と、投入件数の自動調整（PLAN.md 7.2）。

Uni-Dock2 には**バッチ数を指定する引数が無い**（docs/engines.md §2.7 で両層を確認）。
したがって「1回の呼び出しに渡す化合物の件数」そのものを刻むのが唯一の制御手段である。

方針:

1. GPU のメモリ量を取得し、``--vram-fraction``（既定 0.9）を掛けた値を上限の目安にする。
2. **控えめな件数から始め、実測して広げる。** 1バッチ終わるごとに所要時間を測り、
   うまくいっていれば件数を増やす（1.5倍）。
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

import json
import os
import shutil
import subprocess
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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

#: 件数を増やすときの倍率（PLAN.md 7.2 の「例：1.5倍」）。
GROWTH_FACTOR: Final[float] = 1.5

#: 学習した件数の置き場所。
BATCH_TUNING_FILENAME: Final[str] = "batch_tuning.json"

#: メモリ不足を示す文字列。エンジンの出力から判断する。
_OOM_MARKERS: Final[tuple[str, ...]] = (
    "out of memory",
    "outofmemory",
    "cuda error",
    "cudaerrormemoryallocation",
    "bad_alloc",
    "oom",
)


@dataclass(frozen=True)
class GpuInfo:
    """GPU 1枚の情報。"""

    index: int
    name: str
    memory_total_mib: int


def visible_device_mask() -> list[int] | None:
    """親プロセスに許可された GPU 番号。制限が無ければ ``None``。

    **`nvidia-smi` は `CUDA_VISIBLE_DEVICES` を見ない。** 搭載されている GPU を
    すべて報告するので、これを使うだけだと共有機で
    `CUDA_VISIBLE_DEVICES=2` のように1枚だけ割り当てられていても
    `--gpus all` が全枚数を選び、**他の利用者の GPU に計算を投げる**。
    （実際にこの不具合を踏み、`CUDA_VISIBLE_DEVICES=6,7` で始めた測定が
    物理 GPU 0番・1番に投げられていた。）

    空文字列は「1枚も使わせない」という意味なので、空の一覧を返す。
    数字でない要素（GPU の UUID 指定）が混ざっている場合は番号に落とせないので、
    制限なしとして扱わず **UUID 指定は番号で絞らない**（`None` を返す）。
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
            indices.append(int(entry))
        except ValueError:
            uuids.append(entry)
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
            [smi, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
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
            gpus.append(
                GpuInfo(index=int(parts[0]), name=parts[1], memory_total_mib=int(float(parts[2])))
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


def resolve_gpus(spec: str | None = None) -> list[int]:
    """``--gpus`` の指定を GPU 番号の一覧にする。

    - ``all``（既定）: 見つかった全部
    - ``0,1``: 番号を直接指定（末尾のカンマも許す。``0,`` で「0番だけ」）
    - ``2``: 枚数の指定（先頭から2枚）
    - ``0``: **番号 0 として扱う。** 「0枚」という指定は常に無意味なので、
      裸の ``0`` は枚数ではありえない。``--gpus 0`` と書いた人は
      ほぼ確実に「GPU 0番」の意味で書いている。

    どう解釈したかは必ずログに出す。曖昧な指定を黙って決めない。

    **枚数をハードコードしない。** 1枚でも8枚でも同じ経路を通る。
    """
    available = discover_gpus()
    if not available:
        raise EnvironmentNotReady(
            ErrorCode.NO_GPU,
            "NVIDIA GPU を検出できない",
            "Uni-Dock2 には GPU が必要。CPU だけで動かすなら --engine vina を使うこと",
        )
    indices = [gpu.index for gpu in available]

    if spec is None or spec.strip().lower() in ("all", ""):
        log.info("GPU %s を使う（all）", indices, extra={"gpus": indices})
        return indices

    text = spec.strip()
    if "," in text:
        chosen: list[int] = []
        for part in text.split(","):
            if not part.strip():
                continue  # 末尾のカンマ（`0,` で「0番だけ」）を許す
            try:
                value = int(part.strip())
            except ValueError as exc:
                raise UsageError(
                    ErrorCode.INVALID_ARGUMENT,
                    f"--gpus の指定が読めない: {spec!r}",
                    "all、0,1 のような番号、または枚数の数値を指定すること",
                ) from exc
            if value not in indices:
                raise UsageError(
                    ErrorCode.INVALID_ARGUMENT,
                    f"GPU {value} は見つからない（見つかったのは {indices}）",
                    "`ankyra doctor --json` で見える GPU を確認すること",
                )
            chosen.append(value)
        if not chosen:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                f"--gpus に GPU 番号が含まれていない: {spec!r}",
                "all、0,1 のような番号、または枚数の数値を指定すること",
            )
        log.info("GPU %s を使う（番号の指定として読んだ）", chosen, extra={"gpus": chosen})
        return chosen

    try:
        count = int(text)
    except ValueError as exc:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--gpus の指定が読めない: {spec!r}",
            "all、0,1 のような番号、または枚数の数値を指定すること",
        ) from exc
    if count == 0:
        # 「0枚」は常に無意味なので、番号 0 の指定として読む
        if 0 not in indices:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                f"GPU 0 は見つからない（見つかったのは {indices}）",
                "`ankyra doctor --json` で見える GPU を確認すること",
            )
        log.info(
            "GPU [0] を使う（0 は枚数ではありえないので番号として読んだ）", extra={"gpus": [0]}
        )
        return [0]
    if count < 0:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--gpus に負の数は指定できない（{count} が与えられた）",
            "all、0,1 のような番号、または使う枚数を指定すること",
        )
    chosen_by_count = indices[:count]
    log.info(
        "GPU %s を使う（%d 枚という指定として読んだ）",
        chosen_by_count,
        count,
        extra={"gpus": chosen_by_count, "requested_count": count},
    )
    return chosen_by_count


def looks_like_oom(message: str | None) -> bool:
    """エンジンの出力がメモリ不足を示しているか。"""
    if not message:
        return False
    lowered = message.lower()
    return any(marker in lowered for marker in _OOM_MARKERS)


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
    #: 現在の件数。
    current: int = field(default=0)
    _records: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.cache_path is None:
            self.cache_path = cache_root() / BATCH_TUNING_FILENAME
        self._records = self._load()
        learned = self._records.get(self.key)
        start = int(learned) if isinstance(learned, int) and learned > 0 else self.initial
        self.current = max(1, min(start, self.max_batch_size))
        if learned:
            log.info(
                "投入件数をキャッシュから %d 件で開始する",
                self.current,
                extra={"batch_size": self.current, "tuning_key": self.key},
            )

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
        return max(1, min(self.current, self.max_batch_size))

    def grow(self) -> int:
        """うまくいったので件数を増やす。"""
        before = self.current
        self.current = max(1, min(int(self.current * GROWTH_FACTOR), self.max_batch_size))
        if self.current != before:
            log.debug("投入件数を %d から %d に増やす", before, self.current)
        return self.current

    def shrink(self) -> int:
        """メモリ不足だったので件数を半分にする。"""
        before = self.current
        self.current = max(1, self.current // 2)
        log.warning(
            "メモリ不足とみて投入件数を %d から %d に減らす",
            before,
            self.current,
            extra={"before": before, "after": self.current},
        )
        return self.current

    def save(self) -> None:
        """学習した件数を書き出す。

        **書けなくても実行は止めない。** これは次回を速くするためだけの記録で、
        結果には影響しない。キャッシュの置き場所に書けない環境（読み取り専用で
        マウントした ``/work`` など）でドッキングそのものを失敗させるのは不当。
        """
        if self.cache_path is None:
            return
        self._records[self.key] = self.current
        from ankyra.io.atomic import atomic_write

        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_write(self.cache_path) as handle:
                handle.write(
                    json.dumps(self._records, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
                )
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
        except (OSError, json.JSONDecodeError):
            log.debug("投入件数のキャッシュが読めないので無視する: %s", self.cache_path)
            return {}
        return loaded if isinstance(loaded, dict) else {}


#: バッチを1つ処理する関数。``(化合物の組, 作業ディレクトリ, GPU番号)`` を受ける。
BatchRunner = Callable[[list[tuple[str, Path]], Path, int], list[DockOutcome]]


def run_batches(
    compounds: Sequence[tuple[str, Path]],
    *,
    dock: BatchRunner,
    workdir: Path,
    gpus: Sequence[int],
    batch_size: int | None = None,
    tuner: BatchTuner | None = None,
    on_progress: Callable[[DockOutcome], None] | None = None,
) -> list[DockOutcome]:
    """化合物を刻んで GPU に投げる。複数GPU なら動的なキューで分配する。

    返す順序は完了順なので、**呼ぶ側が入力順に並べ直すこと**。
    """
    if not compounds:
        return []
    if not gpus:
        raise EnvironmentNotReady(
            ErrorCode.NO_GPU, "使える GPU が無い", "`ankyra doctor --json` で確認すること"
        )

    active = tuner if tuner is not None else BatchTuner(initial=batch_size or DEFAULT_INITIAL_BATCH)
    if batch_size is not None:
        active.current = max(1, batch_size)

    # 仕事は**取りに来た時点で**刻む。事前に等分しない（GPUの性能や化合物の
    # 大きさが揃わないため）し、**事前に全部キューへ積まない**。
    # 積んでしまうと、自動調整で投入件数が増えても同じ実行の後続バッチに反映されず、
    # 最初の値のまま最後まで走る（初期2件で16件を流すと、学習後も8バッチすべて2件だった）。
    pending = list(compounds)
    pending_lock = threading.Lock()

    def take_batch() -> list[tuple[str, Path]] | None:
        """次に処理する分を取り出す。

        自動（`--batch-size auto`）なら**その時点の** `suggest()` で刻む。
        整数で指定された場合は**その値を上限**として守る。利用者が VRAM の
        使用量を見積もって指定した値を自動拡大で超えてはいけない
        （`--batch-size 2` で 8件を流したとき `[2, 3, 3]` になっていた）。
        """
        with pending_lock:
            if not pending:
                return None
            take = max(
                1, active.suggest() if batch_size is None else min(batch_size, active.suggest())
            )
            batch = pending[:take]
            del pending[:take]
            return batch

    # ポーズは掃除の対象外の場所へ移す。ワーカの作業ディレクトリに置いたままだと、
    # 呼び出し側がコピーする前にここで消える（16件で確認した時点で残り0件だった）。
    poses_dir = workdir / "poses"

    results: list[DockOutcome] = []
    results_lock = threading.Lock()

    def worker(gpu: int, slot: int) -> None:
        gpu_dir = workdir / f"gpu{gpu}_slot{slot}"
        while True:
            batch = take_batch()
            if batch is None:
                return
            outcomes = _dock_with_retry(batch, dock=dock, workdir=gpu_dir, gpu=gpu, tuner=active)
            # **掃除より先に**移す
            outcomes = _relocate_poses(
                outcomes,
                poses_dir,
                # そのバッチの化合物から決まる札。ワーカの作業ディレクトリは
                # 使い回され出力名も毎回同じなので、元のパスから名前を作ると
                # 次のバッチが前のバッチのファイルを上書きする
                label=_short_digest("|".join(compound_id for compound_id, _ in batch)),
            )
            with results_lock:
                results.extend(outcomes)
                # **このバッチの分を、全件の完了を待たずに知らせる。**
                # 鍵を握ったまま呼ぶのは、履歴に書く順序を乱さないため
                # （書き出しは追記だけなので短い）
                if on_progress is not None:
                    for outcome in outcomes:
                        on_progress(outcome)

    threads = [
        threading.Thread(target=worker, args=(gpu, slot), name=f"ankyra-gpu{gpu}", daemon=True)
        for slot, gpu in enumerate(gpus)
    ]
    for thread in threads:
        thread.start()
    try:
        for thread in threads:
            thread.join()
    finally:
        # 中断されても、掴んだままの作業ディレクトリを残さない
        for gpu in set(gpus):
            for slot in range(len(gpus)):
                shutil.rmtree(workdir / f"gpu{gpu}_slot{slot}", ignore_errors=True)
    active.save()
    return results


def _relocate_poses(
    outcomes: list[DockOutcome], poses_dir: Path, *, label: str
) -> list[DockOutcome]:
    """ポーズファイルをワーカの作業ディレクトリから、掃除されない場所へ移す。

    ワーカの作業ディレクトリは実行の最後にまとめて消すので、そこに置いたままだと
    呼び出し側（`--is-dump` の保存処理）が触る前に消える。

    移し先の名前は**そのバッチ**を表す札から作る。
    """
    from dataclasses import replace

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
        # 名前は**そのバッチを表す札**から作る。バッチで共有しているので
        # 化合物 ID からは決まらず、元のパスからも決まらない
        # （ワーカの作業ディレクトリは使い回され、出力名も毎回同じなので、
        #   元のパスを使うと次のバッチが前のバッチのファイルを上書きする）
        # 名前は「そのバッチの札」と「元のパス」の**両方**から作る。
        # - 札だけ: メモリ不足で分割したとき、2つの再試行が同じ名前になる
        #   （分割後の作業先は違うのに、バッチの札は同じなので）
        # - 元のパスだけ: ワーカの作業先は使い回され出力名も毎回同じなので、
        #   次のバッチが前のバッチのファイルを上書きする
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

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _dock_with_retry(
    batch: list[tuple[str, Path]],
    *,
    dock: BatchRunner,
    workdir: Path,
    gpu: int,
    tuner: BatchTuner,
) -> list[DockOutcome]:
    """1バッチを処理する。メモリ不足なら半分に割って再実行する。

    1件まで割っても失敗する化合物は、理由つきで失敗として記録し、全体は止めない
    （PLAN.md 7.2）。
    """
    outcomes = dock(batch, workdir, gpu)
    failed = [o for o in outcomes if not o.ok]
    if not failed:
        if len(batch) >= tuner.suggest():
            tuner.grow()
        return outcomes

    # バッチ全体が落ちていて、理由がメモリ不足に見えるなら分割して再実行する
    all_failed = len(failed) == len(outcomes)
    oom = any(looks_like_oom(o.error) for o in failed)
    if all_failed and oom and len(batch) > 1:
        tuner.shrink()
        middle = len(batch) // 2
        log.info(
            "メモリ不足のため %d 件を %d 件と %d 件に分けて再実行する",
            len(batch),
            middle,
            len(batch) - middle,
        )
        # **分けた呼び出しごとに別の作業先を使う。** 同じ場所を使い回すと、
        # 2回目の出力 SDF が1回目のものを上書きし、前半の化合物の
        # `pose_path` が後半だけを含むファイルを指す（実際にそうなっていた）。
        first = _dock_with_retry(
            batch[:middle], dock=dock, workdir=workdir / "split_a", gpu=gpu, tuner=tuner
        )
        second = _dock_with_retry(
            batch[middle:], dock=dock, workdir=workdir / "split_b", gpu=gpu, tuner=tuner
        )
        return [*first, *second]
    return outcomes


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
    "resolve_gpus",
    "run_batches",
    "size_bucket",
    "visible_device_mask",
]
