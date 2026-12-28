"""化合物リストの読み込みと初期値（PLAN.md 3.3.1・3.3.2）。

**初期値の決め方を変えない。**

- 化合物リスト: ``numpy.random.rand()`` で化合物リストの**行数ぶんの乱数を一度に生成**し、
  **行の順番で** ``Docking`` / ``Predict`` / ``Confidence`` に同じ値を入れる。
- 初期化合物リスト: 3つすべて ``-3.0``。
- 再開用リスト: ``Docking`` に CSV の ``Docking`` 列の値、``Predict`` / ``Confidence``
  も同じ値。``Libname`` は列があればその値、無ければ ``'Restart'``。

**行の順番で割り当てる**のが要点である。CSV の索引列（非連番でもよい）ではなく、
行の順番を使う。これは 3.3.8 が認めたバグ修正である。

特徴量は Morgan フィンガープリント（ビットベクトル）だけ。半径は ``--degrees``、
ビット幅は ``--nbits``、``float32`` の配列にする。**記述子は足さない。正規化しない。**
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from ankyra.al.compound import (
    INITIAL_SCORE,
    RESTART_LIBNAME,
    Compound,
    make_compound,
)
from ankyra.errors import ErrorCode, InputError, UsageError
from ankyra.io.library import (
    DEFAULT_ID_COLUMN,
    DOCKING_COLUMN,
    LIBNAME_COLUMN,
    Library,
    read_library,
)
from ankyra.logging_setup import get_logger

log = get_logger("al.library")

#: 再開用リストを使わないことを表す値（PLAN.md 3.2 の ``--restart-path`` の ``'Skip'``）。
SKIP_MARKER: Final[str] = "Skip"


@dataclass(frozen=True)
class Featurizer:
    """Morgan フィンガープリント（PLAN.md 3.3.2）。"""

    radius: int
    nbits: int

    def __call__(self, smiles: str) -> Any:
        """SMILES から ``float32`` のビットベクトルを作る。読めなければ ``None``。"""
        from rdkit import Chem, rdBase
        from rdkit.Chem import rdFingerprintGenerator

        with rdBase.BlockLogs():
            # 型情報では非 Optional だが、読めない SMILES では実際に None が返る
            mol: Any = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=self.radius, fpSize=self.nbits)
        fingerprint = generator.GetFingerprint(mol)
        array = np.zeros(self.nbits, dtype=np.float32)
        for bit in fingerprint.GetOnBits():
            array[bit] = 1.0
        return array


def _assign_by_row_order(
    *,
    ids: list[str],
    smiles: list[str],
    values: list[float],
    libnames: list[str],
    featurizer: Featurizer,
) -> list[Compound]:
    """行の順番で値を割り当てる。

    **CSV の索引列は使わない。** 非連番の索引を持つ CSV で壊れていたのを直したもの
    （PLAN.md 3.3.8 が認めたバグ修正）。
    """
    if not (len(ids) == len(smiles) == len(values) == len(libnames)):
        raise AssertionError(
            f"件数が揃っていない: ids={len(ids)} smiles={len(smiles)} "
            f"values={len(values)} libnames={len(libnames)}"
        )
    compounds: list[Compound] = []
    for position in range(len(ids)):
        value = float(values[position])
        compounds.append(
            make_compound(
                compound_id=ids[position],
                smiles=smiles[position],
                fingerprint=featurizer(smiles[position]),
                docking=value,
                predict=value,
                confidence=value,
                libname=libnames[position],
            )
        )
    return compounds


def load_main_library(
    path: str | Path | Library,
    *,
    idcol: str = DEFAULT_ID_COLUMN,
    featurizer: Featurizer,
    rand: Any,
) -> list[Compound]:
    """化合物リストを読み、乱数で初期値を入れる（PLAN.md 3.3.1）。

    Args:
        rand: ``numpy.random.rand`` 相当。**行数ぶんを一度に呼ぶ。**
            1件ずつ呼ぶと乱数の消費の形が変わる（3.3.9-3 で固定している）。
    """
    library = path if isinstance(path, Library) else read_library(path, idcol=idcol)
    values = rand(len(library))
    libname = library.path.stem
    compounds = _assign_by_row_order(
        ids=library.ids,
        smiles=library.smiles,
        values=[float(v) for v in np.asarray(values).reshape(-1)],
        libnames=library.optional_strings(LIBNAME_COLUMN) or [libname] * len(library),
        featurizer=featurizer,
    )
    log.info(
        "化合物リストを読んだ: %d 件（%s）",
        len(compounds),
        library.path,
        extra={"n_compounds": len(compounds), "libname": libname},
    )
    return compounds


def load_initial_library(
    path: str | Path | Library, *, idcol: str = DEFAULT_ID_COLUMN, featurizer: Featurizer
) -> list[Compound]:
    """初期化合物リストを読む。3つの値すべてに ``-3.0`` を入れる（PLAN.md 3.3.1）。"""
    library = path if isinstance(path, Library) else read_library(path, idcol=idcol)
    libname = library.path.stem
    compounds = _assign_by_row_order(
        ids=library.ids,
        smiles=library.smiles,
        values=[INITIAL_SCORE] * len(library),
        libnames=library.optional_strings(LIBNAME_COLUMN) or [libname] * len(library),
        featurizer=featurizer,
    )
    log.info(
        "初期化合物リストを読んだ: %d 件（1サイクル目に必ずドッキングする）",
        len(compounds),
        extra={"n_compounds": len(compounds)},
    )
    return compounds


def load_restart_library(
    path: str | Path | Library, *, idcol: str = DEFAULT_ID_COLUMN, featurizer: Featurizer
) -> list[Compound]:
    """既にドッキング済みの化合物リストを読む（PLAN.md 3.3.1）。

    ``Docking`` 列の値を ``Docking`` / ``Predict`` / ``Confidence`` の3つに入れる。
    ``Libname`` 列があればその値、無ければ ``'Restart'``。
    """
    library = path if isinstance(path, Library) else read_library(path, idcol=idcol)
    scores = restart_scores(library)
    compounds = _assign_by_row_order(
        ids=library.ids,
        smiles=library.smiles,
        values=scores,
        libnames=library.optional_strings(LIBNAME_COLUMN) or [RESTART_LIBNAME] * len(library),
        featurizer=featurizer,
    )
    log.info(
        "再開用リストを読んだ: %d 件（計算済みとして扱う）",
        len(compounds),
        extra={"n_compounds": len(compounds)},
    )
    return compounds


def restart_scores(library: Library) -> list[float]:
    scores = library.optional_floats(DOCKING_COLUMN)
    if scores is None:
        raise InputError(
            ErrorCode.INVALID_LIBRARY_CSV,
            f"再開用リストに {DOCKING_COLUMN} 列が無い: {library.path}",
            f"{DOCKING_COLUMN} 列に既に計算したスコアを入れること",
        )
    return scores


def is_skip(value: str | None) -> bool:
    """``--restart-path`` が ``'Skip'`` かどうか（PLAN.md 3.2）。"""
    return value is None or value.strip() == SKIP_MARKER


__all__ = [
    "SKIP_MARKER",
    "Featurizer",
    "LibraryGroups",
    "check_id_collisions",
    "drop_unfeaturizable",
    "is_skip",
    "load_initial_library",
    "load_main_library",
    "load_restart_library",
    "read_groups",
    "restart_scores",
]


def drop_unfeaturizable(
    compounds: list[Compound], *, libname: str
) -> tuple[list[Compound], list[dict[str, str]]]:
    """フィンガープリントを作れなかった行を落とす。落とした分を返す。

    `Featurizer` は RDKit が読めない SMILES に対して ``None`` を返す。
    そのままにすると、**選ばれなかった行でも**予測の段で
    ``np.stack`` が ``None`` を掴んで能動学習全体が落ちる（1行の不正な SMILES で
    正常な化合物のドッキング結果もチェックポイントも失われる）。

    **落とすのは乱数を割り当てた後である。** 3.3.1 は「化合物リストの行数ぶんの
    乱数を一度に生成」すると決めているので、読み込む前に行を減らすと乱数列全体が
    変わってしまう。行数ぶん生成して割り当て、そのあとで落とす。
    こうすれば残った行の初期値は、不正な行があってもなくても同じになる。

    3.3.4 のエラー化合物除去（選択後に効く）と役割は同じで、こちらは
    「そもそも特徴量が作れない」行を最初に外すものである。
    """
    kept: list[Compound] = []
    dropped: list[dict[str, str]] = []
    for compound in compounds:
        if compound["FP"] is None:
            dropped.append(
                {
                    "id": compound["ID"],
                    "smiles": compound["SMILES"],
                    "reason": "unreadable_smiles",
                    "detail": "RDKit がこの SMILES を読めないのでフィンガープリントを作れない",
                    "libname": libname,
                }
            )
        else:
            kept.append(compound)
    if dropped:
        log.warning(
            "SMILES を読めない化合物を %d 件落とした（%s、残り %d 件）",
            len(dropped),
            libname,
            len(kept),
            extra={"n_dropped": len(dropped), "libname": libname},
        )
    return kept, dropped


@dataclass(frozen=True)
class LibraryGroups:
    """CSV の検査結果。初期値の割り当てまで主リストの全行・元の順序を保つ。"""

    main: Library
    initial: Library | None
    restart: Library | None
    restart_ids: set[str]
    initial_ids: set[str]
    n_targets: int

    def mapping_ids(self, *, by_id: bool) -> list[str]:
        """一覧は主 CSV の行順。ID 辞書では3リストすべての ID を初出順に扱う。"""
        if not by_id or (self.initial is None and self.restart is None):
            return self.main.ids
        ids = (
            cid
            for library in (self.main, self.initial, self.restart)
            if library is not None
            for cid in library.ids
        )
        return list(dict.fromkeys(ids))


def _count_unique_ids(rows: Iterable[tuple[str, str]]) -> int:
    seen: dict[str, str] = {}
    for cid, smiles in rows:
        if seen.setdefault(cid, smiles) != smiles:
            raise UsageError(
                ErrorCode.INVALID_LIBRARY_CSV,
                f"同じ ID が別の化合物を指している: {cid}（{seen[cid]} と {smiles}）",
                "ID は計算結果を化合物に戻す鍵なので、リストをまたいで一意にすること",
            )
    return len(seen)


def check_id_collisions(groups: list[tuple[str, list[Compound]]]) -> None:
    """読み込み済みのリスト間でも、同じ ID に異なる SMILES があれば拒否する。"""
    _count_unique_ids((c["ID"], c["SMILES"]) for _, compounds in groups for c in compounds)


def read_groups(
    libpath: str, initial_libpath: str | None, restart_path: str | None, *, idcol: str
) -> LibraryGroups:
    """3リストを検査し、同じ ID・SMILES は restart、initial、main の順に優先する。

    dry-run と本実行で同じ判定を使う。ここでは乱数も特徴量も扱わない。
    """
    main = read_library(libpath, idcol=idcol)
    initial = read_library(initial_libpath, idcol=idcol) if initial_libpath else None
    restart = None if is_skip(restart_path) else read_library(str(restart_path), idcol=idcol)
    if restart is None and initial is None:
        return LibraryGroups(main, None, None, set(), set(), len(main))

    n_unique = _count_unique_ids(
        pair
        for library in (restart, initial, main)
        if library is not None
        for pair in zip(library.ids, library.smiles, strict=True)
    )
    restart_ids = set(restart.ids) if restart is not None else set()
    initial_ids = set(initial.ids) - restart_ids if initial is not None else set()
    return LibraryGroups(
        main, initial, restart, restart_ids, initial_ids, n_unique - len(restart_ids)
    )
