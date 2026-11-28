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
from ankyra.io.library import DEFAULT_ID_COLUMN, DOCKING_COLUMN, LIBNAME_COLUMN, read_library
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
    path: str | Path,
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
    library = read_library(path, idcol=idcol)
    values = rand(len(library))
    libname = Path(path).stem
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
        path,
        extra={"n_compounds": len(compounds), "libname": libname},
    )
    return compounds


def load_initial_library(
    path: str | Path, *, idcol: str = DEFAULT_ID_COLUMN, featurizer: Featurizer
) -> list[Compound]:
    """初期化合物リストを読む。3つの値すべてに ``-3.0`` を入れる（PLAN.md 3.3.1）。"""
    library = read_library(path, idcol=idcol)
    libname = Path(path).stem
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
    path: str | Path, *, idcol: str = DEFAULT_ID_COLUMN, featurizer: Featurizer
) -> list[Compound]:
    """既にドッキング済みの化合物リストを読む（PLAN.md 3.3.1）。

    ``Docking`` 列の値を ``Docking`` / ``Predict`` / ``Confidence`` の3つに入れる。
    ``Libname`` 列があればその値、無ければ ``'Restart'``。
    """
    library = read_library(path, idcol=idcol)
    scores = library.optional_floats(DOCKING_COLUMN)
    if scores is None:
        from ankyra.errors import ErrorCode, InputError

        raise InputError(
            ErrorCode.INVALID_LIBRARY_CSV,
            f"再開用リストに {DOCKING_COLUMN} 列が無い: {path}",
            f"{DOCKING_COLUMN} 列に既に計算したスコアを入れること",
        )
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


def is_skip(value: str | None) -> bool:
    """``--restart-path`` が ``'Skip'`` かどうか（PLAN.md 3.2）。"""
    return value is None or value.strip() == SKIP_MARKER


__all__ = [
    "SKIP_MARKER",
    "Featurizer",
    "check_id_collisions",
    "drop_unfeaturizable",
    "is_skip",
    "load_initial_library",
    "load_main_library",
    "load_restart_library",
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


def check_id_collisions(groups: list[tuple[str, list[Compound]]]) -> None:
    """複数の化合物リストを横断して ID の衝突を調べる。

    **各ファイル内の重複検査だけでは足りない。** ドッキングの結果は
    ``{ID: スコア}`` の辞書で化合物に戻すので、主リストと初期リストに同じ ID の
    別の化合物があると、**片方のスコアが両方の行に書かれる**（終了コード0のまま）。

    同じ ID で **SMILES が違う**場合は別の化合物なので、計算を始める前に止める。
    同じ ID で SMILES も同じ場合は、同じ化合物を二重に数えているだけなので
    警告にとどめる（スコアは同じ値になるため結果は壊れない）。

    Raises:
        UsageError: 同じ ID が別の SMILES を指している場合。該当行を列挙する。
    """
    seen: dict[str, tuple[str, str]] = {}
    conflicts: list[str] = []
    duplicates: list[str] = []
    for libname, compounds in groups:
        for compound in compounds:
            key = compound["ID"]
            if key not in seen:
                seen[key] = (compound["SMILES"], libname)
                continue
            previous_smiles, previous_lib = seen[key]
            if previous_smiles == compound["SMILES"]:
                duplicates.append(f"{key}（{previous_lib} と {libname}）")
            else:
                conflicts.append(
                    f"{key}: {previous_lib} では {previous_smiles}、"
                    f"{libname} では {compound['SMILES']}"
                )

    if duplicates:
        log.warning(
            "同じ ID と同じ SMILES の行が %d 件ある: %s",
            len(duplicates),
            " / ".join(duplicates[:5]),
            extra={"n_duplicates": len(duplicates)},
        )
    if conflicts:
        from ankyra.errors import ErrorCode, UsageError

        shown = " / ".join(conflicts[:10])
        more = f"（ほか {len(conflicts) - 10} 件）" if len(conflicts) > 10 else ""
        raise UsageError(
            ErrorCode.INVALID_LIBRARY_CSV,
            f"同じ ID が別の化合物を指している: {shown}{more}",
            "ID は計算結果を化合物に戻す鍵なので、リストをまたいで一意にすること。"
            "このまま計算すると片方のスコアが両方の行に書かれる",
        )
