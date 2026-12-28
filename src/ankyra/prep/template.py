"""テンプレートドッキングの前検査（PLAN.md 7.2）。

Uni-Dock2 のテンプレートドッキングは、対象化合物を参照化合物に重ね合わせ、
**重ね合わせた後は並進も回転もしない。** 共通骨格以外のねじれ角だけが動く
（docs/engines.md §2.6 の README 引用）。

したがって**共通骨格を持たない化合物を投げると、意味のない結果が返る。**
エンジンは拒否しないので、本ツールが事前に検出して理由つきの失敗として記録し、
計算に投げない。

参照化合物の SDF も実行前に検証する。

1. 分子がちょうど1つか
2. 3次元座標を持つか
3. 受容体のボックス内にあるか
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Final

from ankyra.errors import ErrorCode, InputError
from ankyra.io.box import Box
from ankyra.logging_setup import get_logger
from ankyra.prep.ligand import DroppedCompound, PreparedLigand

log = get_logger("prep.template")

#: 共通骨格とみなす最小の重原子数の、絶対的な下限。
#: 参照化合物が極端に小さい場合でも、これ未満は「骨格を共有している」と言えない。
MIN_CORE_ATOMS_FLOOR: Final[int] = 6

#: 既定の下限を、参照化合物の重原子数に対する割合で決める。
#:
#: 実測（ビオチン16原子を参照にした場合。docs/engines.md §2.13）:
#:   真の類縁体         11〜16 原子（参照の 69〜100%）
#:   無関係な医薬品12件   4〜 7 原子（参照の 25〜 44%）
#: 50% で切ると、この境目のちょうど間に入る（16原子なら 8 原子）。
MIN_CORE_ATOMS_FRACTION: Final[float] = 0.5

#: 最大共通部分構造の探索に与える上限（秒）。大きな分子で止まらないようにする。
MCS_TIMEOUT_S: Final[int] = 10

#: 除去の理由。
REASON_NO_COMMON_CORE: Final[str] = "no_common_core"


@dataclass(frozen=True)
class ReferenceMolecule:
    """検証済みの参照化合物。"""

    path: Path
    mol: Any
    n_heavy_atoms: int
    centroid: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "n_heavy_atoms": self.n_heavy_atoms,
            "centroid": list(self.centroid),
        }


def load_reference(path: str | Path, *, box: Box | None = None) -> ReferenceMolecule:
    """参照化合物の SDF を読んで検証する。問題があれば**実行前に**エラーにする。"""
    from rdkit import Chem

    file_path = Path(path)
    if not file_path.is_file():
        raise InputError(
            ErrorCode.INPUT_NOT_FOUND,
            f"参照化合物の SDF が無い: {file_path}",
            "--template-sdf に実在する SDF のパスを与えること",
        )

    try:
        # RDKit が短い壊れたレコードを読み飛ばしても見逃さないよう、区切りの後も調べる。
        record = BytesIO()
        with file_path.open("rb") as source:
            for index, line in enumerate(source):
                # Molfile の2行目、21〜22桁。Z が非ゼロだと RDKit は 2D も 3D に補正する。
                if index == 1 and line[20:22].upper() == b"2D":
                    raise InputError(
                        ErrorCode.INVALID_REFERENCE_SDF,
                        f"参照化合物の SDF に 2D と指定されている: {file_path}",
                        "結合部位での3次元のポーズを持つ SDF を指定すること",
                    )
                record.write(line)
                if line.rstrip() == b"$$$$":
                    break
            if any(line.strip() for line in source):
                raise InputError(
                    ErrorCode.INVALID_REFERENCE_SDF,
                    f"参照化合物の SDF にレコードが 2 個以上ある: {file_path}",
                    "参照化合物は1分子だけの SDF にすること。壊れたレコードも除くこと",
                )
        record.seek(0)
        mol = next(Chem.ForwardSDMolSupplier(record, removeHs=False), None)
    except (OSError, ValueError, RuntimeError) as exc:
        raise InputError(
            ErrorCode.INVALID_REFERENCE_SDF,
            f"SDF を読めない: {file_path}",
            "3次元座標つきの1分子の SDF を指定すること",
        ) from exc

    if mol is None:
        raise InputError(
            ErrorCode.INVALID_REFERENCE_SDF,
            f"参照化合物の SDF から分子を読めなかった: {file_path}",
            "RDKit が読める SDF にすること（3次元座標つきの1分子）",
        )

    if mol.GetNumConformers() == 0:
        raise InputError(
            ErrorCode.INVALID_REFERENCE_SDF,
            f"参照化合物に座標が無い: {file_path}",
            "3次元座標を持つ SDF にすること。重ね合わせる位置が決まらない",
        )

    conformer = mol.GetConformer()
    positions = conformer.GetPositions()

    # 平面分子の正しい3Dポーズも受け付ける。軸方向の広がりでは次元を判定できない。
    import numpy as np

    if not conformer.Is3D() or not np.isfinite(positions).all() or not len(positions):
        raise InputError(
            ErrorCode.INVALID_REFERENCE_SDF,
            f"参照化合物に有効な3次元座標が無い: {file_path}",
            "3次元のポーズを持つ SDF を指定すること",
        )
    if len(positions) > 1 and np.linalg.norm(positions - positions[0], axis=1).max() < 1e-6:
        raise InputError(
            ErrorCode.INVALID_REFERENCE_SDF,
            f"参照化合物の全原子が同じ位置にある: {file_path}",
            "3次元座標を持つ正しい SDF にすること",
        )
    heavy = Chem.RemoveHs(mol).GetNumAtoms()
    centroid = (
        float(positions[:, 0].mean()),
        float(positions[:, 1].mean()),
        float(positions[:, 2].mean()),
    )

    if box is not None:
        outside = [
            index
            for index, point in enumerate(positions)
            if not box.contains((float(point[0]), float(point[1]), float(point[2])))
        ]
        if not box.contains(centroid):
            raise InputError(
                ErrorCode.INVALID_REFERENCE_SDF,
                f"参照化合物の重心 {tuple(round(v, 3) for v in centroid)} が"
                f"ボックスの外にある（中心 {box.center}、大きさ {box.size}）",
                "参照化合物と同じ場所にボックスを置くこと。"
                "受容体と参照化合物が同じ座標系かどうかも確認すること",
            )
        if outside:
            log.warning(
                "参照化合物の原子 %d / %d 個がボックスの外にある。"
                "ボックスを広げるか中心を見直すこと",
                len(outside),
                len(positions),
                extra={"n_outside": len(outside), "n_atoms": len(positions)},
            )

    log.info(
        "参照化合物を読んだ: 重原子 %d 個、重心 %s",
        heavy,
        tuple(round(v, 3) for v in centroid),
        extra={"n_heavy_atoms": heavy},
    )
    return ReferenceMolecule(path=file_path, mol=mol, n_heavy_atoms=heavy, centroid=centroid)


def default_min_core_atoms(reference: ReferenceMolecule) -> int:
    """参照化合物の大きさから、共通骨格の下限を決める。

    固定の絶対値にしない。参照化合物が小さいと達成不可能な値になり、
    大きいと偶然の一致を通してしまうからである。
    実測の根拠は :data:`MIN_CORE_ATOMS_FRACTION` の説明にある。
    """
    import math

    scaled = math.ceil(MIN_CORE_ATOMS_FRACTION * reference.n_heavy_atoms)
    return max(MIN_CORE_ATOMS_FLOOR, scaled)


def common_core_size(reference: Any, candidate: Any, *, timeout_s: int = MCS_TIMEOUT_S) -> int:
    """参照化合物と対象化合物の最大共通部分構造の重原子数。

    水素を外してから比べる（水素を含めると数が水素の付き方で揺れる）。
    探索に上限を与えて、大きな分子で止まらないようにする。
    """
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    a = Chem.RemoveHs(reference)
    b = Chem.RemoveHs(candidate)
    result = rdFMCS.FindMCS(
        [a, b],
        timeout=timeout_s,
        ringMatchesRingOnly=True,
        completeRingsOnly=False,
    )
    return int(result.numAtoms)


def filter_by_common_core(
    reference: ReferenceMolecule,
    ligands: list[PreparedLigand],
    *,
    min_core_atoms: int | None = None,
    timeout_s: int = MCS_TIMEOUT_S,
) -> tuple[list[PreparedLigand], list[DroppedCompound]]:
    """共通骨格が小さすぎる化合物を落とす。

    **黙って変な結果を返させない**（PLAN.md 7.2）。テンプレートドッキングは
    重ね合わせた後に並進も回転もしないので、共通骨格が無い化合物を投げると
    参照化合物の位置に無関係な分子を押し込んだ結果が返る。

    Args:
        min_core_atoms: 共通骨格の下限。``None`` なら参照化合物の大きさから決める
            （:func:`default_min_core_atoms`）。

    Returns:
        （残った化合物、落とした化合物）
    """
    threshold = default_min_core_atoms(reference) if min_core_atoms is None else int(min_core_atoms)
    kept: list[PreparedLigand] = []
    dropped: list[DroppedCompound] = []
    sizes: list[int] = []

    for ligand in ligands:
        try:
            size = common_core_size(reference.mol, ligand.mol, timeout_s=timeout_s)
        except Exception as exc:
            dropped.append(
                DroppedCompound(
                    id=ligand.id,
                    smiles=ligand.smiles,
                    reason=REASON_NO_COMMON_CORE,
                    detail=f"共通骨格を調べられなかった: {type(exc).__name__}: {exc}",
                )
            )
            continue
        sizes.append(size)
        if size < threshold:
            dropped.append(
                DroppedCompound(
                    id=ligand.id,
                    smiles=ligand.smiles,
                    reason=REASON_NO_COMMON_CORE,
                    detail=(
                        f"参照化合物との共通骨格が重原子 {size} 個しかない"
                        f"（下限 {threshold}）。テンプレートドッキングは"
                        "重ね合わせた後に並進も回転もしないので、意味のある結果にならない"
                    ),
                )
            )
            continue
        kept.append(ligand)

    if dropped:
        log.warning(
            "共通骨格が小さすぎる化合物を %d 件落とした（残り %d 件、下限 %d）",
            len(dropped),
            len(kept),
            threshold,
            extra={
                "n_dropped": len(dropped),
                "n_kept": len(kept),
                "min_core_atoms": threshold,
                "core_sizes": sorted(sizes)[:20],
            },
        )
    return kept, dropped


def load_core_atom_mapping(path: str | Path) -> list[dict[str, Any]] | dict[str, Any]:
    """``--core-atom-mapping`` の JSON を読む。

    Uni-Dock2 の ``core_atom_mapping_dict_list`` にそのまま渡す。
    形は上流に委ねるが、**最上位が一覧であること**だけは確かめる
    （辞書を渡すと無言で無視されるため）。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise InputError(
            ErrorCode.INPUT_NOT_FOUND,
            f"原子対応の JSON が無い: {file_path}",
            "--core-atom-mapping に実在する JSON のパスを与えること",
        )
    try:
        loaded = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"原子対応の JSON を解釈できない: {file_path}: {exc}",
            "JSON として正しい内容にすること",
        ) from exc
    if isinstance(loaded, dict):
        # {"化合物ID": {...}} の形。どの化合物のものか曖昧でないので、こちらを推奨する
        return loaded
    if not isinstance(loaded, list):
        raise InputError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"原子対応の JSON は一覧か辞書でなければならない（{type(loaded).__name__} だった）",
            "化合物ごとの対応を並べた一覧か、"
            '{"化合物ID": {...}} の形の辞書にすること。'
            "一覧が化合物数より短ければ、残りは自動計算される",
        )
    # **要素を取り除かない。** 一覧は位置で化合物に対応するので、
    # 不正な要素を落とすと後続の対応が別の化合物に移る
    # （`[null, {...}]` で2番目の対応が1番目の化合物に付いていた）。
    # `null` は「この化合物は自動計算」の意味として位置ごと残す。
    for index, item in enumerate(loaded):
        if item is not None and not isinstance(item, dict):
            raise InputError(
                ErrorCode.INVALID_CONFIG_FILE,
                f"原子対応の {index} 番目が辞書でも null でもない（{type(item).__name__}）",
                "各要素は化合物1件の対応（辞書）か、自動計算に任せる null にすること。"
                "要素を取り除くと以降の対応が別の化合物に移るので、ここで止める",
            )
    return list(loaded)


__all__ = [
    "MCS_TIMEOUT_S",
    "MIN_CORE_ATOMS_FLOOR",
    "MIN_CORE_ATOMS_FRACTION",
    "REASON_NO_COMMON_CORE",
    "ReferenceMolecule",
    "common_core_size",
    "default_min_core_atoms",
    "filter_by_common_core",
    "load_core_atom_mapping",
    "load_reference",
    "resolve_core_atom_mapping",
]


def resolve_core_atom_mapping(
    loaded: list[dict[str, Any]] | dict[str, Any], compound_ids: Sequence[str]
) -> dict[str, Any]:
    """``--core-atom-mapping`` の内容を **化合物 ID から対応への辞書**にする。

    Uni-Dock2 の ``core_atom_mapping_dict_list`` は渡した配位子の**並び順**で
    対応付けられる。一覧をそのまま持ち回すと、バッチを分けた時点で別の化合物に
    別の対応が当たる（``--batch-size 1`` では2番目の化合物に1番目の対応が付く）。
    前処理での除外や OOM による再分割でも位置が変わる。
    そこで**読み込んだ時点で ID に結び付け**、位置に依存しない形にする。

    2つの形を受け付ける。

    - 一覧: 化合物リストの**行の順**に対応させる（これまでの形）。
      行数より短ければ、残りは上流の自動計算に任せる。
    - 辞書: ``{"化合物ID": {...}}``。**どの化合物のものか曖昧でない**ので、
      件数が合わなくてもよい。

    Raises:
        InputError: 一覧が化合物の件数より長い、または辞書に知らない ID がある場合。
    """
    if isinstance(loaded, dict):
        unknown = sorted(set(loaded) - set(compound_ids))
        if unknown:
            raise InputError(
                ErrorCode.INVALID_CONFIG_FILE,
                f"原子対応に化合物リストに無い ID がある: {', '.join(unknown[:10])}",
                "ID を化合物リストに合わせること",
            )
        return dict(loaded)

    if len(loaded) > len(compound_ids):
        raise InputError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"原子対応が {len(loaded)} 件あるが、化合物は {len(compound_ids)} 件しかない",
            "化合物リストの行の順に対応させるので、件数を超えないようにすること。"
            '曖昧さを避けるには {"化合物ID": {...}} の形で書くこと',
        )
    # `null` は辞書に入れない（= 自動計算）。**位置は zip が保つ**ので、
    # 入れないことで後続がずれることはない
    return {
        compound_id: entry
        for compound_id, entry in zip(compound_ids, loaded, strict=False)
        if entry is not None
    }
