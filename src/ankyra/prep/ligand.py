"""化合物の前処理と、エラー化合物の除去（PLAN.md 3.3.4）。

3.3.4 の手順を変えない:

1. SMILES を RDKit で読む
2. 水素を付加する
3. 3次元座標を生成する
4. MMFF で**最大1反復だけ**最適化する
5. 構成元素が ``C, H, O, N, F, P, S, Cl, Br`` のいずれにも含まれない元素を持つ化合物を除く
6. 例外が出た化合物も除く

**元素の判定を 3 より前に持ち上げている。** 落ちる化合物の集合は同じで
（許容外の元素を持つ化合物は 3 次元座標が作れても結局落ちる）、変わるのは
ログに出る理由と、無駄な3次元座標生成をしなくなる分の速さだけである。

`MMFFOptimizeMolecule` の戻り値は失敗とみなさない（PLAN.md §4.4 項目10）。
最大1反復では「未収束」が正常な結果であり、3.3.4 は「例外が出た化合物も除く」
としか書いていない。**例外だけが除去の理由である。**
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from ankyra.io.atomic import atomic_write
from ankyra.logging_setup import get_logger

log = get_logger("prep.ligand")

#: 許容する元素（PLAN.md 3.3.4）。この集合を変えない。
ALLOWED_ELEMENTS: Final[frozenset[str]] = frozenset({"C", "H", "O", "N", "F", "P", "S", "Cl", "Br"})

#: MMFF 最適化の反復回数の上限（PLAN.md 3.3.4 の「最大1反復だけ」）。
MMFF_MAX_ITERS: Final[int] = 1


class DropReason:
    """化合物が除かれた理由。機械が読む識別子。"""

    UNPARSABLE: Final = "unparsable_smiles"
    DISALLOWED_ELEMENT: Final = "disallowed_element"
    EMBED_FAILED: Final = "embed_failed"
    EXCEPTION: Final = "exception"
    PDBQT_FAILED: Final = "pdbqt_failed"


@dataclass(frozen=True)
class DroppedCompound:
    """除かれた化合物1件。理由を必ず持つ。"""

    id: str
    smiles: str
    reason: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"id": self.id, "smiles": self.smiles, "reason": self.reason, "detail": self.detail}


@dataclass
class PreparedLigand:
    """3次元座標まで作った化合物。"""

    id: str
    smiles: str
    #: 水素付加・3次元座標生成・MMFF 済みの RDKit の分子
    mol: Any

    @property
    def heavy_atom_count(self) -> int:
        """重原子数。投入件数の調整で化合物の大きさを見るのに使う（PLAN.md 7.2）。"""
        from rdkit import Chem

        return int(Chem.RemoveHs(self.mol).GetNumAtoms())

    @property
    def rotatable_bond_count(self) -> int:
        """回転可能結合の数。同じく化合物の大きさの指標。

        ``Descriptors.NumRotatableBonds`` と同じ値を返す（実測で一致を確認）。
        こちらは型情報が辿れるモジュールなので、抑制コメントを入れずに済む。
        """
        from rdkit.Chem import rdMolDescriptors

        return int(rdMolDescriptors.CalcNumRotatableBonds(self.mol))


@dataclass(frozen=True)
class LigandPreparationResult:
    """前処理の結果。残ったものと、除かれたものを両方返す。"""

    prepared: list[PreparedLigand] = field(default_factory=list)
    dropped: list[DroppedCompound] = field(default_factory=list)

    @property
    def n_dropped(self) -> int:
        return len(self.dropped)

    def dropped_by_reason(self) -> dict[str, int]:
        """理由ごとの件数。ログと `--json` の出力に使う。"""
        counts: dict[str, int] = {}
        for item in self.dropped:
            counts[item.reason] = counts.get(item.reason, 0) + 1
        return counts


def prepare_one(
    compound_id: str,
    smiles: str,
    *,
    allowed_elements: frozenset[str] = ALLOWED_ELEMENTS,
    embed_seed: int | None = None,
) -> PreparedLigand | DroppedCompound:
    """1件を前処理する。成功なら :class:`PreparedLigand`、失敗なら :class:`DroppedCompound`。

    Args:
        compound_id: 化合物の ID。
        smiles: SMILES。
        allowed_elements: 許容する元素。既定は 3.3.4 の9元素。
        embed_seed: 3次元座標生成の乱数シード。``None`` のときは RDKit の既定
            （未シード＝実行ごとに結果が変わりうる）。``--seed`` が指定されたときに
            値を渡す（PLAN.md §4.4 項目9）。ゴールデンテストは必ず値を渡す。
    """
    from rdkit import Chem, rdBase

    # ``AllChem.EmbedMolecule`` と ``AllChem.MMFFOptimizeMolecule`` は、それぞれ
    # ``rdDistGeom`` と ``rdForceFieldHelpers`` の同じ関数オブジェクトである
    # （``is`` で一致することを確認済み）。AllChem はワイルドカード再輸出なので
    # 型情報が辿れない。挙動を変えずに型検査を通すため、元のモジュールから入れる。
    from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

    try:
        # RDKit の C++ 側のログは Python の logging を通らず直接標準エラー出力に書く。
        # 読めない SMILES ごとに4行출力されるので、100万件を流すと使い物にならず、
        # `--json` の実行でも標準エラー出力が汚れる。ここで止めて、理由は
        # 自分で DroppedCompound に残す。
        with rdBase.BlockLogs():
            # 型情報では非 Optional になっているが、読めない SMILES では実際に
            # None が返る（実測で確認）。Any にして None の判定を残す。
            mol: Any = Chem.MolFromSmiles(smiles)
        if mol is None:
            return DroppedCompound(
                id=compound_id,
                smiles=smiles,
                reason=DropReason.UNPARSABLE,
                detail="RDKit が SMILES を解釈できなかった",
            )

        # 元素の判定。3次元座標生成より前に行う（落ちる集合は同じで、無駄な計算が減る）
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            if symbol not in allowed_elements:
                return DroppedCompound(
                    id=compound_id,
                    smiles=smiles,
                    reason=DropReason.DISALLOWED_ELEMENT,
                    detail=f"許容しない元素 {symbol} を含む",
                )

        mol = Chem.AddHs(mol)
        # randomSeed の既定は -1（未シード）。RDKit の既定に合わせる。
        with rdBase.BlockLogs():
            embed_status = rdDistGeom.EmbedMolecule(
                mol, randomSeed=-1 if embed_seed is None else int(embed_seed)
            )
        if embed_status != 0:
            # 座標が無い分子に MMFF をかけると例外になるので、どちらの順でも
            # 落ちる集合は同じ。先に判定して理由を具体的に残す。
            return DroppedCompound(
                id=compound_id,
                smiles=smiles,
                reason=DropReason.EMBED_FAILED,
                detail=f"3次元座標を生成できなかった（EmbedMolecule が {embed_status} を返した）",
            )

        # 戻り値は見ない。最大1反復では未収束（1）が正常であり、
        # 3.3.4 は例外だけを除去の理由にしている（PLAN.md §4.4 項目10）。
        with rdBase.BlockLogs():
            rdForceFieldHelpers.MMFFOptimizeMolecule(mol, maxIters=MMFF_MAX_ITERS)

    except Exception as exc:
        return DroppedCompound(
            id=compound_id,
            smiles=smiles,
            reason=DropReason.EXCEPTION,
            detail=f"{type(exc).__name__}: {exc}",
        )

    return PreparedLigand(id=compound_id, smiles=smiles, mol=mol)


def remove_error_compounds(
    compounds: Sequence[tuple[str, str]],
    *,
    allowed_elements: frozenset[str] = ALLOWED_ELEMENTS,
    embed_seed: int | None = None,
) -> LigandPreparationResult:
    """エラー化合物を除く（PLAN.md 3.3.4）。

    Args:
        compounds: ``(ID, SMILES)`` の並び。**順序を保って返す。**
        allowed_elements: 許容する元素。
        embed_seed: 3次元座標生成の乱数シード。

    Returns:
        残ったものと除かれたものの両方。

    除去件数はログに出す（3.3.3 の「除去件数はログに出す」）。
    除かれた化合物は呼び出し側で未計算集合に戻さず、そのまま捨てる
    （3.3.3 の既存実装と同じ挙動）。
    """
    prepared: list[PreparedLigand] = []
    dropped: list[DroppedCompound] = []

    for compound_id, smiles in compounds:
        outcome = prepare_one(
            compound_id, smiles, allowed_elements=allowed_elements, embed_seed=embed_seed
        )
        if isinstance(outcome, DroppedCompound):
            dropped.append(outcome)
        else:
            prepared.append(outcome)

    result = LigandPreparationResult(prepared=prepared, dropped=dropped)
    if dropped:
        log.info(
            "エラー化合物を %d 件除いた（残り %d 件）: %s",
            result.n_dropped,
            len(prepared),
            result.dropped_by_reason(),
            extra={
                "n_dropped": result.n_dropped,
                "n_remaining": len(prepared),
                "dropped_by_reason": result.dropped_by_reason(),
            },
        )
    return result


@dataclass(frozen=True)
class LigandFiles:
    """化合物ごとのファイルを書いた結果。"""

    #: 化合物 ID から書いたファイルへの対応。**結果を化合物に戻す鍵になる。**
    paths: dict[str, Path] = field(default_factory=dict)
    #: PDBQT 化に失敗した化合物。
    failed: list[DroppedCompound] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.paths)


def to_pdbqt(ligand: PreparedLigand) -> str:
    """前処理済みの化合物を PDBQT の文字列にする（Vina の入力形式）。

    Meeko を**ライブラリとして**使う。``mk_prepare_ligand.py`` を subprocess で
    呼ぶと1件ごとに Python の起動費用（約1秒）がかかるが、ライブラリなら
    **1件 2.8 ms** である（実測）。1化合物1プロセスで大量に流す設計なので、
    この差がそのまま全体の所要時間になる。

    Raises:
        AnkyraError: Meeko が PDBQT を作れなかった場合。理由を添える。
    """
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    from ankyra.errors import AnkyraError, ErrorCode

    setups = MoleculePreparation().prepare(ligand.mol)
    if not setups:
        raise AnkyraError(
            ErrorCode.LIGAND_PREPARATION_FAILED,
            f"Meeko が化合物の準備を返さなかった: {ligand.id}",
            "その化合物を除いて実行すること",
            ligand_id=ligand.id,
        )
    # write_string は (PDBQT文字列, 成否, エラーメッセージ) の3要素を返す（実測）
    written = PDBQTWriterLegacy.write_string(setups[0])
    text, succeeded, message = written[0], written[1], written[2]
    if not succeeded:
        raise AnkyraError(
            ErrorCode.LIGAND_PREPARATION_FAILED,
            f"Meeko が PDBQT を作れなかった: {ligand.id}: {message}",
            "その化合物を除いて実行すること",
            ligand_id=ligand.id,
        )
    return str(text)


def safe_filename(compound_id: str) -> str:
    """化合物 ID をファイル名に使える形にする。

    ID はドッキング結果を化合物に対応付ける鍵なので、**潰してはいけない。**
    記号を ``_`` に置き換えるだけだと ``a/b`` と ``a_b`` が衝突するので、
    置き換えが起きた場合は元の ID のハッシュを短く付けて区別する。
    """
    safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in compound_id)
    safe = safe.strip("._") or "ligand"
    if safe != compound_id:
        digest = hashlib.sha256(compound_id.encode("utf-8")).hexdigest()[:8]
        safe = f"{safe}-{digest}"
    return safe


def write_pdbqt_files(ligands: Iterable[PreparedLigand], outdir: str | Path) -> LigandFiles:
    """化合物ごとに1つの PDBQT を書く（Vina は1化合物1ファイルで受け取る）。

    PDBQT 化に失敗した化合物は記録して**続行する**。1件の失敗で全体を止めない
    （PLAN.md 6.2 の終了コード3の考え方）。
    """
    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    failed: list[DroppedCompound] = []
    for ligand in ligands:
        target = directory / f"{safe_filename(ligand.id)}.pdbqt"
        try:
            text = to_pdbqt(ligand)
        except Exception as exc:
            failed.append(
                DroppedCompound(
                    id=ligand.id,
                    smiles=ligand.smiles,
                    reason=DropReason.PDBQT_FAILED,
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        with atomic_write(target, newline="\n") as handle:
            handle.write(text)
        paths[ligand.id] = target

    if failed:
        log.warning(
            "PDBQT 化に失敗した化合物が %d 件あった（成功 %d 件）",
            len(failed),
            len(paths),
            extra={"n_failed": len(failed), "n_written": len(paths)},
        )
    return LigandFiles(paths=paths, failed=failed)


def write_sdf_files(ligands: Iterable[PreparedLigand], outdir: str | Path) -> LigandFiles:
    """化合物ごとに1つの SDF を書く（Uni-Dock2 の ``-lb`` 用）。

    Uni-Dock2 の ``ligand_batch`` は「1行1 SDF パス」のテキストなので、
    **化合物ごとにファイルを分けると、刻む単位がそのままファイルの並びになる。**
    出力 SDF は ``source_sdf_file_name`` に入力ファイルのパスを書き返すので、
    結果を化合物に戻す対応付けも一意に決まる（docs/engines.md §2.10）。
    """
    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    failed: list[DroppedCompound] = []
    for ligand in ligands:
        target = directory / f"{safe_filename(ligand.id)}.sdf"
        try:
            write_sdf(str(target), [ligand])
        except Exception as exc:
            failed.append(
                DroppedCompound(
                    id=ligand.id,
                    smiles=ligand.smiles,
                    reason=DropReason.PDBQT_FAILED,
                    detail=f"SDF を書けなかった: {type(exc).__name__}: {exc}",
                )
            )
            continue
        paths[ligand.id] = target
    if failed:
        log.warning(
            "SDF を書けなかった化合物が %d 件あった（成功 %d 件）",
            len(failed),
            len(paths),
            extra={"n_failed": len(failed), "n_written": len(paths)},
        )
    return LigandFiles(paths=paths, failed=failed)


def write_sdf(path: str, ligands: Iterable[PreparedLigand]) -> int:
    """前処理済みの化合物を1つの SDF に書く（Uni-Dock2 の入力形式）。

    分子の名前に ID を入れる。Uni-Dock2 の出力は ``source_mol_idx`` で入力内の
    添字を返すので（docs/engines.md §2.10）、**書いた順序が結果の対応付けに効く。**

    Returns:
        書いた分子の数。
    """
    from rdkit import Chem

    from ankyra.io.atomic import atomic_write

    count = 0
    with atomic_write(path, newline="\n") as handle:
        writer = Chem.SDWriter(handle)
        try:
            for ligand in ligands:
                ligand.mol.SetProp("_Name", ligand.id)
                writer.write(ligand.mol)
                count += 1
        finally:
            writer.flush()
            # SDWriter.close() は handle も閉じるので呼ばない。
            # atomic_write が fsync と差し替えを行う。
    return count


__all__ = [
    "ALLOWED_ELEMENTS",
    "MMFF_MAX_ITERS",
    "DropReason",
    "DroppedCompound",
    "LigandFiles",
    "LigandPreparationResult",
    "PreparedLigand",
    "prepare_one",
    "remove_error_compounds",
    "safe_filename",
    "to_pdbqt",
    "write_pdbqt_files",
    "write_sdf",
    "write_sdf_files",
]
