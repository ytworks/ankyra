"""エラー化合物の除去（PLAN.md 3.3.4）の単体テスト。

判定ロジックを変えないことを固定する。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from ankyra.prep.ligand import (
    ALLOWED_ELEMENTS,
    MMFF_MAX_ITERS,
    DroppedCompound,
    DropReason,
    PreparedLigand,
    prepare_one,
    remove_error_compounds,
    write_sdf,
)

pytest.importorskip("rdkit", reason="RDKit が無い環境では飛ばす")


def test_allowed_elements_are_exactly_the_nine() -> None:
    """3.3.4 の9元素。増やしても減らしてもいけない。"""
    assert {"C", "H", "O", "N", "F", "P", "S", "Cl", "Br"} == ALLOWED_ELEMENTS


def test_mmff_iteration_cap_is_one() -> None:
    assert MMFF_MAX_ITERS == 1


# --------------------------------------------------------------------------
# 通る化合物
# --------------------------------------------------------------------------
def test_simple_molecule_is_prepared() -> None:
    outcome = prepare_one("C1", "CCO", embed_seed=42)
    assert isinstance(outcome, PreparedLigand)
    assert outcome.id == "C1"
    assert outcome.mol.GetNumConformers() == 1, "3次元座標が付いている"
    symbols = {atom.GetSymbol() for atom in outcome.mol.GetAtoms()}
    assert "H" in symbols, "水素が付加されている"


@pytest.mark.parametrize(
    "smiles",
    [
        "CCO",  # C H O
        "c1ccccc1N",  # N
        "CF",  # F
        "CP(C)C",  # P
        "CSC",  # S
        "CCl",  # Cl
        "CBr",  # Br
    ],
)
def test_each_allowed_element_passes(smiles: str) -> None:
    outcome = prepare_one("X", smiles, embed_seed=7)
    assert isinstance(outcome, PreparedLigand), f"{smiles} が落ちた"


def test_heavy_atom_and_rotatable_bond_counts() -> None:
    """投入件数の調整で化合物の大きさを見るのに使う（PLAN.md 7.2）。"""
    outcome = prepare_one("C1", "CCCCCCO", embed_seed=1)
    assert isinstance(outcome, PreparedLigand)
    assert outcome.heavy_atom_count == 7, "水素を除いた原子数"
    assert outcome.rotatable_bond_count >= 3


# --------------------------------------------------------------------------
# 落ちる化合物
# --------------------------------------------------------------------------
def test_unparsable_smiles_is_dropped() -> None:
    outcome = prepare_one("C1", "not-a-smiles((((", embed_seed=1)
    assert isinstance(outcome, DroppedCompound)
    assert outcome.reason == DropReason.UNPARSABLE
    assert outcome.detail


@pytest.mark.parametrize(
    ("smiles", "element"),
    [
        ("CI", "I"),  # ヨウ素は医薬品に多いが 3.3.4 の9元素に入っていない
        ("B(C)(C)C", "B"),
        ("C[Si](C)(C)C", "Si"),
        ("C[Se]C", "Se"),
        ("[Na+].[Cl-]", "Na"),
    ],
)
def test_disallowed_element_is_dropped(smiles: str, element: str) -> None:
    outcome = prepare_one("C1", smiles, embed_seed=1)
    assert isinstance(outcome, DroppedCompound)
    assert outcome.reason == DropReason.DISALLOWED_ELEMENT
    assert element in outcome.detail


def test_iodine_is_not_allowed() -> None:
    """よくある見落とし。ヨウ素を許容元素に足してはいけない（3.3.4 は9元素だけ）。"""
    assert "I" not in ALLOWED_ELEMENTS
    outcome = prepare_one("C1", "Ic1ccccc1", embed_seed=1)
    assert isinstance(outcome, DroppedCompound)


def test_custom_allowed_elements() -> None:
    """許容元素は差し替えられる（既定は変えない）。"""
    outcome = prepare_one(
        "C1", "CI", allowed_elements=frozenset(ALLOWED_ELEMENTS | {"I"}), embed_seed=1
    )
    assert isinstance(outcome, PreparedLigand)


# --------------------------------------------------------------------------
# 一括処理
# --------------------------------------------------------------------------
def test_order_is_preserved_and_dropped_are_reported() -> None:
    compounds = [
        ("A", "CCO"),
        ("B", "CI"),  # 許容外の元素
        ("C", "c1ccccc1"),
        ("D", "@@@broken"),  # 読めない
        ("E", "CCC"),
    ]
    result = remove_error_compounds(compounds, embed_seed=3)
    assert [lig.id for lig in result.prepared] == ["A", "C", "E"], "順序を保つ"
    assert [d.id for d in result.dropped] == ["B", "D"]
    assert result.n_dropped == 2
    assert result.dropped_by_reason() == {
        DropReason.DISALLOWED_ELEMENT: 1,
        DropReason.UNPARSABLE: 1,
    }


def test_dropped_count_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """3.3.3 は「除去件数はログに出す」と要求している。"""
    with caplog.at_level(logging.INFO, logger="ankyra.prep.ligand"):
        remove_error_compounds([("A", "CCO"), ("B", "CI")], embed_seed=3)
    assert any("1 件除いた" in record.getMessage() for record in caplog.records)
    record = next(r for r in caplog.records if hasattr(r, "n_dropped"))
    assert record.__dict__["n_dropped"] == 1
    assert record.__dict__["n_remaining"] == 1


def test_empty_input() -> None:
    result = remove_error_compounds([])
    assert result.prepared == []
    assert result.dropped == []
    assert result.n_dropped == 0


def test_all_dropped() -> None:
    result = remove_error_compounds([("A", "CI"), ("B", "broken(((")], embed_seed=1)
    assert result.prepared == []
    assert result.n_dropped == 2


# --------------------------------------------------------------------------
# 決定性
# --------------------------------------------------------------------------
def test_embed_seed_makes_coordinates_reproducible() -> None:
    """--seed を指定したときに結果が再現すること（PLAN.md §4.4 項目9）。"""
    first = prepare_one("C1", "CCCCCCCO", embed_seed=1234)
    second = prepare_one("C1", "CCCCCCCO", embed_seed=1234)
    assert isinstance(first, PreparedLigand)
    assert isinstance(second, PreparedLigand)
    a = first.mol.GetConformer().GetPositions()
    b = second.mol.GetConformer().GetPositions()
    assert (a == b).all(), "同じシードなら座標が完全に一致する"


def test_different_seeds_give_different_coordinates() -> None:
    first = prepare_one("C1", "CCCCCCCO", embed_seed=1)
    second = prepare_one("C1", "CCCCCCCO", embed_seed=999)
    assert isinstance(first, PreparedLigand)
    assert isinstance(second, PreparedLigand)
    a = first.mol.GetConformer().GetPositions()
    b = second.mol.GetConformer().GetPositions()
    assert not (a == b).all(), "シードが違えば座標も違う（シードが効いている証拠）"


# --------------------------------------------------------------------------
# SDF の書き出し
# --------------------------------------------------------------------------
def test_write_sdf(tmp_path: Path) -> None:
    result = remove_error_compounds([("A", "CCO"), ("B", "c1ccccc1")], embed_seed=5)
    path = tmp_path / "ligands.sdf"
    count = write_sdf(str(path), result.prepared)

    assert count == 2
    text = path.read_text(encoding="utf-8")
    assert text.count("$$$$") == 2, "分子ごとに区切りが入っている"
    # 名前に ID が入り、書いた順序が保たれている（出力の対応付けに効く）
    assert text.index("A") < text.index("B")
    first_line = text.splitlines()[0]
    assert first_line == "A"


def test_write_sdf_is_atomic(tmp_path: Path) -> None:
    path = tmp_path / "ligands.sdf"
    write_sdf(str(path), [])
    assert [p.name for p in tmp_path.iterdir()] == ["ligands.sdf"], "一時ファイルを残さない"


def test_write_sdf_files_reports_sdf_failure_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ankyra.prep.ligand as ligand_module

    result = remove_error_compounds([("A", "CCO"), ("B", "CC"), ("C", "CCC")], embed_seed=5)
    original = ligand_module.sdf_record

    def flaky(ligand: PreparedLigand) -> str:
        if ligand.id == "B":
            raise RuntimeError("SDF 変換失敗")
        return original(ligand)

    monkeypatch.setattr(ligand_module, "sdf_record", flaky)
    files = ligand_module.write_sdf_files(result.prepared, tmp_path)
    assert list(files.paths) == ["A", "C"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["A.sdf", "C.sdf"]
    assert [failure.id for failure in files.failed] == ["B"]
    assert files.failed[0].reason == DropReason.SDF_FAILED == "sdf_failed"
    assert "SDF 変換失敗" in files.failed[0].detail


def test_rdkit_does_not_flood_stderr(capfd: pytest.CaptureFixture[str]) -> None:
    """RDKit の C++ 側のログを止めていること。

    RDKit は読めない SMILES 1件ごとに4行を、Python の logging を通さず直接
    標準エラー出力（ファイル記述子2）に書く。100万件を流すと出力が溢れ、
    `--json` の実行でも標準エラー出力が汚れる。
    ファイル記述子ごと捕まえる capfd で確かめる（capsys では捕まらない）。
    """
    capfd.readouterr()  # ここまでの出力を捨てる
    result = remove_error_compounds(
        [("A", "broken(((("), ("B", "also]]]bad"), ("C", "CCO")], embed_seed=1
    )
    captured = capfd.readouterr()
    assert result.n_dropped == 2
    assert "SMILES Parse Error" not in captured.err
    assert captured.err == "", f"標準エラー出力に漏れている: {captured.err!r}"
    assert captured.out == ""


# --------------------------------------------------------------------------
# PDBQT 化（Vina の入力形式）
# --------------------------------------------------------------------------
def test_to_pdbqt() -> None:
    from ankyra.prep.ligand import to_pdbqt

    lig = prepare_one("CMP-004", "O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12", embed_seed=42)
    assert isinstance(lig, PreparedLigand)
    text = to_pdbqt(lig)
    lines = text.splitlines()
    assert any(line.startswith("ROOT") for line in lines)
    assert any(line.startswith("TORSDOF") for line in lines)
    assert any(line.startswith("ATOM") for line in lines)


@pytest.mark.parametrize(
    ("compound_id", "expected_prefix"),
    [
        ("CMP-001", "CMP-001"),
        ("plain_id.1", "plain_id.1"),
        ("with/slash", "with_slash-"),
        ("with space", "with_space-"),
        ("..", "ligand-"),
    ],
)
def test_safe_filename(compound_id: str, expected_prefix: str) -> None:
    from ankyra.prep.ligand import safe_filename

    name = safe_filename(compound_id)
    assert name.startswith(expected_prefix)
    assert "/" not in name and " " not in name


def test_safe_filename_avoids_collisions() -> None:
    """ID は結果を化合物に対応付ける鍵なので、別の ID が同じ名前になってはいけない。"""
    from ankyra.prep.ligand import safe_filename

    assert safe_filename("a/b") != safe_filename("a_b")
    assert safe_filename("a b") != safe_filename("a-b")


def test_write_pdbqt_files(tmp_path: Path) -> None:
    from ankyra.prep.ligand import write_pdbqt_files

    result = remove_error_compounds(
        [("CMP-001", "CCO"), ("CMP-002", "c1ccccc1"), ("CMP-003", "CCCCO")], embed_seed=5
    )
    files = write_pdbqt_files(result.prepared, tmp_path / "pdbqt")

    assert len(files) == 3
    assert files.failed == []
    assert set(files.paths) == {"CMP-001", "CMP-002", "CMP-003"}
    for compound_id, path in files.paths.items():
        assert path.is_file(), compound_id
        assert path.read_text(encoding="utf-8").count("ROOT") >= 1


def test_write_pdbqt_files_records_failures_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1件の失敗で全体を止めない（終了コード3の考え方）。"""
    import ankyra.prep.ligand as ligand_module

    result = remove_error_compounds([("A", "CCO"), ("B", "c1ccccc1"), ("C", "CCCCO")], embed_seed=5)
    original = ligand_module.to_pdbqt

    def flaky(ligand: PreparedLigand) -> str:
        if ligand.id == "B":
            raise RuntimeError("わざと失敗させる")
        return original(ligand)

    monkeypatch.setattr(ligand_module, "to_pdbqt", flaky)
    files = ligand_module.write_pdbqt_files(result.prepared, tmp_path / "pdbqt")

    assert set(files.paths) == {"A", "C"}, "失敗した1件以外は書かれている"
    assert [f.id for f in files.failed] == ["B"]
    assert files.failed[0].reason == "pdbqt_failed"
    assert "わざと失敗させる" in files.failed[0].detail


def test_write_pdbqt_files_leaves_no_temp_files(tmp_path: Path) -> None:
    from ankyra.prep.ligand import write_pdbqt_files

    result = remove_error_compounds([("A", "CCO")], embed_seed=5)
    outdir = tmp_path / "pdbqt"
    write_pdbqt_files(result.prepared, outdir)
    assert sorted(p.name for p in outdir.iterdir()) == ["A.pdbqt"]
