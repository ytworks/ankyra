"""テンプレートドッキングの前検査の単体テスト（段階6）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ankyra.errors import ErrorCode, InputError
from ankyra.io.box import Box, read_box_file
from ankyra.prep.ligand import remove_error_compounds
from ankyra.prep.template import (
    MIN_CORE_ATOMS_FLOOR,
    MIN_CORE_ATOMS_FRACTION,
    REASON_NO_COMMON_CORE,
    common_core_size,
    default_min_core_atoms,
    filter_by_common_core,
    load_core_atom_mapping,
    load_reference,
)

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = FIXTURES / "reference.sdf"
BOX = read_box_file(FIXTURES / "box.csv")

#: ビオチン（参照化合物）の類縁体。共通骨格を持つ。
ANALOGUES = [
    ("ANA-1", "CCCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12"),
    ("ANA-2", "O=C(O)CCCCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12"),
    ("ANA-3", "O=C(OC)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12"),
]

#: 無関係な医薬品。共通骨格を持たない。
UNRELATED = [
    ("OFF-1", "CC(=O)Oc1ccccc1C(=O)O"),
    ("OFF-2", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
    ("OFF-3", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"),
]


# --------------------------------------------------------------------------
# 参照化合物の検証
# --------------------------------------------------------------------------
def test_reference_fixture_is_the_crystal_pose() -> None:
    """試験データの参照化合物は 1STP の結晶構造中のビオチンである。

    SMILES から生成した構造では結合部位に無いので、テンプレートドッキングの
    参照として使えない（重ね合わせる位置が結合部位の外になる）。
    """
    reference = load_reference(REFERENCE, box=BOX)
    assert reference.n_heavy_atoms == 16
    assert BOX.contains(reference.centroid), "参照化合物はボックス内にある"


def test_reference_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError) as caught:
        load_reference(tmp_path / "absent.sdf")
    assert caught.value.code == ErrorCode.INPUT_NOT_FOUND


def test_reference_must_hold_exactly_one_molecule(tmp_path: Path) -> None:
    """重ね合わせる相手が一意に決まらないので、2分子は拒否する。"""
    path = tmp_path / "two.sdf"
    text = REFERENCE.read_text(encoding="utf-8")
    path.write_text(text + text, encoding="utf-8")
    with pytest.raises(InputError) as caught:
        load_reference(path)
    assert caught.value.code == ErrorCode.INVALID_REFERENCE_SDF
    assert "2 個" in caught.value.message


@pytest.mark.parametrize("broken_first", [True, False])
def test_reference_rejects_broken_record_next_to_valid_one(
    tmp_path: Path, broken_first: bool
) -> None:
    path = tmp_path / "mixed.sdf"
    valid = REFERENCE.read_bytes()
    broken = b"broken\n$$$$\n"
    path.write_bytes(broken + valid if broken_first else valid + broken)
    with pytest.raises(InputError) as caught:
        load_reference(path)
    assert caught.value.code == ErrorCode.INVALID_REFERENCE_SDF


def test_reference_accepts_planar_3d_aromatic_ring(tmp_path: Path) -> None:
    """結合部位の平面分子は Z が全て 0 でも 3D のポーズになり得る。"""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    mol = Chem.MolFromSmiles("c1ccccc1")
    rdDepictor.Compute2DCoords(mol)
    mol.GetConformer().Set3D(True)
    path = tmp_path / "planar.sdf"
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    reference = load_reference(path)
    assert reference.n_heavy_atoms == 6
    assert (reference.mol.GetConformer().GetPositions()[:, 2] == 0).all()


def test_reference_rejects_rotated_2d_ring(tmp_path: Path) -> None:
    """2D の図を XZ 平面に回転すると、RDKit は読み込み時に 3D と再判定する。"""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    mol = Chem.MolFromSmiles("c1ccccc1")
    rdDepictor.Compute2DCoords(mol)
    conformer = mol.GetConformer()
    for index, (x, y, _) in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(index, (x, 0.0, y))
    conformer.Set3D(False)
    path = tmp_path / "rotated.sdf"
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    assert path.read_bytes().splitlines()[1][20:22] == b"2D"
    assert (conformer.GetPositions()[:, 2] != 0).any()
    with pytest.raises(InputError) as caught:
        load_reference(path)
    assert caught.value.code == ErrorCode.INVALID_REFERENCE_SDF
    assert "2D" in caught.value.message


def test_reference_outside_the_box_is_rejected() -> None:
    """ボックスの外にある参照化合物は実行前にエラーにする。"""
    far = Box(center=(999.0, 999.0, 999.0), size=(10.0, 10.0, 10.0))
    with pytest.raises(InputError) as caught:
        load_reference(REFERENCE, box=far)
    assert caught.value.code == ErrorCode.INVALID_REFERENCE_SDF
    assert "ボックスの外" in caught.value.message
    assert "座標系" in caught.value.hint


def test_reference_without_3d_coordinates(tmp_path: Path) -> None:
    """3次元座標が無いと重ね合わせる位置が決まらない。"""
    from rdkit import Chem

    path = tmp_path / "flat.sdf"
    mol = Chem.MolFromSmiles("CCO")
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    with pytest.raises(InputError) as caught:
        load_reference(path)
    assert caught.value.code == ErrorCode.INVALID_REFERENCE_SDF


def test_reference_unreadable(tmp_path: Path) -> None:
    path = tmp_path / "broken.sdf"
    path.write_text("これは SDF ではない\n", encoding="utf-8")
    with pytest.raises(InputError):
        load_reference(path)


# --------------------------------------------------------------------------
# 共通骨格の下限
# --------------------------------------------------------------------------
def test_threshold_scales_with_the_reference() -> None:
    """固定の絶対値にしない。

    参照化合物が小さいと達成不可能な値になり、大きいと偶然の一致を通す。
    """
    reference = load_reference(REFERENCE)
    assert default_min_core_atoms(reference) == 8, "16原子の半分"
    assert MIN_CORE_ATOMS_FRACTION == 0.5
    assert MIN_CORE_ATOMS_FLOOR == 6


def test_threshold_has_a_floor(tmp_path: Path) -> None:
    """参照化合物が極端に小さくても、下限は守る。"""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    path = tmp_path / "small.sdf"
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=1) == 0
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    reference = load_reference(path)
    assert reference.n_heavy_atoms == 3
    assert default_min_core_atoms(reference) == MIN_CORE_ATOMS_FLOOR


# --------------------------------------------------------------------------
# 共通骨格の大きさ
# --------------------------------------------------------------------------
def test_analogues_share_a_large_core() -> None:
    reference = load_reference(REFERENCE)
    prepared = remove_error_compounds(ANALOGUES, embed_seed=1)
    for ligand in prepared.prepared:
        size = common_core_size(reference.mol, ligand.mol)
        assert size >= 8, f"{ligand.id} の共通骨格が {size} 原子しかない"


def test_unrelated_compounds_share_a_small_core() -> None:
    reference = load_reference(REFERENCE)
    prepared = remove_error_compounds(UNRELATED, embed_seed=1)
    for ligand in prepared.prepared:
        size = common_core_size(reference.mol, ligand.mol)
        assert size <= 7, f"{ligand.id} の共通骨格が {size} 原子もある"


def test_identical_molecule_matches_entirely() -> None:
    reference = load_reference(REFERENCE)
    assert common_core_size(reference.mol, reference.mol) == reference.n_heavy_atoms


# --------------------------------------------------------------------------
# 絞り込み
# --------------------------------------------------------------------------
def test_filter_keeps_analogues_and_drops_the_rest() -> None:
    """**黙って変な結果を返させない**（PLAN.md 7.2）。"""
    reference = load_reference(REFERENCE)
    prepared = remove_error_compounds([*ANALOGUES, *UNRELATED], embed_seed=1)
    kept, dropped = filter_by_common_core(reference, prepared.prepared)

    assert {lig.id for lig in kept} == {cid for cid, _ in ANALOGUES}
    assert {item.id for item in dropped} == {cid for cid, _ in UNRELATED}
    for item in dropped:
        assert item.reason == REASON_NO_COMMON_CORE
        assert "並進も回転もしない" in item.detail, "なぜ落としたのかを説明する"


def test_filter_honours_an_explicit_threshold() -> None:
    reference = load_reference(REFERENCE)
    prepared = remove_error_compounds(UNRELATED, embed_seed=1)
    # 下限を 3 まで下げれば、偶然の一致でも通ってしまう
    kept, dropped = filter_by_common_core(reference, prepared.prepared, min_core_atoms=3)
    assert len(kept) == len(prepared.prepared)
    assert dropped == []


def test_filter_on_empty_input() -> None:
    reference = load_reference(REFERENCE)
    assert filter_by_common_core(reference, []) == ([], [])


# --------------------------------------------------------------------------
# 原子対応の JSON
# --------------------------------------------------------------------------
def test_load_core_atom_mapping(tmp_path: Path) -> None:
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps([{"0": 1, "2": 3}, {"1": 4}]), encoding="utf-8")
    assert load_core_atom_mapping(path) == [{"0": 1, "2": 3}, {"1": 4}]


def test_core_atom_mapping_accepts_a_list_or_an_id_keyed_dict(tmp_path: Path) -> None:
    """一覧と ``{"化合物ID": {...}}`` の辞書を受け付ける。

    当初は辞書を拒否していた（上流に辞書を渡すと無言で無視されるため）。
    いまは**読み込んだ時点で化合物 ID に結び付ける**ので、ID で書いた辞書が
    むしろ曖昧でない形である（一覧は行の順に対応させる）。
    上流にそのまま渡すことはしないので、拒否する理由が無くなった。
    """
    as_list = tmp_path / "list.json"
    as_list.write_text(json.dumps([{"core": "a"}]), encoding="utf-8")
    assert load_core_atom_mapping(as_list) == [{"core": "a"}]

    as_dict = tmp_path / "dict.json"
    as_dict.write_text(json.dumps({"CMP-1": {"core": "a"}}), encoding="utf-8")
    assert load_core_atom_mapping(as_dict) == {"CMP-1": {"core": "a"}}


def test_core_atom_mapping_rejects_other_shapes(tmp_path: Path) -> None:
    """一覧でも辞書でもない内容は拒否する。"""
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps("これは文字列"), encoding="utf-8")
    with pytest.raises(InputError) as caught:
        load_core_atom_mapping(path)
    assert caught.value.code == ErrorCode.INVALID_CONFIG_FILE


def test_core_atom_mapping_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError) as caught:
        load_core_atom_mapping(tmp_path / "absent.json")
    assert caught.value.code == ErrorCode.INPUT_NOT_FOUND


def test_core_atom_mapping_broken_json(tmp_path: Path) -> None:
    path = tmp_path / "mapping.json"
    path.write_text("[これは JSON ではない", encoding="utf-8")
    with pytest.raises(InputError):
        load_core_atom_mapping(path)


# --------------------------------------------------------------------------
# コマンドとしての動作
# --------------------------------------------------------------------------
def test_template_sdf_is_validated_before_running(tmp_path: Path) -> None:
    """参照化合物の問題は、エンジンを呼ぶ前にエラーにする。"""
    import io

    from ankyra.cli import main
    from ankyra.errors import ExitCode

    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\nA,CCO\n", encoding="utf-8")
    two = tmp_path / "two.sdf"
    text = REFERENCE.read_text(encoding="utf-8")
    two.write_text(text + text, encoding="utf-8")

    out = io.StringIO()
    code = main(
        [
            "dock",
            "--engine",
            "unidock2",
            "--pdb",
            str(FIXTURES / "receptor.pdb"),
            "--libpath",
            str(library),
            "--boxfile",
            str(FIXTURES / "box.csv"),
            "--template-sdf",
            str(two),
            "--resultpath",
            str(tmp_path / "out"),
            "--json",
        ],
        stdout=out,
    )
    # 参照化合物が不正なので、GPU も unidock2 も無くてもここで止まる
    assert code == ExitCode.USAGE
    assert out.getvalue() == ""


def test_dry_run_reports_template_docking(tmp_path: Path) -> None:
    import io

    from ankyra.cli import main

    library = tmp_path / "lib.csv"
    library.write_text("ID,SMILES\nA,CCO\n", encoding="utf-8")
    out = io.StringIO()
    code = main(
        [
            "dock",
            "--engine",
            "unidock2",
            "--pdb",
            str(FIXTURES / "receptor.pdb"),
            "--libpath",
            str(library),
            "--boxfile",
            str(FIXTURES / "box.csv"),
            "--template-sdf",
            str(REFERENCE),
            "--dry-run",
            "--json",
        ],
        stdout=out,
    )
    assert code == 0
    payload = json.loads(out.getvalue())
    assert payload["settings"]["template_sdf"] == str(REFERENCE)
    assert payload["settings"]["min_core_atoms"] == 8
    assert payload["planned_commands"][0][:2] == ["unidock2", "docking"]
