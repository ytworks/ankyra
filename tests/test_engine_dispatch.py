"""GPU の割り当て・バッチ分割・ポーズ保存の検査（レビュー [11][12][13][14][16]）。

実機の GPU を要らない形で固定する。どれも「計算は走るが、結果の結び付きが
間違っている」類の不具合で、走らせただけでは気づけない。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ankyra.engines.base import DockOutcome
from ankyra.engines.commands import check_template_engine
from ankyra.engines.unidock2 import UniDock2Settings, build_config
from ankyra.errors import ExitCode, UsageError
from ankyra.parallel.gpu import BatchTuner, discover_gpus, run_batches, visible_device_mask


# --------------------------------------------------------------------------
# [14] 親の CUDA_VISIBLE_DEVICES の範囲を越えない
# --------------------------------------------------------------------------
def test_mask_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert visible_device_mask() == [2]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", " 1, 3 ")
    assert visible_device_mask() == [1, 3]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert visible_device_mask() == [], "空は「1枚も使わせない」の意味"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert visible_device_mask() is None, "未設定は制限なし"


def test_uuid_mask_does_not_filter_by_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """UUID 指定は番号に落とせないので、番号での絞り込みはしない。"""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abcdef12")
    assert visible_device_mask() is None


def fake_nvidia_smi(monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    """``nvidia-smi`` の出力を差し替える。**`CUDA_VISIBLE_DEVICES` を見ない**本物の挙動。"""
    import subprocess

    import ankyra.parallel.gpu as gpu_module

    lines = "\n".join(f"{index}, FakeGPU, 81920" for index in range(count))
    monkeypatch.setattr(gpu_module.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def fake_run(*_: Any, **__: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=lines + "\n", stderr="")

    monkeypatch.setattr(gpu_module.subprocess, "run", fake_run)


def test_discovery_is_limited_to_the_allowed_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """**許可された GPU の外に計算を投げない。**

    `nvidia-smi` は `CUDA_VISIBLE_DEVICES` を見ないので、絞らないと
    共有機で1枚だけ割り当てられていても全枚数を選んでしまう。
    実際にこの不具合を踏み、`CUDA_VISIBLE_DEVICES=6,7` で始めた測定が
    物理 GPU 0番・1番に投げられていた。
    """
    fake_nvidia_smi(monkeypatch, count=3)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert [gpu.index for gpu in discover_gpus()] == [0, 1, 2]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert [gpu.index for gpu in discover_gpus()] == [2]

    from ankyra.parallel.gpu import resolve_gpus

    assert resolve_gpus(None) == [2], "--gpus all が許可された1枚だけを選ぶ"
    assert resolve_gpus("all") == [2]


def test_no_gpu_when_the_mask_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """`CUDA_VISIBLE_DEVICES=` のときは GPU 無しとして扱う。"""
    fake_nvidia_smi(monkeypatch, count=3)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert discover_gpus() == []


# --------------------------------------------------------------------------
# [12] 原子対応がバッチをまたいでずれない
# --------------------------------------------------------------------------
def config_for(ids: list[str], mapping: dict[str, Any] | None, tmp_path: Path) -> Any:
    settings = UniDock2Settings(
        template_docking=True,
        reference_sdf=str(tmp_path / "ref.sdf"),
        core_atom_mapping=mapping,
    )
    return build_config(
        receptor=tmp_path / "r.dms",
        ligand_batch=tmp_path / "batch.txt",
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
        output_sdf=tmp_path / "out.sdf",
        temp_dir=tmp_path / "tmp",
        settings=settings,
        compound_ids=ids,
    )


def test_core_mapping_follows_the_compounds_in_the_batch(tmp_path: Path) -> None:
    """**バッチに渡す化合物の順で原子対応を組み立てる。**

    上流は `core_atom_mapping_dict_list` を並び順で対応付けるので、一覧を
    そのまま全バッチに渡すと、`--batch-size 1` の2つ目のバッチ（化合物B）にも
    `[Aの対応, Bの対応]` が渡り、先頭のBにA用の対応が当たっていた。
    """
    mapping = {"A": {"core": "a"}, "B": {"core": "b"}}

    only_a = config_for(["A"], mapping, tmp_path)
    assert only_a["Preprocessing"]["core_atom_mapping_dict_list"] == [{"core": "a"}]

    only_b = config_for(["B"], mapping, tmp_path)
    assert only_b["Preprocessing"]["core_atom_mapping_dict_list"] == [{"core": "b"}], (
        "Bだけのバッチに A の対応が渡っている"
    )

    both = config_for(["B", "A"], mapping, tmp_path)
    assert both["Preprocessing"]["core_atom_mapping_dict_list"] == [{"core": "b"}, {"core": "a"}], (
        "渡す順に合っていない"
    )


def test_compounds_without_a_mapping_are_left_to_the_engine(tmp_path: Path) -> None:
    """対応の無い化合物はその位置を `None` にして上流の自動計算に任せる。"""
    mapping = {"B": {"core": "b"}}
    config = config_for(["A", "B", "C"], mapping, tmp_path)
    assert config["Preprocessing"]["core_atom_mapping_dict_list"] == [None, {"core": "b"}]


def test_mapping_is_resolved_against_compound_ids(tmp_path: Path) -> None:
    """読み込んだ時点で ID に結び付ける（一覧でも辞書でも）。"""
    from ankyra.prep.template import resolve_core_atom_mapping

    as_list = resolve_core_atom_mapping([{"core": "a"}, {"core": "b"}], ["A", "B", "C"])
    assert as_list == {"A": {"core": "a"}, "B": {"core": "b"}}

    as_dict = resolve_core_atom_mapping({"C": {"core": "c"}}, ["A", "B", "C"])
    assert as_dict == {"C": {"core": "c"}}

    from ankyra.errors import InputError

    with pytest.raises(InputError):
        resolve_core_atom_mapping({"Z": {}}, ["A", "B"])
    with pytest.raises(InputError):
        resolve_core_atom_mapping([{}, {}, {}], ["A"])


# --------------------------------------------------------------------------
# [13] ポーズが掃除で消えない / [16] 投入件数が次のバッチに効く
# --------------------------------------------------------------------------
def make_compounds(count: int, tmp_path: Path) -> list[tuple[str, Path]]:
    ligands = tmp_path / "ligands"
    ligands.mkdir(exist_ok=True)
    compounds = []
    for index in range(count):
        path = ligands / f"c{index}.sdf"
        path.write_text(f"ligand {index}\n", encoding="utf-8")
        compounds.append((f"C{index:03d}", path))
    return compounds


def test_poses_survive_the_cleanup(tmp_path: Path) -> None:
    """**ワーカが作ったポーズが、呼び出し側がコピーする前に消えない。**

    以前はワーカの作業ディレクトリに置いたままで、実行の最後の掃除で
    消えていた（16件で確認した時点で残り0件）。
    """
    workdir = tmp_path / "work"
    workdir.mkdir()
    compounds = make_compounds(16, tmp_path)

    def dock(batch: list[tuple[str, Path]], where: Path, gpu: int) -> list[DockOutcome]:
        where.mkdir(parents=True, exist_ok=True)
        outcomes = []
        for compound_id, _ in batch:
            pose = where / f"{compound_id}_pose.sdf"
            pose.write_text(f"pose of {compound_id}\n", encoding="utf-8")
            outcomes.append(DockOutcome(compound_id=compound_id, score=-5.0, pose_path=str(pose)))
        return outcomes

    outcomes = run_batches(
        compounds,
        dock=dock,
        workdir=workdir,
        gpus=[0],
        batch_size=4,
        tuner=BatchTuner(initial=4, cache_path=tmp_path / "tune.json"),
    )
    assert len(outcomes) == 16
    missing = [
        o.compound_id for o in outcomes if o.pose_path is None or not Path(o.pose_path).is_file()
    ]
    assert not missing, f"ポーズが残っていない: {missing}"
    # 中身がその化合物のものであること（別の化合物のファイルで上書きされていない）
    for outcome in outcomes:
        assert outcome.pose_path is not None
        assert outcome.compound_id in Path(outcome.pose_path).read_text(encoding="utf-8")


def test_batch_size_growth_applies_within_the_same_run(tmp_path: Path) -> None:
    """**自動調整した投入件数が同じ実行の次のバッチに効く。**

    以前はワーカを起動する前に全件を初期サイズでキューへ積んでいたので、
    チューナーが値を上げても最後まで初期サイズのままだった
    （初期2件で16件を流すと、学習後も8バッチすべて2件だった）。
    """
    workdir = tmp_path / "work"
    workdir.mkdir()
    compounds = make_compounds(16, tmp_path)
    sizes: list[int] = []

    def dock(batch: list[tuple[str, Path]], where: Path, gpu: int) -> list[DockOutcome]:
        sizes.append(len(batch))
        return [DockOutcome(compound_id=cid, score=-5.0) for cid, _ in batch]

    run_batches(
        compounds,
        dock=dock,
        workdir=workdir,
        gpus=[0],
        tuner=BatchTuner(initial=2, cache_path=tmp_path / "tune.json"),
    )
    assert sum(sizes) == 16
    assert max(sizes) > sizes[0], f"投入件数が増えていない: {sizes}"


# --------------------------------------------------------------------------
# [11] テンプレートと Vina の併用
# --------------------------------------------------------------------------
def test_template_with_vina_is_refused_for_both_commands() -> None:
    """`dock` と `al` が**同じ条件に同じエラー**を返す。"""
    with pytest.raises(UsageError) as caught:
        check_template_engine("vina", template_sdf="ref.sdf")
    assert caught.value.exit_code == ExitCode.USAGE
    # Uni-Dock2 なら通る
    check_template_engine("unidock2", template_sdf="ref.sdf")
    # テンプレートを使わないなら Vina でも通る
    check_template_engine("vina", template_sdf=None)
