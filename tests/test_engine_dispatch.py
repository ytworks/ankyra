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
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,-1,2")
    assert visible_device_mask() == [1]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert visible_device_mask() is None, "未設定は制限なし"


def test_uuid_mask_is_resolved_against_the_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """**UUID の親マスクも番号に直して尊重する。**

    以前は「番号に落とせないので絞り込まない」（`None`）としていたが、それだと
    `CUDA_VISIBLE_DEVICES=GPU-abcdef12` のとき `--gpus all` が全GPUに広がり、
    許可されていない GPU に計算を投げていた（整数マスクと同じ越境）。
    `nvidia-smi` に UUID を問い合わせて番号に直す。
    """
    fake_nvidia_smi(monkeypatch, count=3)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-00000000-0000-0000-0000-000000000001")
    assert visible_device_mask() == [1]
    # 短縮形（先頭一致）も使える
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-00000000-0000-0000-0000-000000000002")
    assert visible_device_mask() == [2]
    from ankyra.parallel.gpu import resolve_gpus

    assert resolve_gpus("all") == [2], "--gpus all が許可された1枚だけを選ぶ"


def test_unresolvable_mask_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """**解決できないマスクを「制限なし」に広げない。**

    広げると他の利用者の GPU に計算を投げる。ここで止めるほうが安全である。
    """
    from ankyra.errors import EnvironmentNotReady

    fake_nvidia_smi(monkeypatch, count=3)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-does-not-exist")
    with pytest.raises(EnvironmentNotReady):
        visible_device_mask()


def fake_nvidia_smi(monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    """``nvidia-smi`` の出力を差し替える。**`CUDA_VISIBLE_DEVICES` を見ない**本物の挙動。"""
    import shutil
    import subprocess

    info = "\n".join(f"{index}, FakeGPU, 81920" for index in range(count))
    uuids = "\n".join(
        f"{index}, GPU-00000000-0000-0000-0000-{index:012d}" for index in range(count)
    )
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def fake_run(command: Any, *_: Any, **__: Any) -> subprocess.CompletedProcess[str]:
        # 問い合わせの種類で返す内容を変える（本物と同じ形にする）
        query = " ".join(str(part) for part in command)
        body = uuids if "gpu_uuid" in query else info
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=body + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)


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


def test_a_pose_file_shared_by_a_batch_is_kept_for_every_compound(tmp_path: Path) -> None:
    """**1バッチの全化合物が同じ SDF を指す場合でも、全件のポーズが残る。**

    Uni-Dock2 は1回の呼び出しの全化合物のポーズを1つの SDF に書く。
    以前は先頭の化合物でそのファイルを move していたので、後続の
    `pose_path` が消えたファイルを指していた（8件で残ったのは3件）。
    """
    workdir = tmp_path / "work"
    workdir.mkdir()
    compounds = make_compounds(8, tmp_path)

    def dock(batch: list[tuple[str, Path]], where: Path, gpu: int) -> list[DockOutcome]:
        where.mkdir(parents=True, exist_ok=True)
        # **バッチで1つ**の SDF に全化合物を書く（本物と同じ形）
        shared = where / "unidock2_pose.sdf"
        shared.write_text("".join(f"{cid}\n" for cid, _ in batch), encoding="utf-8")
        return [DockOutcome(compound_id=cid, score=-5.0, pose_path=str(shared)) for cid, _ in batch]

    outcomes = run_batches(
        compounds,
        dock=dock,
        workdir=workdir,
        gpus=[0],
        batch_size=3,
        tuner=BatchTuner(initial=3, cache_path=tmp_path / "tune.json"),
    )
    assert len(outcomes) == 8
    missing = [
        o.compound_id for o in outcomes if o.pose_path is None or not Path(o.pose_path).is_file()
    ]
    assert not missing, f"ポーズが残っていない: {missing}"
    # 同じバッチの化合物は同じファイルを指し、その中に自分の名前がある
    for outcome in outcomes:
        assert outcome.pose_path is not None
        assert outcome.compound_id in Path(outcome.pose_path).read_text(encoding="utf-8")


def test_explicit_batch_size_is_an_upper_bound(tmp_path: Path) -> None:
    """**整数で指定した投入件数を自動拡大で超えない。**

    利用者が VRAM の使用量を見積もって `--batch-size 2` と書いたのに
    `[2, 3, 3]` と増えていた。自動拡大は `auto` のときだけにする。
    """
    workdir = tmp_path / "work"
    workdir.mkdir()
    compounds = make_compounds(8, tmp_path)
    sizes: list[int] = []

    def dock(batch: list[tuple[str, Path]], where: Path, gpu: int) -> list[DockOutcome]:
        sizes.append(len(batch))
        return [DockOutcome(compound_id=cid, score=-5.0) for cid, _ in batch]

    run_batches(
        compounds,
        dock=dock,
        workdir=workdir,
        gpus=[0],
        batch_size=2,
        tuner=BatchTuner(initial=2, cache_path=tmp_path / "tune.json"),
    )
    assert sum(sizes) == 8
    assert max(sizes) <= 2, f"指定した 2 件を超えている: {sizes}"


def test_retry_after_oom_keeps_both_halves_poses(tmp_path: Path) -> None:
    """**メモリ不足で分割して再実行しても、両方のポーズが残る。**

    以前は分けた呼び出しが同じ作業先の同じ SDF に書いたので、2回目が1回目を
    上書きし、前半の化合物の `pose_path` が後半だけを含むファイルを指していた。
    """
    workdir = tmp_path / "work"
    workdir.mkdir()
    compounds = make_compounds(4, tmp_path)
    seen: list[int] = []

    def dock(batch: list[tuple[str, Path]], where: Path, gpu: int) -> list[DockOutcome]:
        seen.append(len(batch))
        where.mkdir(parents=True, exist_ok=True)
        if len(batch) > 2:
            # 4件はメモリ不足で全件失敗する（分割を起こす）
            return [
                DockOutcome(compound_id=cid, score=None, error="CUDA out of memory")
                for cid, _ in batch
            ]
        shared = where / "unidock2_pose.sdf"
        shared.write_text("".join(f"{cid}\n" for cid, _ in batch), encoding="utf-8")
        return [DockOutcome(compound_id=cid, score=-5.0, pose_path=str(shared)) for cid, _ in batch]

    outcomes = run_batches(
        compounds,
        dock=dock,
        workdir=workdir,
        gpus=[0],
        batch_size=4,
        tuner=BatchTuner(initial=4, cache_path=tmp_path / "tune.json"),
    )
    assert seen[0] == 4 and len(seen) > 1, f"分割が起きていない: {seen}"
    assert len(outcomes) == 4
    for outcome in outcomes:
        assert outcome.pose_path is not None, f"{outcome.compound_id} のポーズが無い"
        body = Path(outcome.pose_path).read_text(encoding="utf-8")
        assert outcome.compound_id in body, (
            f"{outcome.compound_id} のポーズが別の化合物のファイルを指している: {body!r}"
        )
