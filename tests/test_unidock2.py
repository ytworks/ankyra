"""Uni-Dock2 エンジンと GPU 分配の単体テスト（段階4・5）。

GPU を使うテストは印で分ける（`gpu` / `multigpu`）。実機が無い環境では飛ばす。
**GPU の検証は1枚と2枚だけで行う**（指示書10章）。
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from ankyra.engines.base import DockOutcome, DockRequest
from ankyra.engines.unidock2 import (
    TAG_SCORE,
    UNIDOCK2_CONFIG_SCHEMA,
    MultiGpuUniDock2Engine,
    UniDock2Settings,
    build_config,
    parse_pose_sdf,
    validate_config,
    write_config,
    write_ligand_batch,
)
from ankyra.errors import AnkyraError, UsageError
from ankyra.parallel.gpu import (
    DEFAULT_INITIAL_BATCH,
    GROWTH_FACTOR,
    BatchTuner,
    GpuInfo,
    discover_gpus,
    looks_like_oom,
    parse_gpu_spec,
    resolve_gpus,
    run_batches,
    size_bucket,
)

FIXTURES = Path(__file__).parent / "fixtures"
has_unidock2 = shutil.which("unidock2") is not None
has_gpu = bool(discover_gpus())
n_gpus = len(discover_gpus())

#: 実機の Uni-Dock2 0.6.3 が書いた出力のタグ（docs/engines.md §2.10）。
REAL_POSE_SDF = """biotin
     RDKit          3D

  1  0  0  0  0  0  0  0  0  0999 V2000
    8.8550    3.3730  -14.9620 O   0  0  0  0  0  0  0  0  0  0  0  0
M  END
>  <source_mol_idx>
0

>  <source_sdf_file_name>
/work/ligands/CMP-004.sdf

>  <ud2_molecule_name>
MOL_0_unidock2_pose_0

>  <vina_binding_free_energy>
-7.664

>  <vina_inter>
-9.904

>  <vina_intra>
-0.259

$$$$
biotin
     RDKit          3D

  1  0  0  0  0  0  0  0  0  0999 V2000
    8.0000    3.0000  -14.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
M  END
>  <source_mol_idx>
0

>  <source_sdf_file_name>
/work/ligands/CMP-004.sdf

>  <ud2_molecule_name>
MOL_0_unidock2_pose_1

>  <vina_binding_free_energy>
-7.092

>  <vina_intra>
-0.175

$$$$
"""


# --------------------------------------------------------------------------
# 設定の検証（**未知のキーを黙って捨てさせない**）
# --------------------------------------------------------------------------
def test_schema_has_box_size_not_size() -> None:
    """公式 --help の例は `size` と書いているが、実際のフィールド名は `box_size`。

    `size` と書くと無言で捨てられて箱が 30×30×30 のまま計算が走る
    （docs/engines.md §2.6(a) で再現して確認した）。
    """
    assert "box_size" in UNIDOCK2_CONFIG_SCHEMA["Settings"]
    assert "size" not in UNIDOCK2_CONFIG_SCHEMA["Settings"]


def test_validate_rejects_unknown_key() -> None:
    with pytest.raises(AnkyraError) as caught:
        validate_config({"Settings": {"size": [12.0, 12.0, 12.0]}})
    assert "size" in caught.value.message
    assert "box_size" in caught.value.hint, "正しいキー名を示すこと"


def test_validate_rejects_unknown_section() -> None:
    with pytest.raises(AnkyraError):
        validate_config({"Bogus": {}})


def test_validate_accepts_the_schema_itself() -> None:
    validate_config({s: dict(v) for s, v in UNIDOCK2_CONFIG_SCHEMA.items()})


# --------------------------------------------------------------------------
# 設定の組み立て
# --------------------------------------------------------------------------
def test_build_config_writes_every_section(tmp_path: Path) -> None:
    """YAML に書かなかった項目は既定値が使われるので、全項目を明示する（指示書5.2）。"""
    config = build_config(
        receptor=tmp_path / "r.dms",
        ligand_batch=tmp_path / "batch.txt",
        center=(1.0, 2.0, 3.0),
        size=(18.0, 19.0, 20.0),
        output_sdf=tmp_path / "pose.sdf",
        temp_dir=tmp_path / "tmp",
        settings=UniDock2Settings(exhaustiveness=256, num_pose=5),
        gpu_device_id=1,
        seed=42,
    )
    assert set(config) == set(UNIDOCK2_CONFIG_SCHEMA)
    for section, known in UNIDOCK2_CONFIG_SCHEMA.items():
        assert set(config[section]) == set(known), f"{section} の項目が揃っていない"

    assert config["Settings"]["box_size"] == [18.0, 19.0, 20.0]
    assert config["Required"]["center"] == [1.0, 2.0, 3.0]
    assert config["Advanced"]["exhaustiveness"] == 256
    assert config["Advanced"]["num_pose"] == 5
    assert config["Advanced"]["seed"] == 42
    assert config["Hardware"]["gpu_device_id"] == 1


def test_build_config_disables_compute_center(tmp_path: Path) -> None:
    """既定が True で、明示した中心を上書きしうる（docs/engines.md §2.6(b)）。"""
    assert UNIDOCK2_CONFIG_SCHEMA["Preprocessing"]["compute_center"] is True
    config = build_config(
        receptor=tmp_path / "r.dms",
        ligand_batch=tmp_path / "b.txt",
        center=(1.0, 2.0, 3.0),
        size=(20.0, 20.0, 20.0),
        output_sdf=tmp_path / "p.sdf",
        temp_dir=tmp_path / "t",
        settings=UniDock2Settings(),
    )
    assert config["Preprocessing"]["compute_center"] is False


def test_build_config_sets_temp_dir(tmp_path: Path) -> None:
    """中間ディレクトリは成功しても消えないので、場所を指定して自分で掃除する。"""
    config = build_config(
        receptor=tmp_path / "r.dms",
        ligand_batch=tmp_path / "b.txt",
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
        output_sdf=tmp_path / "p.sdf",
        temp_dir=tmp_path / "mytmp",
        settings=UniDock2Settings(),
    )
    assert config["Preprocessing"]["temp_dir_name"] == str(tmp_path / "mytmp")


def test_template_docking_settings(tmp_path: Path) -> None:
    config = build_config(
        receptor=tmp_path / "r.dms",
        ligand_batch=tmp_path / "b.txt",
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
        output_sdf=tmp_path / "p.sdf",
        temp_dir=tmp_path / "t",
        settings=UniDock2Settings(
            template_docking=True, reference_sdf=str(FIXTURES / "reference.sdf")
        ),
    )
    assert config["Preprocessing"]["template_docking"] is True
    assert config["Preprocessing"]["reference_sdf_file_name"].endswith("reference.sdf")


def test_write_config_is_valid_yaml(tmp_path: Path) -> None:
    config = build_config(
        receptor=tmp_path / "r.dms",
        ligand_batch=tmp_path / "b.txt",
        center=(1.0, 2.0, 3.0),
        size=(20.0, 20.0, 20.0),
        output_sdf=tmp_path / "p.sdf",
        temp_dir=tmp_path / "t",
        settings=UniDock2Settings(),
    )
    path = tmp_path / "config.yaml"
    write_config(path, config)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert loaded["Settings"]["box_size"] == [20.0, 20.0, 20.0]
    assert loaded == config


def test_write_ligand_batch(tmp_path: Path) -> None:
    """``-lb`` は1行1 SDF パス。ここに書く件数が実質のバッチ数になる。"""
    files = [tmp_path / "a.sdf", tmp_path / "b.sdf"]
    for path in files:
        path.write_text("sdf\n", encoding="utf-8")
    batch = tmp_path / "batch.txt"
    write_ligand_batch(batch, files)
    lines = batch.read_text(encoding="utf-8").splitlines()
    assert lines == [str(path.resolve()) for path in files]


# --------------------------------------------------------------------------
# 出力の解析
# --------------------------------------------------------------------------
def test_parse_pose_sdf(tmp_path: Path) -> None:
    path = tmp_path / "pose.sdf"
    path.write_text(REAL_POSE_SDF, encoding="utf-8")
    poses = parse_pose_sdf(path)
    key = ("/work/ligands/CMP-004.sdf", "0")
    assert key in poses
    assert [p.affinity for p in poses[key]] == [-7.664, -7.092]
    assert poses[key][0].inter == -9.904
    assert poses[key][0].intra == -0.259


def test_parse_pose_sdf_missing_file(tmp_path: Path) -> None:
    assert parse_pose_sdf(tmp_path / "absent.sdf") == {}


def test_parse_pose_sdf_ignores_blocks_without_score(tmp_path: Path) -> None:
    path = tmp_path / "pose.sdf"
    path.write_text("mol\n\n\nM  END\n>  <other>\n1\n\n$$$$\n", encoding="utf-8")
    assert parse_pose_sdf(path) == {}


def test_score_tag_name() -> None:
    assert TAG_SCORE == "vina_binding_free_energy"


# --------------------------------------------------------------------------
# GPU の指定
# --------------------------------------------------------------------------
def fake_three_gpus(monkeypatch: pytest.MonkeyPatch, *, allowed: str | None = None) -> None:
    """偽の ``nvidia-smi`` で3枚に固定する。``allowed`` は親の割り当て。"""
    import shutil
    import subprocess

    lines = "\n".join(f"{index}, FakeGPU, 81920, 40960" for index in range(3))
    uuids = "\n".join(f"{index}, GPU-0000-{index:04d}" for index in range(3))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, *a, **k: subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=(uuids if "gpu_uuid" in " ".join(map(str, command)) else lines),
            stderr="",
        ),
    )
    if allowed is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", allowed)


def test_resolve_gpus_interpretations(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--gpus` の解釈。**実機の枚数に依存させない。**

    以前は手元の GPU 番号が 0 から始まることを前提にしていたため、
    `CUDA_VISIBLE_DEVICES` で別の番号を割り当てた環境では落ちていた。
    偽の `nvidia-smi` で3枚に固定し、割り当ての制限も外して検査する。
    """
    fake_three_gpus(monkeypatch)
    assert resolve_gpus("all") == [0, 1, 2]
    assert discover_gpus()[0].memory_free_mib == 40960
    assert resolve_gpus(None) == resolve_gpus("all")
    # 「0枚」は常に無意味なので、裸の 0 は番号として読む
    assert resolve_gpus("0") == [0]
    assert resolve_gpus("1") == [0], "裸の 1 は枚数（先頭から1枚）"
    assert resolve_gpus("0,") == [0], "末尾のカンマで番号指定にできる"
    assert resolve_gpus("2") == [0, 1], "裸の 2 は枚数（先頭から2枚）"
    assert resolve_gpus("0,1") == [0, 1]


def test_resolve_gpus_within_the_allowed_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """**許可された GPU の中だけで解釈する。**

    共有機で `CUDA_VISIBLE_DEVICES=1,2` のように割り当てられている場合、
    `--gpus all` は許可された2枚、`--gpus 2` は許可された先頭2枚になる。
    許可されていない番号を名指しされたら、黙って別の GPU を使わずに拒否する。
    """
    fake_three_gpus(monkeypatch, allowed="1,2")
    assert resolve_gpus("all") == [1, 2]
    assert resolve_gpus("2") == [1, 2], "枚数指定は許可された先頭から数える"
    assert resolve_gpus("1,2") == [1, 2]
    with pytest.raises(UsageError):
        resolve_gpus("0,")  # 0番は許可されていない


def test_parse_gpu_spec_needs_no_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    from ankyra.parallel import gpu

    def forbidden() -> list[GpuInfo]:
        pytest.fail("構文の検査で実機を調べている")

    monkeypatch.setattr(gpu, "discover_gpus", forbidden)
    assert parse_gpu_spec(None) is None
    assert parse_gpu_spec(" All ") is None
    assert parse_gpu_spec("0") == parse_gpu_spec("0,") == [0]
    assert parse_gpu_spec("2") == 2
    assert parse_gpu_spec("2,") == [2]
    assert parse_gpu_spec(" 2, 0, ") == [2, 0]
    for bad in ("", "   ", ",", "x", "-1", "1.5", "1,1", "0,00", ",0", "0,,1", "0,,", "0,-1"):
        with pytest.raises(UsageError):
            resolve_gpus(bad)


# --------------------------------------------------------------------------
# 投入件数の自動調整
# --------------------------------------------------------------------------
def test_oom_detection() -> None:
    assert looks_like_oom("CUDA error: out of memory")
    assert looks_like_oom("std::bad_alloc")
    assert looks_like_oom("OOM while allocating")
    assert not looks_like_oom("配位子の読み込みに失敗した")
    assert not looks_like_oom(None)
    assert not looks_like_oom("CUDA error: invalid device ordinal")


def test_size_bucket() -> None:
    assert size_bucket(None) == "unknown"
    assert size_bucket(15) == "small"
    assert size_bucket(30) == "medium"
    assert size_bucket(45) == "large"
    assert size_bucket(80) == "extra"


def test_tuner_grows_and_shrinks(tmp_path: Path) -> None:
    tuner = BatchTuner(initial=16, cache_path=tmp_path / "tuning.json")
    assert tuner.suggest() == 16
    assert tuner.grow() == int(16 * GROWTH_FACTOR)
    assert tuner.shrink() == int(16 * GROWTH_FACTOR) // 2


def test_tuner_respects_the_maximum(tmp_path: Path) -> None:
    tuner = BatchTuner(initial=100, max_batch_size=120, cache_path=tmp_path / "t.json")
    tuner.grow()
    assert tuner.suggest() == 120


def test_tuner_never_goes_below_one(tmp_path: Path) -> None:
    tuner = BatchTuner(initial=1, cache_path=tmp_path / "t.json")
    for _ in range(5):
        tuner.shrink()
    assert tuner.suggest() == 1
    assert tuner.grow() == 2


def test_tuner_caches_the_learned_value(tmp_path: Path) -> None:
    cache = tmp_path / "tuning.json"
    first = BatchTuner(initial=16, gpu_name="X", cache_path=cache)
    first.grow()
    first.save()

    stored = json.loads(cache.read_text(encoding="utf-8"))
    assert stored[first.key] == 24

    second = BatchTuner(initial=16, gpu_name="X", cache_path=cache)
    assert second.suggest() == 24, "次回はキャッシュ値から始める"


def test_tuner_key_includes_everything_that_matters(tmp_path: Path) -> None:
    cache = tmp_path / "t.json"
    a = BatchTuner(
        gpu_name="A", gpu_memory_mib=1, search_mode="fast", bucket="small", cache_path=cache
    )
    b = BatchTuner(
        gpu_name="B", gpu_memory_mib=1, search_mode="fast", bucket="small", cache_path=cache
    )
    c = BatchTuner(
        gpu_name="A", gpu_memory_mib=2, search_mode="fast", bucket="small", cache_path=cache
    )
    d = BatchTuner(
        gpu_name="A", gpu_memory_mib=1, search_mode="detail", bucket="small", cache_path=cache
    )
    e = BatchTuner(
        gpu_name="A", gpu_memory_mib=1, search_mode="fast", bucket="large", cache_path=cache
    )
    assert len({a.key, b.key, c.key, d.key, e.key}) == 5


def test_tuner_ignores_a_broken_cache(tmp_path: Path) -> None:
    cache = tmp_path / "tuning.json"
    cache.write_text("これは JSON ではない", encoding="utf-8")
    assert BatchTuner(initial=8, cache_path=cache).suggest() == 8


def test_default_initial_batch_is_conservative() -> None:
    """控えめな件数から始めて実測で広げる（PLAN.md 7.2）。"""
    assert 1 < DEFAULT_INITIAL_BATCH <= 32


# --------------------------------------------------------------------------
# バッチの分配（偽のエンジンで検査する。GPU は要らない）
# --------------------------------------------------------------------------
def _fake_compounds(n: int) -> list[tuple[str, Path]]:
    return [(f"C{i:03d}", Path(f"/tmp/C{i:03d}.sdf")) for i in range(n)]


def test_run_batches_processes_everything(tmp_path: Path) -> None:
    seen: list[int] = []

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        seen.append(len(batch))
        return [DockOutcome(compound_id=cid, score=-5.0) for cid, _ in batch]

    compounds = _fake_compounds(20)
    outcomes = run_batches(
        compounds,
        dock=dock,
        workdir=tmp_path,
        gpus=[0],
        batch_size=8,
        tuner=BatchTuner(initial=8, cache_path=tmp_path / "t.json"),
    )
    assert sorted(o.compound_id for o in outcomes) == [cid for cid, _ in compounds]
    assert sum(seen) == 20


def test_run_batches_splits_on_oom(tmp_path: Path) -> None:
    """メモリ不足なら半分に割って再実行する（PLAN.md 7.2）。"""
    attempts: list[int] = []

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        attempts.append(len(batch))
        if len(batch) > 2:
            return [
                DockOutcome(compound_id=cid, score=None, error="CUDA error: out of memory")
                for cid, _ in batch
            ]
        return [DockOutcome(compound_id=cid, score=-5.0) for cid, _ in batch]

    outcomes = run_batches(
        _fake_compounds(8),
        dock=dock,
        workdir=tmp_path,
        gpus=[0],
        batch_size=8,
        tuner=BatchTuner(initial=8, cache_path=tmp_path / "t.json"),
    )
    assert all(o.ok for o in outcomes), "分割して全件成功する"
    assert attempts[0] == 8
    assert max(attempts[1:]) <= 4, "半分ずつに割っている"


def test_run_batches_gives_up_at_one_compound(tmp_path: Path) -> None:
    """1件まで割っても失敗する化合物は、理由つきで記録して全体は止めない。"""

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        return [
            DockOutcome(compound_id=cid, score=None, error="CUDA error: out of memory")
            for cid, _ in batch
        ]

    outcomes = run_batches(
        _fake_compounds(4),
        dock=dock,
        workdir=tmp_path,
        gpus=[0],
        batch_size=4,
        tuner=BatchTuner(initial=4, cache_path=tmp_path / "t.json"),
    )
    assert len(outcomes) == 4
    assert all(not o.ok for o in outcomes)
    assert all("out of memory" in (o.error or "") for o in outcomes)


def test_run_batches_does_not_split_on_receptor_failure(tmp_path: Path) -> None:
    """受容体が不正なら化合物を分けて再試行しても直らない。"""
    attempts: list[int] = []

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        attempts.append(len(batch))
        return [
            DockOutcome(compound_id=cid, score=None, error="受容体が読めなかった")
            for cid, _ in batch
        ]

    run_batches(
        _fake_compounds(4),
        dock=dock,
        workdir=tmp_path,
        gpus=[0],
        batch_size=4,
        tuner=BatchTuner(initial=4, cache_path=tmp_path / "t.json"),
    )
    assert attempts == [4], "再実行していない"


def test_run_batches_uses_separate_workdirs_per_gpu(tmp_path: Path) -> None:
    """ワーカごとに作業ディレクトリを分ける（unidock2_temp の衝突を避ける）。"""
    dirs: dict[int, str] = {}
    ready = threading.Barrier(2, timeout=5)

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        if gpu not in dirs:
            dirs[gpu] = workdir.name
            ready.wait()
        return [DockOutcome(compound_id=cid, score=-5.0) for cid, _ in batch]

    run_batches(
        _fake_compounds(16),
        dock=dock,
        workdir=tmp_path,
        gpus=[0, 1],
        batch_size=2,
        tuner=BatchTuner(initial=2, cache_path=tmp_path / "t.json"),
    )
    assert set(dirs) == {0, 1}
    assert len(set(dirs.values())) == 2
    assert all(name.startswith(f"gpu{gpu}_") for gpu, name in dirs.items())


def test_run_batches_empty(tmp_path: Path) -> None:
    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        raise AssertionError("呼ばれてはいけない")

    assert run_batches([], dock=dock, workdir=tmp_path, gpus=[0]) == []


# --------------------------------------------------------------------------
# 実機（GPU が要る）
# --------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not (has_unidock2 and has_gpu), reason="unidock2 か GPU が無い")
def test_real_docking_on_one_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ankyra.prep.cache import PrepCache
    from ankyra.prep.ligand import remove_error_compounds, write_sdf_files
    from ankyra.prep.receptor import prepare_receptor

    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    receptor = prepare_receptor(
        FIXTURES / "receptor.pdb", fmt="dms", cache=PrepCache(tmp_path / "cache")
    )
    prepared = remove_error_compounds([("A", "CCO"), ("B", "c1ccccc1")], embed_seed=42)
    files = write_sdf_files(prepared.prepared, tmp_path / "lig")

    engine = MultiGpuUniDock2Engine(gpus=resolve_gpus("1"), batch_size=2)
    outcomes = engine.dock(
        DockRequest(
            compounds=list(files.paths.items()),
            receptor=receptor.path,
            center=(11.118, 1.68, -10.755),
            size=(20.0, 20.0, 20.0),
            workdir=tmp_path / "work",
            seed=42,
        )
    )
    assert [o.compound_id for o in outcomes] == list(files.paths)
    assert all(o.ok for o in outcomes), [o.error for o in outcomes]
    assert all(o.score is not None and o.score < 0 for o in outcomes)


@pytest.mark.multigpu
@pytest.mark.skipif(not (has_unidock2 and n_gpus >= 2), reason="unidock2 が無いか GPU が2枚ない")
def test_real_docking_on_two_gpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """**2枚までで検証する**（指示書10章）。枚数は定数で書かない。"""
    from ankyra.prep.cache import PrepCache
    from ankyra.prep.ligand import remove_error_compounds, write_sdf_files
    from ankyra.prep.receptor import prepare_receptor

    monkeypatch.setenv("ANKYRA_CACHE_DIR", str(tmp_path / "cache"))
    receptor = prepare_receptor(
        FIXTURES / "receptor.pdb", fmt="dms", cache=PrepCache(tmp_path / "cache")
    )
    smiles = ["CCO", "c1ccccc1", "CCCCO", "CC(=O)O", "CCN", "CCCC"]
    prepared = remove_error_compounds([(f"L{i}", s) for i, s in enumerate(smiles)], embed_seed=42)
    files = write_sdf_files(prepared.prepared, tmp_path / "lig")

    engine = MultiGpuUniDock2Engine(gpus=resolve_gpus("2"), batch_size=2)
    outcomes = engine.dock(
        DockRequest(
            compounds=list(files.paths.items()),
            receptor=receptor.path,
            center=(11.118, 1.68, -10.755),
            size=(20.0, 20.0, 20.0),
            workdir=tmp_path / "work",
            seed=42,
        )
    )
    assert engine.used_gpus == engine.gpus
    assert [o.compound_id for o in outcomes] == list(files.paths), "入力順に戻る"
    assert all(o.ok for o in outcomes), [o.error for o in outcomes]


@pytest.mark.gpu
@pytest.mark.skipif(not (has_unidock2 and has_gpu), reason="unidock2 か GPU が無い")
def test_real_al_resumes_second_cycle_after_selection_failure(tmp_path: Path) -> None:
    from ankyra.al.commands import run_al
    from ankyra.errors import ExitCode
    from ankyra.schemas import AlResult

    # seed 42 で初回は A、B。学習対象を空にして、次の選択順を固定する。
    lib = tmp_path / "lib.csv"
    lib.write_text("ID,SMILES\nA,CCO\nB,c1ccccc1\nC,CCN\nD,[Zn+2]\n")
    out = tmp_path / "result"

    def run(resume: bool) -> AlResult:
        result = run_al(
            libpath=str(lib),
            pdb=str(FIXTURES / "receptor.pdb"),
            boxfile=str(FIXTURES / "box.csv"),
            resultpath=str(out),
            cache_dir=str(tmp_path / "cache"),
            sf_name="unidock2",
            gpus="1",
            seed=42,
            sample_num=2,
            max_iter=2,
            n_repeat=16,
            max_score_cutoff=-100,
            min_score_cutoff=-200,
            max_failure_rate=0,
            resume=resume,
        )
        assert result.exit_code == ExitCode.PARTIAL
        return AlResult.model_validate(result.payload)

    stopped = run(False)
    assert stopped.stopped_cycle == 2 and stopped.n_unprocessed == 1
    assert stopped.n_scored == 2 and stopped.failed[0].id == "D"
    history = out / "docking_progress.jsonl"
    before = history.read_bytes()
    assert len(before.splitlines()) == 3
    resumed = run(True)
    assert resumed.resumed_from_cycle == 1 and resumed.stopped_cycle is None
    assert resumed.n_scored == 3 and resumed.n_failed == 1
    assert not resumed.failure_rate_exceeded and resumed.n_undocked == 0
    assert history.read_bytes().startswith(before)
    assert sorted(json.loads(line)["id"] for line in history.read_bytes().splitlines()) == list(
        "ABCD"
    )


def test_build_config_uses_absolute_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """設定に入れるパスは絶対パスにする。

    unidock2 docking は作業ディレクトリを移して走らせるので、相対パスは
    作業ディレクトリ基準で解決されてしまう。実際にこれで参照化合物が
    見つからず `Bad input file <作業ディレクトリ>/tests/.../reference.sdf` になった。
    """
    monkeypatch.chdir(tmp_path)
    for name in ("r.dms", "b.txt", "ref.sdf"):
        Path(name).write_text("x\n", encoding="utf-8")

    config = build_config(
        receptor=Path("r.dms"),
        ligand_batch=Path("b.txt"),
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
        output_sdf=Path("pose.sdf"),
        temp_dir=Path("tmp"),
        settings=UniDock2Settings(template_docking=True, reference_sdf="ref.sdf"),
    )
    for value in (
        config["Required"]["receptor"],
        config["Required"]["ligand_batch"],
        config["Preprocessing"]["reference_sdf_file_name"],
        config["Preprocessing"]["temp_dir_name"],
        config["Preprocessing"]["output_docking_pose_sdf_file_name"],
    ):
        assert Path(value).is_absolute(), f"相対パスが残っている: {value}"


def test_memory_budget_controls_batch_growth(tmp_path: Path) -> None:
    total = 96 * 1024
    cache = tmp_path / "cache.json"
    whole = BatchTuner(gpu_memory_mib=total, cache_path=cache)
    half = BatchTuner(gpu_memory_mib=total, vram_fraction=0.45, cache_path=cache)
    busy = BatchTuner(gpu_memory_mib=total, gpu_free_mib=total // 4, cache_path=cache)
    assert whole.suggest() == 16
    assert whole.suggest() > half.suggest() > busy.suggest() >= 1
    assert whole.limit > half.limit > busy.limit
    # 過去に学習済みの件数も今回の空き容量で制限する。
    cache.write_text(json.dumps({whole.key: 2048}), encoding="utf-8")
    full = BatchTuner(gpu_memory_mib=total, gpu_free_mib=0, cache_path=cache)
    assert full.suggest() == full.grow() == 1
    for fraction in (0.0, -0.1, 1.1, float("nan")):
        with pytest.raises(UsageError):
            BatchTuner(vram_fraction=fraction, cache_path=cache)


def test_tuners_merge_concurrent_saves(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    cache = tmp_path / "tuning.json"
    tuners = [BatchTuner(gpu_name=f"GPU{i}", initial=i + 1, cache_path=cache) for i in range(6)]
    ready = threading.Barrier(len(tuners), timeout=5)

    def save(tuner: BatchTuner) -> None:
        tuner.grow()
        ready.wait()
        tuner.save()

    with ThreadPoolExecutor(max_workers=len(tuners)) as pool:
        list(pool.map(save, tuners))
    assert json.loads(cache.read_text()) == {tuner.key: tuner.current for tuner in tuners}


def test_tuning_is_independent_for_identical_gpus(tmp_path: Path) -> None:
    cache = tmp_path / "tuning.json"
    tuners: dict[int, BatchTuner] = {}

    def factory(gpu: int, bucket: str) -> BatchTuner:
        tuners[gpu] = BatchTuner(initial=4, bucket=bucket, cache_path=cache)
        return tuners[gpu]

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        if gpu == 0 and len(batch) > 2:
            return [DockOutcome(cid, error="CUDA out of memory") for cid, _ in batch]
        return [DockOutcome(cid, score=-1) for cid, _ in batch]

    outcomes = run_batches(
        _fake_compounds(8),
        dock=dock,
        workdir=tmp_path,
        gpus=[0, 1],
        tuner_factory=factory,
    )
    assert len(outcomes) == 8 and all(item.ok for item in outcomes)
    assert tuners[0].current == 2
    assert tuners[1].current == 6
    assert json.loads(cache.read_text()) == {tuners[0].key: 2}


def test_invalid_ligand_does_not_discard_the_rest_of_the_batch(tmp_path: Path) -> None:
    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        if any(cid == "C001" for cid, _ in batch):
            return [DockOutcome(cid, error="invalid ligand") for cid, _ in batch]
        return [DockOutcome(cid, score=-1) for cid, _ in batch]

    recorded: list[DockOutcome] = []
    outcomes = run_batches(
        _fake_compounds(4),
        dock=dock,
        workdir=tmp_path,
        gpus=[0],
        batch_size=4,
        on_progress=recorded.append,
    )
    assert sorted(item.compound_id for item in outcomes) == ["C000", "C001", "C002", "C003"]
    assert [item.compound_id for item in outcomes if not item.ok] == ["C001"]
    assert recorded == outcomes


def test_worker_errors_propagate_and_cancel_other_workers(tmp_path: Path) -> None:
    ready = threading.Barrier(2, timeout=5)
    cancelled = threading.Event()
    finished = threading.Event()

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        workdir.mkdir()
        ready.wait()
        if gpu == 0:
            raise RuntimeError("worker error on 0")
        if cancelled.wait(timeout=5) and workdir.is_dir():
            finished.set()
        return []

    with pytest.raises(RuntimeError, match="worker error on 0"):
        run_batches(
            _fake_compounds(6),
            dock=dock,
            workdir=tmp_path,
            gpus=[0, 1],
            batch_size=2,
            cancelled=cancelled,
        )
    assert cancelled.is_set() and finished.is_set()
    assert not list(tmp_path.glob("gpu*"))


def _fake_device_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    from ankyra.engines import unidock2
    from ankyra.parallel import gpu

    monkeypatch.setattr(unidock2, "unidock2_binary", lambda: "fake-unidock2")
    monkeypatch.setattr(unidock2, "_engine_version", lambda _: "0.6.3")
    monkeypatch.setattr(
        gpu, "discover_gpus", lambda: [GpuInfo(3, "A", 96 * 1024), GpuInfo(5, "B", 48 * 1024)]
    )


def test_engine_uses_real_size_buckets_and_restores_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.engines import unidock2

    _fake_device_setup(monkeypatch)
    seen: list[list[str]] = []

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        seen.append([cid for cid, _ in batch])
        return [DockOutcome(cid, score=-1) for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[3], cache_dir=tmp_path, vram_fraction=0.45)
    compounds = _fake_compounds(24)
    sizes = {cid: (18 if index % 2 == 0 else 52) for index, (cid, _) in enumerate(compounds)}
    request = DockRequest(
        compounds,
        tmp_path / "r",
        (0, 0, 0),
        (10, 10, 10),
        tmp_path / "work",
        heavy_atoms_by_id=sizes,
    )
    outcomes = engine.dock(request)
    assert [len(batch) for batch in seen] == [8, 4, 8, 4]
    assert all(len({sizes[cid] for cid in batch}) == 1 for batch in seen)
    assert [item.compound_id for item in outcomes] == [cid for cid, _ in compounds]
    assert engine.describe()["initial_batch_sizes"] == {"3": 8}
    assert engine.describe()["vram_fraction"] == 0.45
    records = json.loads((tmp_path / "batch_tuning.json").read_text())
    assert {key.split("|")[3] for key in records} == {"small", "extra"}


def test_engine_reports_only_used_devices_and_completed_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.engines import unidock2

    _fake_device_setup(monkeypatch)
    recorded: list[DockOutcome] = []

    def dock(batch: list[tuple[str, Path]], **kwargs: Any) -> list[DockOutcome]:
        return [DockOutcome(cid, error="unavailable") for cid, _ in batch]

    monkeypatch.setattr(unidock2, "dock_batch", dock)
    engine = MultiGpuUniDock2Engine(gpus=[3, 5], use_cache=False, cache_dir=tmp_path)
    request = DockRequest(
        _fake_compounds(45),
        tmp_path / "r",
        (0, 0, 0),
        (10, 10, 10),
        tmp_path / "work",
        stop_requested=lambda: bool(recorded),
    )
    outcomes = engine.dock(request, on_progress=recorded.append)
    assert engine.describe()["initial_batch_sizes"] == {"3": 16, "5": 8}
    assert len(outcomes) == len(recorded) == 24
    assert [o.compound_id for o in outcomes] == [cid for cid, _ in request.compounds[:24]]
    assert not (tmp_path / "batch_tuning.json").exists()
    recorded.clear()
    engine.batch_size = 50
    engine.max_batch_size = 3
    request.compounds[:] = _fake_compounds(2)
    engine.dock(request)
    assert engine.describe()["gpus"] == [3]
    assert engine.describe()["initial_batch_size"] == 2


def test_batch_writes_local_device_config_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from ankyra.engines import unidock2

    writes: list[Path] = []

    def write(path: Path, config: dict[str, Any]) -> None:
        writes.append(path)
        write_config(path, config)

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "5"
        config = yaml.safe_load(Path(command[-1]).read_text())
        assert config["Hardware"]["gpu_device_id"] == 0
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(unidock2, "write_config", write)
    monkeypatch.setattr(unidock2, "run_gpu_command", run)
    unidock2.dock_batch(
        _fake_compounds(1),
        receptor=tmp_path / "r",
        center=(0, 0, 0),
        size=(10, 10, 10),
        workdir=tmp_path,
        gpu_device_id=5,
        settings=UniDock2Settings(),
        binary="fake",
        seed=None,
        keep_poses=False,
    )
    assert writes == [tmp_path / "config.yaml"]


@pytest.mark.parametrize(("command", "stop"), [("dock", False), ("al", False), ("dock", True)])
def test_gpu_cli_to_yaml_and_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, stop: bool
) -> None:
    """外部コマンドだけを差し替え、CLI から GPU 選択・YAML・結果保存まで通す。"""
    import io
    import subprocess

    from ankyra import cli, doctor
    from ankyra.engines import commands, unidock2
    from ankyra.io.atomic import atomic_copy
    from ankyra.schemas import AlResult, DockResult

    _fake_device_setup(monkeypatch)
    monkeypatch.setattr(doctor, "collect_gpus", lambda: ([], None, None))
    monkeypatch.setattr(cli, "_engine_versions", lambda _: {"unidock2": "0.6.3"})
    files: list[Path] = []

    def copy_pose(source: Path, destination: Path) -> None:
        files.append(destination)
        atomic_copy(source, destination)

    monkeypatch.setattr(commands, "atomic_copy", copy_pose)
    batches: list[list[str]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "5"
        config = yaml.safe_load(Path(argv[-1]).read_text())
        assert config["Hardware"]["gpu_device_id"] == 0
        assert config["Advanced"]["exhaustiveness"] == 512
        assert config["Advanced"]["num_pose"] == 4
        batch = Path(config["Required"]["ligand_batch"]).read_text().splitlines()
        batches.append(batch)
        if stop:
            return subprocess.CompletedProcess(argv, 1, "", "fake error")
        Path(config["Preprocessing"]["output_docking_pose_sdf_file_name"]).write_text(
            "".join(REAL_POSE_SDF.replace("/work/ligands/CMP-004.sdf", path) for path in batch)
        )
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(unidock2, "run_gpu_command", run)
    lib = tmp_path / "lib.csv"
    lib.write_text("ID,SMILES\nA,CCO\nB,CCN\n")
    receptor = tmp_path / "prepared.dms"
    receptor.write_text("prepared")
    out = tmp_path / "output"
    args = [
        command,
        "--sf-name",
        "unidock2",
        "--gpus",
        "5,",
        "--num-modes",
        "4",
        "--vram-fraction",
        "0.45",
        "--max-batch-size",
        "2",
        "--libpath",
        str(lib),
        "--boxfile",
        str(FIXTURES / "box.csv"),
        "--pdb",
        str(receptor),
        "--resultpath",
        str(out),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--is-dump",
        "--json",
    ]
    if command == "al":
        args.extend(["--max-iter", "1", "--sample-num", "2", "--seed", "42"])
    if stop:
        args.extend(
            ["--batch-size", "1", "--max-failure-rate", "0.5", "--failure-rate-min-samples", "1"]
        )
    output = io.StringIO()
    assert cli.main(args, stdout=output) == (3 if stop else 0)
    data = json.loads(output.getvalue())
    (DockResult if command == "dock" else AlResult).model_validate(data)
    assert [len(batch) for batch in batches] == [1 if stop else 2]
    assert data["engine_settings"]["initial_batch_sizes"] == {"5": 1 if stop else 2}
    assert data["engine_settings"]["vram_fraction"] == 0.45
    assert json.loads((out / "run_manifest.json").read_text())["gpus"] == [{"index": 5}]
    progress = out / ("docking_progress.jsonl" if command == "al" else "progress.jsonl")
    rows = progress.read_text().splitlines()
    if stop:
        assert data["failure_rate_exceeded"] and data["n_unprocessed"] == 1
        assert len(rows) == data["n_failed"] == 1
        return
    assert len(rows) == data["n_docked"] == 2
    assert len(files) == 1 and files[0].exists()
    assert all(str(files[0]) in row for row in rows)
    # 一時的な --max-batch-size 2 の値は学習結果として保存しない。
    assert not (tmp_path / "cache" / "batch_tuning.json").exists()


def test_python_api_cannot_override_parent_device_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ankyra.errors import EnvironmentNotReady

    _fake_device_setup(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    engine = MultiGpuUniDock2Engine(gpus=[0], use_cache=False)
    request = DockRequest(
        _fake_compounds(1), tmp_path / "r", (0, 0, 0), (10, 10, 10), tmp_path / "work"
    )
    with pytest.raises(EnvironmentNotReady, match="GPU"):
        engine.dock(request)


def test_pose_names_preserve_id_boundaries(tmp_path: Path) -> None:
    """同じワーカが区切り文字を含む ID のバッチを続けて処理しても混ざらない。"""
    from ankyra.engines.commands import PoseStore

    def dock(batch: list[tuple[str, Path]], workdir: Path, gpu: int) -> list[DockOutcome]:
        workdir.mkdir(exist_ok=True)
        path = workdir / "unidock2_pose.sdf"
        path.write_text("\n".join(cid for cid, _ in batch))
        return [DockOutcome(cid, score=-1, pose_path=str(path)) for cid, _ in batch]

    store = PoseStore(tmp_path / "saved")
    saved: list[DockOutcome] = []
    run_batches(
        [(cid, Path("input")) for cid in ("X|Y", "Z", "X", "Y|Z")],
        dock=dock,
        gpus=[0],
        workdir=tmp_path,
        batch_size=2,
        tuner=BatchTuner(max_batch_size=2, use_cache=False),
        on_progress=lambda item: saved.append(store.keep(item)),
    )
    assert len(saved) == 4
    assert len({item.pose_path for item in saved}) == 2
    for item in saved:
        assert item.pose_path is not None
        assert item.compound_id in Path(item.pose_path).read_text().splitlines()
