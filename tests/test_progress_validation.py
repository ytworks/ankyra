"""ドッキングの履歴を再開前に照合する。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from ankyra.engines.base import DockOutcome
from ankyra.errors import ErrorCode, ExitCode, UsageError
from ankyra.io.results import (
    ProgressStamp,
    append_progress,
    load_progress,
    settings_fingerprint,
)

SOURCE = "a" * 64
PREPARED = "b" * 64
OTHER = "c" * 64


def settings_for_prepared(digest: str) -> str:
    return settings_fingerprint({"engine": "vina", "receptor": digest, "seed": 1})


DIRECT = ProgressStamp({"A": "CCO", "B": "CCC"}, settings_for_prepared(PREPARED))
CONVERTED = replace(DIRECT, receptor_source_sha256=SOURCE, receptor_prepared_sha256=PREPARED)
PREVIEW = replace(DIRECT, settings="", receptor_source_sha256=SOURCE)


@pytest.mark.parametrize(
    "field",
    [
        "score",
        "elapsed_s",
        "intra",
        "poses.affinity",
        "poses.rmsd_lb",
        "poses.rmsd_ub",
        "poses.inter",
        "poses.intra",
        "poses.inter_plus_intra",
        "poses.unbound",
    ],
)
def test_progress_rejects_boolean_numbers(tmp_path: Path, field: str) -> None:
    path = tmp_path / "progress.jsonl"
    record = {"id": "A", "score": -2.5}
    if field.startswith("poses."):
        record["poses"] = [{"affinity": -1.5, field.split(".")[1]: False}]
    else:
        record[field] = True
    # 改行が無くても完全な JSON の型エラーを「書きかけ」として捨てない。
    content = json.dumps(record).encode()
    path.write_bytes(content)
    with pytest.raises(UsageError) as caught:
        load_progress(path)
    assert caught.value.code == ErrorCode.RESUME_CONFIG_MISMATCH
    assert path.read_bytes() == content


def test_preview_resolves_only_matching_rows_once_without_repair(tmp_path: Path) -> None:
    path = tmp_path / "progress.jsonl"
    resolve = Mock(side_effect=settings_for_prepared)
    append_progress(path, [DockOutcome("other", 1)], stamp=DIRECT)
    assert not load_progress(path, stamp=PREVIEW, settings_for_prepared=resolve)
    resolve.assert_not_called()

    append_progress(
        path,
        [DockOutcome("A", 1), DockOutcome("B", error="failed"), DockOutcome("A", 2)],
        stamp=CONVERTED,
    )
    with path.open("ab") as handle:
        handle.write(b'{"id":')
    before = path.read_bytes()
    saved = json.loads(before.splitlines()[1])["input"]
    assert saved["format"] == 2
    assert saved["receptor_source_sha256"] == SOURCE
    assert saved["receptor_prepared_sha256"] == PREPARED
    results = load_progress(path, stamp=PREVIEW, repair_tail=False, settings_for_prepared=resolve)
    resolve.assert_called_once_with(PREPARED)
    assert list(results) == ["A", "B"]
    assert results["A"].score == 2 and not results["B"].ok
    assert path.read_bytes() == before


def test_existing_format_two_can_resume_but_cannot_preview_a_raw_pdb(tmp_path: Path) -> None:
    path = tmp_path / "progress.jsonl"
    append_progress(path, [DockOutcome("A", 1)], stamp=DIRECT)
    assert set(json.loads(path.read_bytes())["input"]) == {"format", "compound", "settings"}
    append_progress(path, [DockOutcome("B", 2)], stamp=CONVERTED)
    for stamp in (DIRECT, CONVERTED):
        assert list(load_progress(path, stamp=stamp)) == ["A", "B"]
    with pytest.raises(UsageError) as caught:
        load_progress(
            path, stamp=PREVIEW, repair_tail=False, settings_for_prepared=settings_for_prepared
        )
    assert caught.value.exit_code == ExitCode.USAGE
    assert "--dry-run" in caught.value.message
    assert "--resume" in caught.value.hint and "--pdb" in caught.value.hint


@pytest.mark.parametrize(
    "second",
    [
        replace(CONVERTED, receptor_source_sha256=OTHER),
        replace(CONVERTED, receptor_prepared_sha256=OTHER),
        replace(CONVERTED, receptor_prepared_sha256=OTHER, settings=settings_for_prepared(OTHER)),
        replace(CONVERTED, settings="changed"),
        replace(CONVERTED, smiles_by_id={"B": "CCO"}),
        replace(CONVERTED, extra_by_id={"B": {"0": 1}}),
    ],
)
def test_different_inputs_on_later_row_are_refused(tmp_path: Path, second: ProgressStamp) -> None:
    path = tmp_path / "progress.jsonl"
    append_progress(path, [DockOutcome("A", -1)], stamp=CONVERTED)
    append_progress(path, [DockOutcome("B", -2)], stamp=second)
    before = path.read_bytes()
    with pytest.raises(UsageError) as caught:
        load_progress(
            path, stamp=PREVIEW, repair_tail=False, settings_for_prepared=settings_for_prepared
        )
    assert caught.value.code == ErrorCode.RESUME_CONFIG_MISMATCH
    with pytest.raises(UsageError):
        load_progress(path, stamp=CONVERTED)
    assert path.read_bytes() == before


@pytest.mark.parametrize("digest", [None, False, 1, "", "0" * 63, "z" * 64])
def test_malformed_prepared_digest_is_rejected_before_resolving(
    tmp_path: Path, digest: object
) -> None:
    path = tmp_path / "progress.jsonl"
    saved = dict(CONVERTED.of("A"), receptor_prepared_sha256=digest)
    path.write_text(json.dumps({"id": "A", "score": 1, "input": saved}), encoding="utf-8")
    resolve = Mock(return_value=CONVERTED.settings)
    with pytest.raises(UsageError):
        load_progress(path, stamp=PREVIEW, repair_tail=False, settings_for_prepared=resolve)
    resolve.assert_not_called()
