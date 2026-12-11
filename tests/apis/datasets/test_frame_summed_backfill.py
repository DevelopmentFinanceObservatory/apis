"""`datasets-maintenance backfill-frame-summed` (`maintenance.run_backfill_frame_summed`) over
party-totals cuts minted with a groupby, their `frame_summed` cleared as on a row recorded
before migration 0038."""

from __future__ import annotations

import json
from typing import Any

import pytest

from dfo_apis.maintenance import descriptions, frame_facts_backfills
from dfo_apis.maintenance.frame_facts_backfills import run_backfill_frame_summed
from tests.apis.datasets.wire.test_version_file_selector import (
    _CUT_FAMILY_IDENTITY,
    _cut_family_code_index,
    _cut_with_groupby,
    _drop_base_frame,
    _frame_summed,
    _mint,
)

_OUTPUT = {"format": "parquet", "bundle": False}


def _clear(version_store, cut: dict[str, Any], *columns: str) -> None:
    """Set each of `columns` to NULL on `cut`'s version row."""
    with version_store.transaction() as tx:
        for column in columns:
            tx.execute(
                f"UPDATE datasets.version_record SET {column} = NULL WHERE content_version = %s",
                (cut["content_version"],),
            )


def _recorded_without_frame_summed(
    by: list[str], *, flow_summable: bool
) -> tuple[Any, Any, dict[str, Any]]:
    """The version and artifact stores of a cut minted with a groupby by `by`, and the cut,
    its `frame_summed` cleared."""
    _, _, version_store, artifact_store, cut, _ = _cut_with_groupby(
        by, flow_summable=flow_summable, output=_OUTPUT
    )
    _clear(version_store, cut, "frame_summed")
    return version_store, artifact_store, cut


def _summed(version_store, cut: dict[str, Any]) -> bool | None:
    return _frame_summed(
        version_store,
        subject_id=cut["definition"]["spec_id"],
        content_version=cut["content_version"],
    )


_FOLD_MAX_ROWS = 2_000_000
"""The job's fold ceiling at the default `DATASETS_ASYNC_MAX_ROWS`."""


def _backfilled(
    version_store,
    artifact_store,
    cut: dict[str, Any],
    *,
    flow_summable: bool,
    capsys,
    fold_max_rows: int = _FOLD_MAX_ROWS,
) -> tuple[bool | None, dict[str, Any]]:
    """Run the backfill under the `_CUT_FAMILY` index with `flow_summable`, folding up to
    `fold_max_rows` rows, and return the cut's `frame_summed` and the run's counts line, with
    the `datasets_frame_summed_past_fold_ceiling` lines it wrote under `past_fold_ceiling_lines`."""
    capsys.readouterr()
    failed = run_backfill_frame_summed(
        store=version_store,
        artifact_store=artifact_store,
        code_index=_cut_family_code_index(flow_summable=flow_summable),
        fold_max_rows=fold_max_rows,
    )
    assert failed == 0
    lines = list(map(json.loads, capsys.readouterr().out.splitlines()))
    [counts] = [line for line in lines if line.get("event") == "datasets_frame_summed_backfilled"]
    counts["past_fold_ceiling_lines"] = [
        line for line in lines if line.get("event") == "datasets_frame_summed_past_fold_ceiling"
    ]
    return _summed(version_store, cut), counts


@pytest.mark.parametrize("frame_hash", ["recorded", "unrecorded"])
@pytest.mark.parametrize(
    ("by", "flow_summable", "fold_max_rows", "summed", "outcome"),
    [
        pytest.param(
            ["recipient", "testAxis"],
            False,
            _FOLD_MAX_ROWS,
            False,
            "cut",
            id="groupby-leaves-the-cut-unchanged",
        ),
        pytest.param(
            ["recipient"], False, _FOLD_MAX_ROWS, False, "cut", id="groupby-keeps-an-unsummed-axis"
        ),
        pytest.param(
            ["recipient", "testAxis"],
            True,
            _FOLD_MAX_ROWS,
            True,
            "summed",
            id="groupby-sums-and-keeps-a-code-axis",
        ),
        # The base frame's 8 rows are at the ceiling.
        pytest.param(
            ["recipient", "testAxis"],
            True,
            8,
            True,
            "summed",
            id="base-frame-at-the-fold-ceiling",
        ),
        # The base frame's 8 rows, beside which the collapse folds, pass the ceiling, though its
        # cut's 4 do not.
        pytest.param(
            ["recipient", "testAxis"],
            True,
            4,
            None,
            "past_fold_ceiling",
            id="base-frame-past-the-fold-ceiling",
        ),
        # A cut folds nothing, so a cut version matches whatever its base holds.
        pytest.param(
            ["recipient"],
            False,
            4,
            False,
            "cut",
            id="cut-version-base-past-the-fold-ceiling",
        ),
    ],
)
def test_a_frame_the_recut_or_its_collapse_reproduces_sets_frame_summed(
    by: list[str],
    flow_summable: bool,
    fold_max_rows: int,
    summed: bool | None,
    outcome: str,
    frame_hash: str,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
):
    """The base frame less the recorded cut is the cut's frame, or the recorded groupby's
    collapse of it is, matched on the recorded frame hash or, on a row recorded without one,
    on the content version minted from the hash alone. The value set is the one the mint
    recorded. A collapse beside a base frame of more rows than the job's fold ceiling is not
    tried, and the version is logged with those rows and the ceiling and left NULL. A cut
    folds nothing and matches whatever its base holds."""
    version_store, artifact_store, cut = _recorded_without_frame_summed(
        by, flow_summable=flow_summable
    )
    if frame_hash == "unrecorded":
        _clear(version_store, cut, "frame_sha256")
    decoded: list[object] = []
    stored_frame = descriptions._stored_frame

    def decoding(*args: Any, **kwargs: Any) -> object:
        decoded.append(args)
        return stored_frame(*args, **kwargs)

    monkeypatch.setattr(descriptions, "_stored_frame", decoding)
    monkeypatch.setattr(frame_facts_backfills, "_stored_frame", decoding)

    frame_summed, counts = _backfilled(
        version_store,
        artifact_store,
        cut,
        flow_summable=flow_summable,
        capsys=capsys,
        fold_max_rows=fold_max_rows,
    )

    assert frame_summed is summed
    assert counts[outcome] == 1
    assert len(decoded) == 1
    past = [
        (line["content_version"], line["rows"], line["cap"])
        for line in counts["past_fold_ceiling_lines"]
    ]
    # The base frame's rows are logged: 8.
    assert past == (
        [(cut["content_version"], 8, fold_max_rows)] if outcome == "past_fold_ceiling" else []
    )


def test_a_collapse_the_current_index_no_longer_reproduces_stays_null(capsys):
    """The cut's frame is the collapse that summed `flowAxis`. Under an index that no longer
    declares `flowAxis` summable, neither the cut frame nor any collapse matches it."""
    version_store, artifact_store, cut = _recorded_without_frame_summed(
        ["recipient", "testAxis"], flow_summable=True
    )

    frame_summed, counts = _backfilled(
        version_store, artifact_store, cut, flow_summable=False, capsys=capsys
    )

    assert frame_summed is None
    assert counts["unmatched"] == 1


def test_a_cut_whose_base_frame_bytes_are_gone_stays_null(capsys):
    version_store, artifact_store, cut = _recorded_without_frame_summed(
        ["recipient"], flow_summable=False
    )
    _drop_base_frame(version_store, artifact_store, cut=cut)

    frame_summed, counts = _backfilled(
        version_store, artifact_store, cut, flow_summable=False, capsys=capsys
    )

    assert frame_summed is None
    assert counts["base_frame_gone"] == 1


def test_a_recorded_frame_summed_is_left_as_it_is(capsys):
    """A row holding `frame_summed`, here the opposite of what its frame holds, is neither
    read nor overwritten."""
    _, _, version_store, artifact_store, cut, _ = _cut_with_groupby(
        ["recipient", "testAxis"], flow_summable=True, output=_OUTPUT
    )
    with version_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET frame_summed = %s WHERE content_version = %s",
            (False, cut["content_version"]),
        )

    frame_summed, counts = _backfilled(
        version_store, artifact_store, cut, flow_summable=True, capsys=capsys
    )

    assert frame_summed is False
    assert counts["own_frame_known"] == counts["summed"] == counts["cut"] == 0


def test_a_value_set_after_the_row_was_read_is_not_overwritten(
    monkeypatch: pytest.MonkeyPatch, capsys
):
    """A row the new image records `frame_summed` on while the run matches its frame keeps
    the value the image wrote."""
    version_store, artifact_store, cut = _recorded_without_frame_summed(
        ["recipient", "testAxis"], flow_summable=True
    )
    matched = frame_facts_backfills._matched_frame_summed

    def written_meanwhile(*args: Any, **kwargs: Any) -> frame_facts_backfills.FrameSummedOutcome:
        with version_store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.version_record SET frame_summed = %s WHERE content_version = %s",
                (False, cut["content_version"]),
            )
        return matched(*args, **kwargs)

    monkeypatch.setattr(frame_facts_backfills, "_matched_frame_summed", written_meanwhile)

    frame_summed, counts = _backfilled(
        version_store, artifact_store, cut, flow_summable=True, capsys=capsys
    )

    assert counts["summed"] == 1
    assert frame_summed is False


def test_a_run_reads_every_page(monkeypatch: pytest.MonkeyPatch, capsys):
    """Two cuts, each a collapse of its own, read one row a page: both are set."""
    client, _, version_store, artifact_store, first, _ = _cut_with_groupby(
        ["recipient", "testAxis"], flow_summable=True, output=_OUTPUT
    )
    spec_id = first["definition"]["spec_id"]
    second = _mint(
        client,
        spec_id=spec_id,
        sidecar={"schema_version": 1, "spec_id": spec_id, "identity": _CUT_FAMILY_IDENTITY},
        options={
            **_OUTPUT,
            "without_party_totals": True,
            "groupby": {"by": ["recipient"], "op": "sum"},
        },
    )
    assert second["content_version"] != first["content_version"]
    _clear(version_store, first, "frame_summed")
    _clear(version_store, second, "frame_summed")
    monkeypatch.setattr(frame_facts_backfills, "FRAME_SUMMED_PAGE", 1)

    _, counts = _backfilled(version_store, artifact_store, first, flow_summable=True, capsys=capsys)

    assert counts["summed"] == 2
    assert _summed(version_store, first) is True
    assert _summed(version_store, second) is True


def _record_base_rows(version_store, cut: dict[str, Any], rows: int | None) -> None:
    """Record `rows` as the frame rows (`coverage.rows`) of `cut`'s base version, or none."""
    with version_store.transaction() as tx:
        [row] = tx.fetch_all(
            "SELECT base.content_version, base.coverage FROM datasets.version_record AS cut "
            "JOIN datasets.version_record AS base ON base.subject_id = cut.subject_id "
            "AND base.content_version = cut.base_content_version "
            "WHERE cut.content_version = %s",
            (cut["content_version"],),
        )
        stored = row["coverage"]
        coverage = dict(json.loads(stored) if isinstance(stored, str) else stored)
        if rows is None:
            del coverage["rows"]
        else:
            coverage["rows"] = rows
        tx.execute(
            "UPDATE datasets.version_record SET coverage = %s WHERE content_version = %s",
            (json.dumps(coverage), row["content_version"]),
        )


@pytest.mark.parametrize(
    "recorded_rows",
    [pytest.param(1, id="base-recording-fewer-rows"), pytest.param(None, id="base-recording-none")],
)
def test_a_collapse_beside_a_base_past_the_fold_ceiling_by_its_decoded_rows_is_refused(
    recorded_rows: int | None, capsys
):
    """A base frame that decodes to 8 rows, past a 4-row ceiling, refuses the collapse whether
    its record counts fewer rows or none, and logs the 8."""
    version_store, artifact_store, cut = _recorded_without_frame_summed(
        ["recipient", "testAxis"], flow_summable=True
    )
    _record_base_rows(version_store, cut, recorded_rows)

    frame_summed, counts = _backfilled(
        version_store, artifact_store, cut, flow_summable=True, capsys=capsys, fold_max_rows=4
    )

    assert frame_summed is None
    assert counts["past_fold_ceiling"] == 1
    assert [(line["rows"], line["cap"]) for line in counts["past_fold_ceiling_lines"]] == [(8, 4)]
