"""Every read of a dataset version states one reporter verdict: the one the version stores.

The mint, or the collapse, counts its own rows once and stores `reporters_combined` or
`reporters_summed` with the version. The snapshot door's manifest, the description door's
caveat and the version record beside a card's frame read that stored verdict and no frame
(`description_record.served_record`). `datasets-maintenance backfill-reporters-combined` gives
a version stored before versions counted their reporters the warning a fresh mint stores.

A computed frame's answer, derived manifest and published record agree through its run row
(`test_analysis_reporters_summed.test_a_rank_over_a_frame_of_two_reporters_side_by_side_inherits_reporters_combined`).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from typing import Any, cast

import pytest

from dfo_apis.datasets.analysis.runner.requests import overlap_policy_key
from dfo_apis.datasets.render.renditions import stored_frame_location
from dfo_apis.datasets.render.reporter_counts import overlapping_reporters
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.wire.warnings import reporters_combined_message
from dfo_apis.maintenance.frame_facts_backfills import (
    ReportersCombinedOutcome,
    Transfer,
    frame_reporters,
    run_backfill_reporters_combined,
)
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_data_tools.assembler.core.ports import FrameRef
from tests.apis.datasets._groupby_doubles import (
    _APART,
    _APART_SOLO,
    _EAST,
    _FOUR,
    _NORTH,
    _RECIPIENT,
    _SECOND_RECIPIENT,
    _SOUTH,
    _THIRD_RECIPIENT,
    _TWO_MEMBERS,
    _WEST,
    _Declared,
    _ledger_code_index,
    _ledger_coverage_service,
    _ledger_graph,
    _ledger_sdmx_transport,
    _ledger_spec,
)
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.datasets._v1_records import RecordingDeps
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.maintenance.recorded_versions import mint_record, recording_dependencies
from tests.apis.presentation.frames.test_frame_store_composition import NoOpReferenceWriter

_SUM = {"groupby": {"by": ["recipient"], "op": "sum"}}


class _RefusingReads(_InventoryRecordingArtifactStore):
    """An artifact store that raises on any byte read while `refusing`, which every view of it
    shares, so a door that fetches a frame fails the test."""

    def __init__(self, *, inventory: LiveArtifactInventory) -> None:
        super().__init__(inventory=inventory)
        self._refusing = [False]

    @property
    def refusing(self) -> bool:
        return self._refusing[0]

    @refusing.setter
    def refusing(self, value: bool) -> None:
        self._refusing[0] = value

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        if self._refusing[0]:
            raise AssertionError(f"a read door fetched {artifact_digest} at {tier}")
        return super().get(artifact_digest=artifact_digest, tier=tier)


@dataclass(frozen=True)
class _Rig:
    deps: RecordingDeps
    store: FakeVersionRecordDatasetStore
    artifacts: _RefusingReads
    declared: _Declared
    absent_zero: bool


def _rig(declared: _Declared, *, absent_zero: bool) -> _Rig:
    store = FakeVersionRecordDatasetStore()
    artifacts = _RefusingReads(inventory=LiveArtifactInventory(store=store))
    deps = recording_dependencies(
        store=store,
        artifacts=artifacts,
        graph=_ledger_graph(declared=declared),
        transport=_ledger_sdmx_transport(declared),
        code_index=_ledger_code_index(declared, absent_zero=absent_zero),
        coverage=_ledger_coverage_service(declared),
    )
    return _Rig(deps, store, artifacts, declared, absent_zero)


def _manifest_verdict(warnings: list[dict]) -> list[tuple[str, int | None]]:
    """The reporter warnings of a manifest, by code and the count a caveat states."""
    return [
        (
            warning["code"],
            warning["reporting_organisation_count"]
            if warning["code"] == "reporters_combined"
            else None,
        )
        for warning in warnings
        if warning["code"] in ("reporters_summed", "reporters_combined")
    ]


def _caveat_verdict(caveats: list[dict]) -> list[tuple[str, int | None]]:
    """The reporter caveats of a description, once per kind, by kind and count."""
    kinds: dict[str, int | None] = {}
    for caveat in caveats:
        if caveat["kind"] in ("reporters_summed", "reporters_combined"):
            kinds.setdefault(caveat["kind"], caveat.get("count"))
    return list(kinds.items())


def _card_verdict(rig: _Rig, spec_id: str, content_version: str) -> list[tuple[str, int | None]]:
    card = LiveFrameStore(
        snapshots=LiveSnapshotReader(store=rig.store, facts_stamp=EVERY_FACTS_ROW),
        artifacts=rig.artifacts,
        graph=None,
        reference_writer=NoOpReferenceWriter(),
        allowances=None,
        spec_reader=LiveSpecReader(store=rig.store),
        description_reader=LiveDescriptionStore(store=rig.store),
        code_index=_ledger_code_index(rig.declared, absent_zero=rig.absent_zero),
    ).load(frame_ref=FrameRef(spec_id=spec_id, content_version=content_version))
    record = card.description_record
    assert record is not None and record.caveats is not None
    return _caveat_verdict([caveat.model_dump(mode="json") for caveat in record.caveats])


_REPORTER_CODES = ("reporters_summed", "reporters_combined")


def _without_reporter_warnings(rig: _Rig, spec_id: str, content_version: str) -> None:
    """Rewrite the version row as an image that counted no reporters stored it, holding
    neither reporter warning and no policy stamp."""
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings, immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
        assert row is not None
        kept = [
            warning
            for warning in cast("list[dict]", row["warnings"])
            if warning["code"] not in _REPORTER_CODES
        ]
        body = cast("dict", row["immutable_body"])
        body = {
            **body,
            "warnings": [w for w in body["warnings"] if w["code"] not in _REPORTER_CODES],
        }
        tx.execute(
            "UPDATE datasets.version_record SET warnings = %s, immutable_body = %s, "
            "reporter_policy_key = NULL WHERE subject_id = %s AND content_version = %s",
            (json.dumps(kept), json.dumps(body), spec_id, content_version),
        )


_COMBINED_TWO = [("reporters_combined", 2)]


def _policy_stamp(rig: _Rig, spec_id: str, content_version: str) -> str | None:
    """The overlap policy key the version row's reporter verdict was counted under."""
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT reporter_policy_key FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
    assert row is not None
    return row["reporter_policy_key"]


def _rig_policy(rig: _Rig) -> str:
    return overlap_policy_key(
        overlapping_reporters(_ledger_code_index(rig.declared, absent_zero=rig.absent_zero))
    )


def _backfill_lines(
    rig: _Rig,
    *,
    dry_run: bool,
    capsys: pytest.CaptureFixture[str],
    overlapping: frozenset[str] | None = None,
    code_index: Any = None,
    budget: int = 1 << 30,
) -> list[dict]:
    """Run the backfill under `overlapping`, else the policy of `dfo_data_tools.indexes.code_index`, else the rig's
    code index's, and return every line it emitted."""
    codes = (
        code_index
        if code_index is not None
        else _ledger_code_index(rig.declared, absent_zero=rig.absent_zero)
    )
    capsys.readouterr()
    failed = run_backfill_reporters_combined(
        store=rig.store,
        artifact_store=rig.artifacts,
        overlapping=overlapping if overlapping is not None else overlapping_reporters(codes),
        budget=budget,
        dry_run=dry_run,
    )
    assert failed == 0
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _backfilled(
    rig: _Rig,
    *,
    dry_run: bool,
    capsys: pytest.CaptureFixture[str],
    overlapping: frozenset[str] | None = None,
    code_index: Any = None,
    budget: int = 1 << 30,
) -> dict:
    """`_backfill_lines`' counts line."""
    [counts] = [
        line
        for line in _backfill_lines(
            rig,
            dry_run=dry_run,
            capsys=capsys,
            overlapping=overlapping,
            code_index=code_index,
            budget=budget,
        )
        if line.get("event") == "datasets_reporters_combined_backfilled"
    ]
    return counts


def _stored_warnings(rig: _Rig, spec_id: str, content_version: str) -> tuple[Any, Any]:
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings, immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
    assert row is not None
    return row["warnings"], cast("dict", row["immutable_body"])["warnings"]


def _store_warnings(
    rig: _Rig, spec_id: str, content_version: str, warnings: list, *, policy_key: str
) -> None:
    """Write `warnings` to the version row's column and body alike, counted under the policy
    `policy_key` names."""
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
        assert row is not None
        body = {**cast("dict", row["immutable_body"]), "warnings": warnings}
        tx.execute(
            "UPDATE datasets.version_record SET warnings = %s, immutable_body = %s, "
            "reporter_policy_key = %s WHERE subject_id = %s AND content_version = %s",
            (json.dumps(warnings), json.dumps(body), policy_key, spec_id, content_version),
        )


def _reporter_codes(warnings: list) -> list[tuple[str, int | None]]:
    return [
        (warning["code"], warning.get("reporting_organisation_count"))
        for warning in warnings
        if warning["code"] in ("reporters_summed", "reporters_combined")
    ]


@pytest.mark.parametrize(
    ("policy", "outcome", "verdict"),
    [
        pytest.param(
            frozenset({_NORTH, _SOUTH, _EAST, _WEST}),
            "restated",
            [("reporters_combined", 4)],
            id="two-to-four",
        ),
        pytest.param(frozenset({_NORTH}), "removed", [], id="two-to-below-two"),
    ],
)
def test_a_rerun_under_another_policy_recounts_a_stored_reporters_combined(
    policy: frozenset[str],
    outcome: str,
    verdict: list[tuple[str, int | None]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A version stored warning `reporters_combined` counting 2, under a policy that named two
    of its four reporters, is counted again under the current policy: the warning is rewritten
    to the new count, or removed when fewer than two remain."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT, _THIRD_RECIPIENT))
    rig = _rig(_FOUR, absent_zero=True)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    content_version = minted["content_version"]
    warnings, _body = _stored_warnings(rig, spec_id, content_version)
    kept = [w for w in warnings if w["code"] != "reporters_combined"]
    _store_warnings(
        rig,
        spec_id,
        content_version,
        [
            *kept,
            {
                "code": "reporters_combined",
                "severity": "warn",
                "message": reporters_combined_message(2),
                "reporting_organisation_count": 2,
            },
        ],
        policy_key=overlap_policy_key({_NORTH, _SOUTH}),
    )

    counts = _backfilled(rig, dry_run=False, capsys=capsys, overlapping=policy)

    assert counts[outcome] == 1
    column, body = _stored_warnings(rig, spec_id, content_version)
    assert _reporter_codes(column) == _reporter_codes(body) == verdict
    assert [w for w in column if w["code"] != "reporters_combined"] == kept


@pytest.mark.parametrize(
    ("declared", "recipients", "stripped"),
    [
        pytest.param(_APART, (_RECIPIENT, _SECOND_RECIPIENT), True, id="keeping-them-apart"),
        pytest.param(_FOUR, (_RECIPIENT, _SECOND_RECIPIENT, _THIRD_RECIPIENT), False, id="summed"),
    ],
)
def test_the_backfill_never_selects_a_collapse(
    declared: _Declared,
    recipients: tuple[str, ...],
    stripped: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A collapse's stored frame cannot give its verdict, so the run's selection passes over
    every version recorded as a collapse (`frame_summed`), under any policy and on every run:
    it reads no artifact or version state for one, writes none and logs none. A collapse
    minted before the count states no reporter verdict until it is minted again."""
    spec_id, sidecar = _ledger_spec(recipients=recipients)
    rig = _rig(declared, absent_zero=True)
    minted = mint_record(
        rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False, **_SUM}
    )
    content_version = minted["content_version"]
    if stripped:
        _without_reporter_warnings(rig, spec_id, content_version)
    before = _stored_warnings(rig, spec_id, content_version)

    assert _policy_stamp(rig, spec_id, content_version) == (None if stripped else _rig_policy(rig))

    for _run in range(2):
        lines = _backfill_lines(
            rig,
            dry_run=False,
            capsys=capsys,
            code_index=_ledger_code_index(replace(declared, overlapping=False), absent_zero=True),
        )

        [counts] = [
            line for line in lines if line["event"] == "datasets_reporters_combined_backfilled"
        ]
        assert counts["derived_left"] == 0
        assert [line for line in lines if line.get("content_version") == content_version] == []
        assert _stored_warnings(rig, spec_id, content_version) == before


@pytest.mark.parametrize(
    ("declared", "recipients", "verdict"),
    [
        pytest.param(
            _APART, (_RECIPIENT, _SECOND_RECIPIENT), _COMBINED_TWO, id="keeping-them-apart"
        ),
        pytest.param(
            _FOUR,
            (_RECIPIENT, _SECOND_RECIPIENT, _THIRD_RECIPIENT),
            [("reporters_summed", 2)],
            id="summed",
        ),
    ],
)
def test_a_collapse_minted_again_stores_its_verdict_and_policy_stamp(
    declared: _Declared,
    recipients: tuple[str, ...],
    verdict: list[tuple[str, int | None]],
) -> None:
    """A collapse stored before versions counted their reporters holds no reporter warning
    and no stamp, and the backfill cannot count it. A mint that renders it again counts its
    input rows, so the version's row takes that verdict and the current policy's stamp, in
    its column and its body."""
    spec_id, sidecar = _ledger_spec(recipients=recipients)
    rig = _rig(declared, absent_zero=True)
    options = {"bundle": False, **_SUM}
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options=options)
    content_version = minted["content_version"]
    fresh = copy.deepcopy(_stored_warnings(rig, spec_id, content_version))
    assert _reporter_codes(fresh[0]) == verdict
    _without_reporter_warnings(rig, spec_id, content_version)

    again = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options=options)

    assert again["content_version"] == content_version
    column, body = _stored_warnings(rig, spec_id, content_version)
    assert _reporter_codes(column) == _reporter_codes(body) == verdict
    assert (column, body) == fresh
    assert _policy_stamp(rig, spec_id, content_version) == _rig_policy(rig)


def test_a_raw_version_minted_again_stores_its_verdict_and_policy_stamp(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A version stored with no reporter verdict and no stamp, minted again, takes the verdict
    the build counts and the current policy's stamp, so the backfill reads it no more."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    content_version = minted["content_version"]
    fresh = copy.deepcopy(_stored_warnings(rig, spec_id, content_version))
    _without_reporter_warnings(rig, spec_id, content_version)

    mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})

    assert _stored_warnings(rig, spec_id, content_version) == fresh
    assert _policy_stamp(rig, spec_id, content_version) == _rig_policy(rig)
    assert _backfilled(rig, dry_run=False, capsys=capsys)["added"] == 0


def test_the_backfill_counts_a_party_totals_cut_as_a_raw_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A party-totals cut folds nothing and keeps every reporter cell, so the run counts its
    stored frame as a raw version's: a cut naming North, South and East gets
    `reporters_combined` counting 3. The row is a version of three reporters recorded as a cut
    of another version (`frame_summed` false), as a cut's record states it; the run reads no
    base."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_FOUR, absent_zero=True)
    cut = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    content_version = cut["content_version"]
    with rig.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET base_content_version = %s, frame_summed = %s "
            "WHERE subject_id = %s AND content_version = %s",
            ("cv_" + "0" * 32, False, spec_id, content_version),
        )
    _without_reporter_warnings(rig, spec_id, content_version)

    counts = _backfilled(rig, dry_run=False, capsys=capsys)

    assert counts["derived_left"] == 0
    column, body = _stored_warnings(rig, spec_id, content_version)
    assert _reporter_codes(column) == _reporter_codes(body) == [("reporters_combined", 3)]


def test_the_backfill_passes_over_a_row_stamped_with_the_current_policy(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A row whose reporter verdict was counted under the current policy is not selected, so
    the run reads no frame for it, whatever its warnings hold."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    content_version = minted["content_version"]
    _without_reporter_warnings(rig, spec_id, content_version)
    with rig.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET reporter_policy_key = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (_rig_policy(rig), spec_id, content_version),
        )
    before = _stored_warnings(rig, spec_id, content_version)
    rig.artifacts.refusing = True

    counts = _backfilled(rig, dry_run=False, capsys=capsys)

    assert (counts["added"], counts["unchanged"], counts["frame_bytes"]) == (0, 0, 0)
    assert _stored_warnings(rig, spec_id, content_version) == before


def test_the_backfill_never_selects_a_row_holding_reporters_summed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A count of a stored frame cannot restate a `reporters_summed` verdict, so the run's
    selection passes over a row holding it, unstamped, on every run, with no frame or state
    read and no line."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    content_version = minted["content_version"]
    warnings, _body = _stored_warnings(rig, spec_id, content_version)
    summed = {"code": "reporters_summed", "severity": "warn", "message": "summed"}
    _store_warnings(
        rig,
        spec_id,
        content_version,
        [*(w for w in warnings if w["code"] not in _REPORTER_CODES), summed],
        policy_key=overlap_policy_key({_NORTH}),
    )
    before = _stored_warnings(rig, spec_id, content_version)
    rig.artifacts.refusing = True

    for _run in range(2):
        lines = _backfill_lines(rig, dry_run=False, capsys=capsys)

        assert [line for line in lines if line.get("content_version") == content_version] == []
        assert _stored_warnings(rig, spec_id, content_version) == before


def test_the_backfill_stamps_a_row_whose_warnings_column_is_null(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A row recorded before its body held `warnings` has a NULL `warnings` column, which the
    run reads as no warning: it gets its verdict and the stamp, and a second run reads nothing."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    content_version = minted["content_version"]
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
        assert row is not None
        body = {k: v for k, v in cast("dict", row["immutable_body"]).items() if k != "warnings"}
        tx.execute(
            "UPDATE datasets.version_record SET warnings = NULL, immutable_body = %s, "
            "reporter_policy_key = NULL WHERE subject_id = %s AND content_version = %s",
            (json.dumps(body), spec_id, content_version),
        )

    counts = _backfilled(rig, dry_run=False, capsys=capsys)

    assert (counts["added"], counts["changed_under_run"]) == (1, 0)
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
    assert row is not None
    assert _reporter_codes(row["warnings"]) == _COMBINED_TWO
    assert _policy_stamp(rig, spec_id, content_version) == _rig_policy(rig)
    again = _backfilled(rig, dry_run=False, capsys=capsys)
    assert (again["added"], again["unchanged"], again["frame_bytes"]) == (0, 0, 0)


@pytest.mark.parametrize(
    ("past_budget", "counted"),
    [
        pytest.param(
            True, ReportersCombinedOutcome.PAST_DECODE_BUDGET, id="larger-than-the-budget"
        ),
        pytest.param(False, 2, id="control-within-it"),
    ],
)
def test_a_frame_whose_record_counts_no_rows_is_judged_by_its_size_before_any_fetch(
    past_budget: bool, counted: object
) -> None:
    """A canonical frame whose record counts no rows gives its row count only from its bytes,
    which the store serves whole: one larger than the job's ledger is left before its bytes
    are fetched, so the run never holds more than the ledger."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    location = stored_frame_location(
        LiveSnapshotReader(store=rig.store, facts_stamp=EVERY_FACTS_ROW).read_artifact_locations(
            spec_id, minted["content_version"]
        )
    )
    assert location is not None
    rig.artifacts.refusing = past_budget
    transfer = Transfer()

    found = frame_reporters(
        location,
        artifact_store=rig.artifacts,
        overlapping=overlapping_reporters(_ledger_code_index(_APART, absent_zero=True)),
        budget=location.size_bytes - 1 if past_budget else 1 << 30,
        recorded_rows=None,
        transfer=transfer,
    )

    assert found == counted
    assert transfer.frame_bytes == (0 if past_budget else location.size_bytes)


def test_the_backfill_leaves_a_version_whose_frame_names_one_reporter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    _without_reporter_warnings(rig, spec_id, minted["content_version"])
    before = _stored_warnings(rig, spec_id, minted["content_version"])

    counts = _backfilled(rig, dry_run=False, capsys=capsys, overlapping=frozenset({_NORTH}))

    assert (counts["added"], counts["unchanged"]) == (0, 1)
    assert _stored_warnings(rig, spec_id, minted["content_version"]) == before


@pytest.mark.parametrize(
    ("budget", "gone", "outcome"),
    [
        pytest.param(1, False, "past_decode_budget", id="past-the-decode-budget"),
        pytest.param(1 << 30, True, "frame_gone", id="no-tier-holds-the-frame"),
    ],
)
def test_the_backfill_logs_and_leaves_a_version_it_cannot_read(
    budget: int, gone: bool, outcome: str, capsys: pytest.CaptureFixture[str]
) -> None:
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    content_version = minted["content_version"]
    _without_reporter_warnings(rig, spec_id, content_version)
    before = _stored_warnings(rig, spec_id, content_version)
    if gone:
        rig.artifacts._objects.clear()

    capsys.readouterr()
    assert (
        run_backfill_reporters_combined(
            store=rig.store,
            artifact_store=rig.artifacts,
            overlapping=overlapping_reporters(_ledger_code_index(_APART, absent_zero=True)),
            budget=budget,
            dry_run=False,
        )
        == 0
    )

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [
        (line["severity"], line["content_version"], line["outcome"])
        for line in lines
        if line.get("event") == "datasets_reporters_combined_backfill_left"
    ] == [("WARNING", content_version, outcome)]
    assert _stored_warnings(rig, spec_id, content_version) == before


class TestReporterAgreement:
    read_verdict = staticmethod(_card_verdict)

    @pytest.mark.parametrize(
        ("declared", "absent_zero", "options", "pre_code", "verdict"),
        [
            pytest.param(_APART, True, {}, False, _COMBINED_TWO, id="raw-two-reporters"),
            pytest.param(_APART_SOLO, True, {}, False, [], id="raw-one-reporter"),
            pytest.param(
                _TWO_MEMBERS,
                False,
                _SUM,
                False,
                [("reporters_summed", None)],
                id="collapse-sums-two",
            ),
            pytest.param(_APART, True, _SUM, False, _COMBINED_TWO, id="collapse-keeps-them-apart"),
            pytest.param(_APART, True, {}, True, [], id="stored-before-the-count"),
        ],
    )
    def test_every_read_of_a_version_states_the_verdict_it_stores(
        self,
        declared: _Declared,
        absent_zero: bool,
        options: dict,
        pre_code: bool,
        verdict: list[tuple[str, int | None]],
    ) -> None:
        """The mint's manifest, the snapshot door, the description door and the record beside a
        card's frame state one reporter verdict, the version's stored one, and the two doors fetch
        no frame. A collapse states its own verdict, never the raw version's: the sum of two
        reporters warns `reporters_summed` alone. A version stored before versions counted their
        reporters states none on every read until the backfill runs."""
        spec_id, sidecar = _ledger_spec(
            recipients=(_RECIPIENT, _SECOND_RECIPIENT) if absent_zero else (_RECIPIENT,)
        )
        rig = _rig(declared, absent_zero=absent_zero)
        minted = mint_record(
            rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False, **options}
        )
        if pre_code:
            _without_reporter_warnings(rig, spec_id, minted["content_version"])
        else:
            assert _manifest_verdict(minted["warnings"]) == verdict

        assert self.read_verdict(rig, spec_id, minted["content_version"]) == verdict

    @pytest.mark.parametrize(
        "combined_first", [True, False], ids=["combined-first", "summed-first"]
    )
    def test_a_version_storing_both_reporter_codes_states_reporters_summed_on_every_read(
        self,
        combined_first: bool,
    ) -> None:
        """An older revision's collapse copies its base's `reporters_combined` beside the
        `reporters_summed` its own sum raises. `reporters_summed` says a value adds several
        reporters, which `reporters_combined` says no value does, so every read states the sum's
        verdict alone, in whichever order the row stores the two."""
        spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT,))
        rig = _rig(_TWO_MEMBERS, absent_zero=False)
        minted = mint_record(
            rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False, **_SUM}
        )
        content_version = minted["content_version"]
        warnings, _body = _stored_warnings(rig, spec_id, content_version)
        (summed,) = [w for w in warnings if w["code"] == "reporters_summed"]
        combined = {
            "code": "reporters_combined",
            "severity": "warn",
            "message": reporters_combined_message(2),
            "reporting_organisation_count": 2,
        }
        others = [w for w in warnings if w["code"] not in _REPORTER_CODES]
        pair = [combined, summed] if combined_first else [summed, combined]
        _store_warnings(
            rig, spec_id, content_version, [*others, *pair], policy_key=_rig_policy(rig)
        )

        assert self.read_verdict(rig, spec_id, content_version) == [("reporters_summed", None)]

    @pytest.mark.parametrize(
        ("declared", "recipients", "options", "verdict"),
        [
            pytest.param(
                _APART, (_RECIPIENT, _SECOND_RECIPIENT), {}, [("reporters_combined", 2)], id="raw"
            ),
        ],
    )
    def test_the_backfill_gives_a_version_stored_before_the_count_what_a_fresh_mint_stores(
        self,
        declared: _Declared,
        recipients: tuple[str, ...],
        options: dict,
        verdict: list[tuple[str, int | None]],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A mint stamps the row with the policy it counted under. A dry run of a row stored with
        no stamp counts it, reports the bytes and rows of the frame it reads, and writes nothing.
        The run writes, in the column and the body, the warnings a fresh mint of the same frame
        stores, and the policy stamp, after which every read states what it states for a fresh
        mint, and a second run selects nothing."""
        spec_id, sidecar = _ledger_spec(recipients=recipients)
        rig = _rig(declared, absent_zero=True)
        minted = mint_record(
            rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False, **options}
        )
        content_version = minted["content_version"]
        fresh = copy.deepcopy(_stored_warnings(rig, spec_id, content_version))
        assert _reporter_codes(fresh[0]) == verdict
        assert _policy_stamp(rig, spec_id, content_version) == _rig_policy(rig)
        fresh_reads = self.read_verdict(rig, spec_id, content_version)
        _without_reporter_warnings(rig, spec_id, content_version)
        before = _stored_warnings(rig, spec_id, content_version)
        location = stored_frame_location(
            LiveSnapshotReader(
                store=rig.store, facts_stamp=EVERY_FACTS_ROW
            ).read_artifact_locations(spec_id, content_version)
        )
        assert location is not None

        dry = _backfilled(rig, dry_run=True, capsys=capsys)
        assert dry["added"] == 1
        assert (dry["frame_bytes"], dry["frame_rows"]) == (location.size_bytes, len(recipients))
        assert _stored_warnings(rig, spec_id, content_version) == before
        assert _policy_stamp(rig, spec_id, content_version) is None

        run = _backfilled(rig, dry_run=False, capsys=capsys)
        assert run["added"] == 1
        assert _stored_warnings(rig, spec_id, content_version) == fresh
        assert _policy_stamp(rig, spec_id, content_version) == _rig_policy(rig)
        assert self.read_verdict(rig, spec_id, content_version) == fresh_reads

        again = _backfilled(rig, dry_run=False, capsys=capsys)
        assert (again["added"], again["unchanged"], again["frame_bytes"]) == (0, 0, 0)
