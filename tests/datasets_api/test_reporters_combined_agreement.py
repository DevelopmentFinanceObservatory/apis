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
from dataclasses import dataclass
from typing import Any, cast

import pytest

from artifact_store import LiveArtifactInventory, Tier
from assembler.ports import FrameRef
from dataset_store.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from datasets_api.description_store import LiveDescriptionStore
from datasets_api.maintenance import run_backfill_reporters_combined
from datasets_api.reporter_counts import overlapping_reporters
from presentation_store.frame_store import LiveFrameStore
from spec_registry.reader import LiveSpecReader
from tests.description._kit import validate_description
from tests.presentation_store.test_frame_store_composition import _NoOpReferenceWriter

from ._version_record_store import FakeVersionRecordDatasetStore
from .test_serve_groupby_collapse import (
    _APART,
    _APART_SOLO,
    _RECIPIENT,
    _SECOND_RECIPIENT,
    _TWO_MEMBERS,
    _Declared,
    _ledger_client,
    _ledger_code_index,
    _ledger_spec,
    _mint,
)
from .test_snapshot_lifecycle import _InventoryRecordingArtifactStore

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
    client: Any
    store: FakeVersionRecordDatasetStore
    artifacts: _RefusingReads
    declared: _Declared
    absent_zero: bool


def _rig(declared: _Declared, *, absent_zero: bool) -> _Rig:
    store = FakeVersionRecordDatasetStore()
    artifacts = _RefusingReads(inventory=LiveArtifactInventory(store=store))
    client = _ledger_client(
        declared=declared,
        absent_zero=absent_zero,
        version_store=store,
        artifact_store=artifacts,
        description_store=LiveDescriptionStore(store=store),
    )
    return _Rig(client, store, artifacts, declared, absent_zero)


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


def _read_everywhere(rig: _Rig, spec_id: str, content_version: str) -> list[Any]:
    """The reporter verdict of the version at the snapshot door, the description door and the
    version record beside a card's frame, the first two with every frame read refused, and the
    served description checked against the kit's schema and structure rules."""
    rig.artifacts.refusing = True
    try:
        snapshot = rig.client.get(f"/api/datasets/{spec_id}/{content_version}")
        described = rig.client.get(f"/api/datasets/{spec_id}/{content_version}/description")
    finally:
        rig.artifacts.refusing = False
    assert snapshot.status_code == 200, snapshot.text
    assert described.status_code == 200, described.text
    validate_description(described.json())
    card = LiveFrameStore(
        snapshots=LiveSnapshotReader(store=rig.store, facts_stamp=EVERY_FACTS_ROW),
        artifacts=rig.artifacts,
        graph=None,
        reference_writer=_NoOpReferenceWriter(),
        allowances=None,
        spec_reader=LiveSpecReader(store=rig.store),
        description_reader=LiveDescriptionStore(store=rig.store),
        code_index=_ledger_code_index(rig.declared, absent_zero=rig.absent_zero),
    ).load(frame_ref=FrameRef(spec_id=spec_id, content_version=content_version))
    record = card.description_record
    assert record is not None and record.caveats is not None
    return [
        _manifest_verdict(snapshot.json()["warnings"]),
        _caveat_verdict(described.json()["caveats"]),
        _caveat_verdict([caveat.model_dump(mode="json") for caveat in record.caveats]),
    ]


def _without_reporter_warnings(rig: _Rig, spec_id: str, content_version: str) -> None:
    """Rewrite the version row as an image that counted no reporters stored it."""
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
            if warning["code"] != "reporters_combined"
        ]
        body = cast("dict", row["immutable_body"])
        body = {
            **body,
            "warnings": [w for w in body["warnings"] if w["code"] != "reporters_combined"],
        }
        tx.execute(
            "UPDATE datasets.version_record SET warnings = %s, immutable_body = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (json.dumps(kept), json.dumps(body), spec_id, content_version),
        )


_COMBINED_TWO = [("reporters_combined", 2)]


@pytest.mark.parametrize(
    ("declared", "absent_zero", "options", "pre_code", "verdict"),
    [
        pytest.param(_APART, True, {}, False, _COMBINED_TWO, id="raw-two-reporters"),
        pytest.param(_APART_SOLO, True, {}, False, [], id="raw-one-reporter"),
        pytest.param(
            _TWO_MEMBERS, False, _SUM, False, [("reporters_summed", None)], id="collapse-sums-two"
        ),
        pytest.param(_APART, True, _SUM, False, _COMBINED_TWO, id="collapse-keeps-them-apart"),
        pytest.param(_APART, True, {}, True, [], id="stored-before-the-count"),
    ],
)
def test_every_read_of_a_version_states_the_verdict_it_stores(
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
    minted = _mint(
        rig.client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False, **options}
    )
    if pre_code:
        _without_reporter_warnings(rig, spec_id, minted["content_version"])
    else:
        assert _manifest_verdict(minted["warnings"]) == verdict

    assert _read_everywhere(rig, spec_id, minted["content_version"]) == [verdict] * 3


def _backfilled(rig: _Rig, *, dry_run: bool, capsys: pytest.CaptureFixture[str]) -> dict:
    capsys.readouterr()
    assert (
        run_backfill_reporters_combined(
            store=rig.store,
            artifact_store=rig.artifacts,
            overlapping=overlapping_reporters(
                _ledger_code_index(rig.declared, absent_zero=rig.absent_zero)
            ),
            budget=1 << 30,
            dry_run=dry_run,
        )
        == 0
    )
    [counts] = [
        line
        for line in map(json.loads, capsys.readouterr().out.splitlines())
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


@pytest.mark.parametrize("options", [{}, _SUM], ids=["raw", "collapse"])
def test_the_backfill_gives_a_version_stored_before_the_count_what_a_fresh_mint_stores(
    options: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run counts the row and writes nothing. The run writes, in the column and the
    body, the warnings a fresh mint of the same frame stores, after which every read states
    what it states for a fresh mint. A second run changes nothing. A version of one reporter
    is counted and left."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = _mint(
        rig.client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False, **options}
    )
    content_version = minted["content_version"]
    fresh = copy.deepcopy(_stored_warnings(rig, spec_id, content_version))
    fresh_reads = _read_everywhere(rig, spec_id, content_version)
    _without_reporter_warnings(rig, spec_id, content_version)
    before = _stored_warnings(rig, spec_id, content_version)

    dry = _backfilled(rig, dry_run=True, capsys=capsys)
    assert (dry["combined"], dry["under_two"]) == (1, 0)
    assert _stored_warnings(rig, spec_id, content_version) == before

    run = _backfilled(rig, dry_run=False, capsys=capsys)
    assert run["combined"] == 1
    assert _stored_warnings(rig, spec_id, content_version) == fresh
    assert _read_everywhere(rig, spec_id, content_version) == fresh_reads == [_COMBINED_TWO] * 3

    again = _backfilled(rig, dry_run=False, capsys=capsys)
    assert (again["combined"], again["under_two"], again["failed"]) == (0, 0, 0)


def test_the_backfill_leaves_a_version_whose_frame_names_one_reporter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART, absent_zero=True)
    minted = _mint(rig.client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    _without_reporter_warnings(rig, spec_id, minted["content_version"])
    before = _stored_warnings(rig, spec_id, minted["content_version"])
    # A policy naming one of the two reporters.
    (one, *_rest) = sorted(overlapping_reporters(_ledger_code_index(_APART, absent_zero=True)))

    capsys.readouterr()
    assert (
        run_backfill_reporters_combined(
            store=rig.store,
            artifact_store=rig.artifacts,
            overlapping=frozenset({one}),
            budget=1 << 30,
            dry_run=False,
        )
        == 0
    )

    [counts] = [
        line
        for line in map(json.loads, capsys.readouterr().out.splitlines())
        if line.get("event") == "datasets_reporters_combined_backfilled"
    ]
    assert (counts["combined"], counts["under_two"]) == (0, 1)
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
    minted = _mint(rig.client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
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
