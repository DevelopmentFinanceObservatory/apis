"""`datasets-maintenance remint-card-descriptions` revises the cards composed from a record
`backfill-within-sets` filled a set in, whose descriptions still carry the old words.

A card's head revision is selected when the record of its frame's version, or a record of an
input of its computed version, holds a `within_set` fill with basis `backfill`, whenever the
card was written. A dry run lists each card that would change with its old and new words and
writes nothing; an apply revises it through the owner's revise path, so its description names
today's records. A card written after the fill from a record a Presentation instance cached
before it is revised too; one written after the fill from today's record is selected and
unchanged. A card over a record the backfill never filled keeps its head, even where its
record now words it differently, and a second run revises nothing.

Each fresh record here adds the fixed value a stale one lacks, standing in for the set a
record written before sets were recorded leaves out: either rewords the title a card's
citation and a computed card's input labels carry.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
from collections.abc import Sequence
from typing import Any, cast

import pytest

from dfo_apis.maintenance.descriptions import run_remint_card_descriptions
from dfo_apis.presentation.store import revisions
from dfo_apis.presentation.store.revisions import LivePresentationStore
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.assembler.core.ports import EditConflict, FrameRef, ResolvedFrame
from dfo_data_tools.assembler.pipeline.write import changed_members
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
from dfo_data_tools.description.records.facts import DescriptionRecord, LateField
from dfo_data_tools.platform.telemetry.job_output import key_digest
from tests.apis.presentation.store.conftest import FakePresentationStore, none_withdrawn
from tests.data_tools.assembler.mint.test_accept_card_descriptions import (
    computed_frame,
    described_frame,
    description_record,
    input_records,
    malaria_frame,
    member_intent,
    quotient_record,
    todays_vocabulary,
    vocabulary_source,
    write,
)

_OTHER = FrameRef(spec_id="spec_" + "7" * 32, content_version="cv_" + "8" * 32)
_STALE_TITLE = "Malaria grants"
"""The title a stale record's mint composed, which a card over its version falls back to."""
_STALE_INPUT = "Malaria grant disbursements"
_FRESH_INPUT = "Malaria grant disbursements for disbursement"


class _Descriptions:
    """The description records Datasets holds, by `(id, content_version)`."""

    def __init__(self) -> None:
        self.records: dict[tuple[str, str], DescriptionRecord] = {}

    def put(self, record: DescriptionRecord) -> None:
        self.records[(record.id, record.content_version)] = record

    def read_description(self, *, id: str, content_version: str) -> DescriptionRecord | None:
        return self.records.get((id, content_version))

    def read_descriptions(
        self, *, versions: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], DescriptionRecord]:
        return {version: self.records[version] for version in versions if version in self.records}


def _stale(record: DescriptionRecord) -> DescriptionRecord:
    """`record` as written before the backfill: without the value its title names last, and
    titled at mint without it."""
    assert record.variables is not None
    return record.model_copy(
        update={
            "variables": record.variables.model_copy(update={"fixed": []}),
            "evidence": record.evidence.model_copy(update={"title": _STALE_TITLE}),
        }
    )


def _filled(record: DescriptionRecord, *, at: datetime.datetime) -> DescriptionRecord:
    """`record` once `backfill-within-sets --apply` filled the set of its first dimension."""
    return record.model_copy(
        update={
            "late_fields": [
                LateField(field="variables.dimensions.0.within_set", arrived=at, basis="backfill")
            ]
        }
    )


@dataclasses.dataclass
class _World:
    frame_store: FakeFrameStore
    presentation: DatasetStore
    revision_store: LivePresentationStore
    descriptions: _Descriptions
    release_registry: Any
    cards: dict[str, str]

    def write(self, frame: ResolvedFrame, **fields: object) -> str:
        return write(
            member_intent(frame, "line_chart", **fields),
            vocabulary=todays_vocabulary(),
            frame_store=self.frame_store,
            revision_store=self.revision_store,
            release_registry=self.release_registry,
        ).component_id

    def hold(self, frame: ResolvedFrame, record: DescriptionRecord, **fields: Any) -> None:
        """Serve `frame` with `record` from the frame store and Datasets alike."""
        self.frame_store.put(
            resolved_frame=dataclasses.replace(described_frame(frame, record), **fields)
        )
        self.descriptions.put(record)

    def head(self, name: str) -> dict[str, Any]:
        record = self.revision_store.read_current(component_id=self.cards[name])
        assert record is not None
        description = cast("dict[str, Any]", record.resolved_payload["description"])
        return {"revision": record.revision, **description}

    def run(
        self,
        capsys: pytest.CaptureFixture[str],
        *,
        apply: bool,
        every: bool = False,
        failing: int = 0,
    ) -> list[dict[str, Any]]:
        capsys.readouterr()
        failed = run_remint_card_descriptions(
            presentation=self.presentation,
            revision_store=self.revision_store,
            frame_store=self.frame_store,
            release_registry=self.release_registry,
            vocabulary_source=vocabulary_source(todays_vocabulary()),
            descriptions=self.descriptions,
            apply=apply,
            every=every,
        )
        assert failed == failing
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.fixture
def world(release_registry) -> _World:
    """Five cards: one over the malaria version and one over a quotient computed from it, both
    issued before the backfill filled the malaria record; one over another version whose record
    was reworded with no fill; and two over the malaria version issued after the fill, one from
    the record a Presentation instance cached before it and one from today's record."""
    # The fake answers the statements the live store issues.
    presentation = cast("DatasetStore", FakePresentationStore())
    world = _World(
        frame_store=FakeFrameStore(),
        presentation=presentation,
        revision_store=LivePresentationStore(store=presentation, check=none_withdrawn),
        descriptions=_Descriptions(),
        release_registry=release_registry,
        cards={},
    )
    malaria, other, quotient = malaria_frame(), malaria_frame(frame_ref=_OTHER), computed_frame()
    fresh_malaria, gni = input_records()
    stale_malaria = _stale(fresh_malaria)
    quotient_labels = {
        **quotient.labels,
        "MalariaGrantDisbursements": "Malaria grant disbursements",
        "GNI": "Gross national income",
    }
    world.descriptions.put(gni)

    world.hold(malaria, stale_malaria)
    world.hold(other, _stale(description_record(other)))
    world.hold(
        quotient,
        quotient_record(quotient),
        input_records=(stale_malaria, gni),
        labels=quotient_labels,
    )
    world.cards["malaria"] = world.write(malaria)
    world.cards["quotient"] = world.write(quotient, title="Malaria grants per dollar of GNI")
    world.cards["setless"] = world.write(other)

    filled = _filled(fresh_malaria, at=datetime.datetime.now(datetime.UTC))
    world.descriptions.put(filled)
    world.cards["cached"] = world.write(malaria)
    world.hold(malaria, filled)
    world.hold(other, description_record(other))
    world.hold(
        quotient, quotient_record(quotient), input_records=(filled, gni), labels=quotient_labels
    )
    world.cards["fresh"] = world.write(malaria)
    return world


def _input_labels(description: dict[str, Any]) -> list[str]:
    return [source["label"] for source in description["sources"] if "content_version" in source]


def test_a_dry_run_lists_the_stale_cards_and_writes_nothing(
    world: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = world.run(capsys, apply=False)

    planned = {
        line["component_digest"]: line
        for line in lines[:-1]
        if line["event"] == "presentation_card_remint_planned"
    }
    assert set(planned) == {
        key_digest("component", world.cards[name]) for name in ("malaria", "quotient", "cached")
    }
    malaria = planned[key_digest("component", world.cards["malaria"])]
    assert malaria["event"] == "presentation_card_remint_planned"
    assert (malaria["revision"], malaria["new_revision"]) == (1, 2)
    assert malaria["old_title"].startswith(f"{_STALE_TITLE},")
    assert not malaria["new_title"].startswith(f"{_STALE_TITLE},")
    quotient = planned[key_digest("component", world.cards["quotient"])]
    assert quotient["old_title"] != quotient["new_title"]
    # Each line names the members the revision would change, and none of those that move on
    # every write.
    assert {"description.title", "description.cite.title"} <= set(malaria["changed"])
    assert {"description.sources", "description.cite.inputs"} <= set(quotient["changed"])
    counts = ("applied", "selected", "revised", "unchanged", "failed")
    assert {key: lines[-1][key] for key in counts} == {
        "applied": False,
        "selected": 4,
        "revised": 3,
        "unchanged": 1,
        "failed": 0,
    }
    assert {name: world.head(name)["revision"] for name in world.cards} == dict.fromkeys(
        world.cards, 1
    )


@pytest.mark.parametrize(
    ("every", "revised"),
    [
        pytest.param(False, {"malaria", "quotient", "cached"}, id="cards-over-filled-records"),
        pytest.param(
            True, {"malaria", "quotient", "cached", "setless"}, id="all-selects-every-card"
        ),
    ],
)
def test_an_apply_revises_the_stale_cards_to_todays_records_and_a_second_run_revises_none(
    world: _World, capsys: pytest.CaptureFixture[str], every: bool, revised: set[str]
) -> None:
    """`--all` also revises the card over a record reworded with no fill, as a composer
    change rewords every card's record."""
    before = {name: world.head(name) for name in world.cards}
    assert _input_labels(before["quotient"])[0] == _STALE_INPUT

    lines = world.run(capsys, apply=True, every=every)

    events = {line["component_digest"]: line["event"] for line in lines[:-1]}
    selected = {name for name in world.cards if every or name != "setless"}
    assert events == {
        key_digest("component", world.cards[name]): "presentation_card_reminted"
        if name in revised
        else "presentation_card_remint_unchanged"
        for name in selected
    }
    after = {name: world.head(name) for name in world.cards}
    assert before["cached"]["title"] == before["malaria"]["title"]
    for name in ("malaria", "cached"):
        assert after[name]["revision"] == 2
        assert after[name]["title"] == before["fresh"]["title"]
        assert not after[name]["title"].startswith(f"{_STALE_TITLE},")
    assert after["quotient"]["revision"] == 2
    assert _input_labels(after["quotient"])[0] == _FRESH_INPUT
    if every:
        assert after["setless"]["revision"] == 2
        assert after["setless"]["title"] != before["setless"]["title"]
    else:
        assert after["setless"] == before["setless"], "no fill reached the record it is drawn from"
    assert after["fresh"] == before["fresh"], "issued from today's record"

    again = world.run(capsys, apply=True, every=every)
    assert {line["event"] for line in again[:-1]} == {"presentation_card_remint_unchanged"}
    counts = ("selected", "revised", "unchanged")
    n = len(selected)
    assert {key: again[-1][key] for key in counts} == {"selected": n, "revised": 0, "unchanged": n}
    assert {name: world.head(name) for name in world.cards} == after


def test_a_card_moved_during_the_run_fails_without_its_id(
    world: _World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def moved(_tx: object, component_id: str) -> None:
        raise EditConflict(f"{component_id!r} is edited at /v2/components/mapped")

    monkeypatch.setattr(revisions, "guard_legacy_write", moved)

    lines = world.run(capsys, apply=True, failing=4)

    failed = [line for line in lines if line["event"] == "presentation_card_remint_failed"]
    assert {line["component_digest"] for line in failed} == {
        key_digest("component", card) for name, card in world.cards.items() if name != "setless"
    }
    assert {line["error"] for line in failed} == {"EditConflict"}
    assert not [card for card in world.cards.values() if card in json.dumps(lines)]


_HEAD = {
    "revision": 1,
    "provenance": {"generated_at": "2026-01-01T00:00:00Z", "execution_ref": "replay-a"},
    "description": {"title": "Old words", "built_from": {"vocabulary": 1}, "cite": {"revision": 1}},
}


@pytest.mark.parametrize(
    ("candidate", "changed"),
    [
        pytest.param(
            {
                "revision": 2,
                "provenance": {"generated_at": "2026-02-01T00:00:00Z", "execution_ref": "replay-a"},
                "description": {
                    "title": "Old words",
                    "built_from": {"vocabulary": 2},
                    "cite": {"revision": 2},
                },
            },
            (),
            id="only-what-moves-on-every-write",
        ),
        pytest.param(
            {**_HEAD, "description": {**_HEAD["description"], "title": "New words"}},
            ("description.title",),
            id="reworded",
        ),
        pytest.param(
            {**_HEAD, "provenance": {**_HEAD["provenance"], "execution_ref": "replay-b"}},
            ("provenance.execution_ref",),
            id="another-replay-key",
        ),
        pytest.param(
            {**_HEAD, "warnings": []},
            ("warnings",),
            id="a-member-the-head-lacks",
        ),
    ],
)
def test_changed_members_names_what_a_reader_would_see_change(
    candidate: dict[str, Any], changed: tuple[str, ...]
) -> None:
    assert changed_members(candidate, _HEAD) == changed


def test_a_head_with_no_replay_key_equals_any_candidate_s_key() -> None:
    head = {**_HEAD, "provenance": {**_HEAD["provenance"], "execution_ref": None}}

    assert changed_members(_HEAD, head) == ()
