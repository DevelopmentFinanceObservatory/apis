"""`datasets-maintenance remint-card-descriptions --all` revises the cards whose descriptions
carry words today's composer no longer writes.

It selects every card whose head revision includes a description. A dry run lists each card that
would change with its old and new words and writes nothing. An apply revises it through the
owner's revise path, so its description carries today's words. A card already issued with
today's words is unchanged, and a second run revises nothing.

Each stale record here lacks a fixed value the fresh one has, which words its title differently,
as a change of the composer does.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, cast

import pytest

from dfo_apis.maintenance.card_descriptions import run_remint_card_descriptions
from dfo_apis.maintenance.cli import main
from dfo_apis.presentation.store import revisions
from dfo_apis.presentation.store.revisions import LivePresentationStore
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.assembler.core.ports import EditConflict, FrameRef, ResolvedFrame
from dfo_data_tools.assembler.pipeline.write import changed_members
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
from dfo_data_tools.description.records.facts import DescriptionRecord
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


def _stale(record: DescriptionRecord) -> DescriptionRecord:
    """`record` without the value its title names last, and titled at mint without it."""
    assert record.variables is not None
    return record.model_copy(
        update={
            "variables": record.variables.model_copy(update={"fixed": []}),
            "evidence": record.evidence.model_copy(update={"title": _STALE_TITLE}),
        }
    )


@dataclasses.dataclass
class _World:
    frame_store: FakeFrameStore
    presentation: DatasetStore
    revision_store: LivePresentationStore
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
        """Serve `frame` with `record` from the frame store."""
        self.frame_store.put(
            resolved_frame=dataclasses.replace(described_frame(frame, record), **fields)
        )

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
        failing: int = 0,
    ) -> list[dict[str, Any]]:
        capsys.readouterr()
        failed = run_remint_card_descriptions(
            presentation=self.presentation,
            revision_store=self.revision_store,
            frame_store=self.frame_store,
            release_registry=self.release_registry,
            vocabulary_source=vocabulary_source(todays_vocabulary()),
            apply=apply,
        )
        assert failed == failing
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.fixture
def world(release_registry) -> _World:
    """Four cards. Three were issued from stale records: one over the malaria version, one over a
    quotient computed from it and one over another version. The fourth, over the malaria
    version, was issued from today's record."""
    # The fake answers the statements the live store issues.
    presentation = cast("DatasetStore", FakePresentationStore())
    world = _World(
        frame_store=FakeFrameStore(),
        presentation=presentation,
        revision_store=LivePresentationStore(store=presentation, check=none_withdrawn),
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
    world.cards["other"] = world.write(other)

    world.hold(malaria, fresh_malaria)
    world.hold(other, description_record(other))
    world.hold(
        quotient,
        quotient_record(quotient),
        input_records=(fresh_malaria, gni),
        labels=quotient_labels,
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
        key_digest("component", world.cards[name]) for name in ("malaria", "quotient", "other")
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


def test_an_apply_revises_the_stale_cards_to_todays_records_and_a_second_run_revises_none(
    world: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {name: world.head(name) for name in world.cards}
    assert _input_labels(before["quotient"])[0] == _STALE_INPUT

    lines = world.run(capsys, apply=True)

    events = {line["component_digest"]: line["event"] for line in lines[:-1]}
    assert events == {
        key_digest("component", card): "presentation_card_remint_unchanged"
        if name == "fresh"
        else "presentation_card_reminted"
        for name, card in world.cards.items()
    }
    after = {name: world.head(name) for name in world.cards}
    assert after["malaria"]["revision"] == 2
    assert after["malaria"]["title"] == before["fresh"]["title"]
    assert not after["malaria"]["title"].startswith(f"{_STALE_TITLE},")
    assert after["quotient"]["revision"] == 2
    assert _input_labels(after["quotient"])[0] == _FRESH_INPUT
    assert after["other"]["revision"] == 2
    assert after["other"]["title"] != before["other"]["title"]
    assert after["fresh"] == before["fresh"], "issued from today's record"

    again = world.run(capsys, apply=True)
    assert {line["event"] for line in again[:-1]} == {"presentation_card_remint_unchanged"}
    counts = ("selected", "revised", "unchanged")
    assert {key: again[-1][key] for key in counts} == {"selected": 4, "revised": 0, "unchanged": 4}
    assert {name: world.head(name) for name in world.cards} == after


def test_the_command_refuses_a_run_that_does_not_name_all(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as refused:
        main(["remint-card-descriptions", "--apply"])

    assert refused.value.code == 2
    assert "--all" in capsys.readouterr().err


def test_a_card_moved_during_the_run_fails_without_its_id(
    world: _World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def moved(_tx: object, component_id: str) -> None:
        raise EditConflict(f"{component_id!r} is edited at /v2/components/mapped")

    monkeypatch.setattr(revisions, "guard_legacy_write", moved)

    lines = world.run(capsys, apply=True, failing=4)

    failed = [line for line in lines if line["event"] == "presentation_card_remint_failed"]
    assert {line["component_digest"] for line in failed} == {
        key_digest("component", card) for card in world.cards.values()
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
