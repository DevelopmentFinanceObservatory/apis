"""A refusal that asks for a choice lists one ready request per choice
(`NoData.options`), and each request posted back unchanged through the parsed door does
not refuse with the same reason again.

Every round trip runs the composed search app in process over offline doubles. The
"fertility rate"/"Kenya" texts match the recorded LLM fixtures. The role-bearing cases
elect their one shape through a scripted bind."""

from __future__ import annotations

import asyncio
import contextlib
import time

import pytest

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ParsedPart,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import ProvenanceRow, SourceRef
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from search.engine.entry import dataset_resubmit, placeholder_replay
from search.engine.entry.params import EntryParams
from search.engine.events import DoneEvent
from search.engine.region.result import RegionResult
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._reading import entity, target
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


FERTILITY = "fertility rate"
COD = "country/COD"
COG = "country/COG"
_FERTILITY_SV = "FertilityRate_Person_Female"
FLOW_SV = "TESTFIXTURE/ChoiceOptions/Flow"
_PLACES = {
    "Norway": "country/NOR",
    "Kenya": "country/KEN",
    "Uganda": "country/UGA",
    "Rwanda": "country/RWA",
    "European Union": "EuropeanUnion",
}

# A flow StatVar declaring a creditor and a debtor role.
FLOW_NODE = {
    "label": "Test flow",
    "arcs": {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {"nodes": [{"dcid": "creditor"}, {"dcid": "debtor"}]},
    },
}


class ShapeZeroLLM:
    """Elects shape 0 with no bindings, for the unrecorded role-bearing fixture."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


class _ReadingLLM(ShapeZeroLLM):
    """Reads every query as `variable` over `entities`, and elects shape 0 with no
    bindings."""

    def __init__(self, variable: str, *entities: dict) -> None:
        self.variable = variable
        self.entities = list(entities)

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            reading = Target.model_validate(
                target(measures=[self.variable], entities=self.entities)
            )
            return reading, None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def _congo_reading_llm(words: str) -> _ReadingLLM:
    """Reads every query as the fertility rate of the place the query names by `words`."""
    return _ReadingLLM(FERTILITY, entity(words))


def _asked(no_data: dict) -> set[str]:
    """The request words a refusal asks the caller to choose or correct."""
    groups = [*(no_data.get("ambiguous_sources") or ()), *(no_data.get("ambiguous_entities") or ())]
    return {
        *(group["text"] for group in groups),
        *(no_data.get("entity_terms") or ()),
        *(no_data.get("source_terms") or ()),
    }


_DRC = "Democratic Republic of the Congo"
_ROC = "Republic of the Congo"
_IBRD = "InternationalBankForReconstructionAndDevelopment"
_IDA = "InternationalDevelopmentAssociation"
# "World Bank" names both of its lending arms.
_WORLD_BANK = entity("World Bank")


def _posted(option: dict) -> list[dict]:
    """The entity rows an option posts."""
    return option["data_query"]["parts"][0]["entities"]


def _congo_rows(rows: list[dict]) -> list[tuple[str, str | None, str | None]]:
    """The words, name and direction of each Congo row of `rows`."""
    return [
        (row["text"], row.get("name"), row.get("role_text"))
        for row in rows
        if row["text"] == "Congo"
    ]


def _pins(option: dict) -> list[tuple[str | None, str | None]]:
    """The direction and pinned dcid of each entity row an option posts."""
    return [
        (row.get("role_text"), row.get("dcid"))
        for row in option["data_query"]["parts"][0]["entities"]
    ]


# What a placeholder restates as a stub (C138): the outcome's own payload and the sentence
# rendered from it, the timing of the rebuild, and the refs of rows the region bound.
_STUB_FIELDS = frozenset(
    {"no_data", "unsupported", "rendered_sentence", "sentence_plan", "timing_ms", "entity_refs"}
)


def _entities(*names: str, role_text: str | None = None) -> list[dict]:
    return [
        {"text": name} if role_text is None else {"text": name, "role_text": role_text}
        for name in names
    ]


class _Closable:
    """Answers as `inner` until `closed`, then refuses every model call and counts it."""

    def __init__(self, inner: FakeLLM | ShapeZeroLLM) -> None:
        self.inner = inner
        self.closed = False
        self.calls = 0

    async def generate_structured(self, *, prompt, system, schema):
        if self.closed:
            self.calls += 1
            raise AssertionError(f"a model call after the first answer: {schema.__name__}")
        return await self.inner.generate_structured(prompt=prompt, system=system, schema=schema)


_KENYA_FERTILITY = {"variable_text": FERTILITY, "entities": [{"text": "Kenya"}]}
_SHARED_TABLES = "Shared Tables"


def _shared_tables_catalogue():
    """Two publishers' tables sharing one name, so the name refuses source_ambiguous."""
    rows = [
        ProvenanceRow(
            id=f"dc/base/{publisher}Tables",
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher}", label=publisher),
            name=_SHARED_TABLES,
            url="https://example.org",
        )
        for publisher in ("Alpha", "Beta")
    ]
    service = fake_catalogue_service(FakeCatalogue(provenances={row.id: row for row in rows}))
    return catalogue_service_module.singleton.poisoned_for_test(service)


# Each option kind's first answer: the client over a closable model, the request, and the
# fields a rebuilt part states afresh. A choice kind rebuilt from its posted facts binds no
# place, so it states no entity refs (C141a).


def _rebuilt_as(part: dict, reason: str) -> dict:
    """`part` as a rebuild states it: its timing aside, and for a choice kind rebuilt from
    its facts, its entity refs aside."""
    stated_afresh = {"timing_ms", *(("entity_refs",) if reason in _CHOICE_KINDS else ())}
    return {key: value for key, value in part.items() if key not in stated_afresh}


_CHOICE_KINDS = frozenset({"unit_not_resolved", "role_not_resolved"})


# A raw-text case answers one part, and the role sibling names no source, so only these
# cases have a sibling listing a source request.
_SOURCE_LISTING_CASES = ("entity-parsed", "currency-parsed", "source-parsed")


def _stubbed(part: dict, reason: str) -> None:
    """Assert `part` is the bare stub of `reason`: no options and no entity refs."""
    assert part["no_data"]["reason"] == reason
    assert not part["no_data"].get("options")
    assert part["entity_refs"] == []


def _with_form(entry: dict, form: dict) -> dict:
    return {**entry, "form": form}


def _replay_region(reason: str, *, degraded: bool) -> RegionResult:
    return RegionResult(
        variable_text=FERTILITY,
        status="no_data",
        specs=(),
        no_data_reason=reason,
        warnings=(),
        timing_by_step={},
        degraded=degraded,
    )


@pytest.mark.parametrize(
    ("reach", "degraded"), [(True, False), (False, True)], ids=["reached", "degraded"]
)
def test_a_replay_that_called_the_model_or_read_degraded_restates_the_stub(
    reach, degraded, monkeypatch: pytest.MonkeyPatch
):
    """Each guard alone stubs a replay: one whose leg called the model, though the leg
    then refused for the entry's own reason, and one whose read degraded."""
    entry = ResubmitPlaceholderEntry(
        variable_text=FERTILITY,
        status="no_data",
        reason="entity_ambiguous",
        form=ParsedPart.model_validate(
            {"variable_text": FERTILITY, "entities": [{"text": "Congo"}]}
        ),
    )

    async def resolved(entries, *, binder, **_kwargs):
        if reach:
            with contextlib.suppress(Exception):
                await binder.bind(None, llm=None)
        ((index, _),) = entries
        return {index: _replay_region("entity_ambiguous", degraded=degraded)}

    monkeypatch.setattr(placeholder_replay, "resolve_parsed_entries", resolved)
    clients = dict.fromkeys(
        (
            "graph",
            "resolver",
            "admission",
            "sdmx",
            "materialise_graph",
            "materialise_sdmx",
            "rate_cache",
            "population_memo",
            "place_options_pool",
            "coverage",
        )
    )
    rebuilt = asyncio.run(
        placeholder_replay.replayed_regions(
            [(0, entry)], identity_version="spec1", pac=False, deadline=0.0, **clients
        )
    )
    assert rebuilt.regions == {}
    # A stub that stands on a degraded read is lost; one whose leg reached the model is not.
    assert rebuilt.lost == (frozenset({0}) if degraded else frozenset())


def _done_after_replay(outcome, monkeypatch: pytest.MonkeyPatch) -> DoneEvent:
    """The `DoneEvent` of a click posting one entity_ambiguous placeholder whose form's
    replay gives `outcome`: an exception it raises, or the region it returns."""

    async def replayed(entries, **_kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        ((index, _),) = entries
        return {index: outcome}

    monkeypatch.setattr(placeholder_replay, "resolve_parsed_entries", replayed)
    entry = ResubmitPlaceholderEntry(
        variable_text=FERTILITY,
        status="no_data",
        reason="entity_ambiguous",
        form=ParsedPart.model_validate(
            {"variable_text": FERTILITY, "entities": [{"text": "Congo"}]}
        ),
    )
    graph = FakeGraph()
    params = EntryParams(
        identity_version="spec1",
        deadline=time.monotonic() + 30,
        max_candidates=5,
        pac=False,
        stream_option_coverage=False,
        include_option_coverage=False,
        stream_observations=False,
        include_observations=False,
        include_skills=False,
        skills_index=None,
        coverage=empty_coverage_snapshot(),
        binder=GeminiBinder(),
    )

    async def drain() -> list[DoneEvent]:
        async with scoped_concurrency():
            events = dataset_resubmit.handle(
                DatasetResubmitInput(entries=[entry]),
                graph=graph,
                resolver=make_resolver(graph),
                admission=Admission(graph=graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                materialise_graph=None,
                materialise_sdmx=None,
                start_ms=0,
                params=params,
            )
            return [event async for event in events if isinstance(event, DoneEvent)]

    (done,) = asyncio.run(drain())
    return done


@pytest.mark.parametrize(
    ("outcome", "degraded"),
    [
        (TimeoutError("the replay ran past the deadline"), True),
        (_replay_region("entity_not_resolved", degraded=False), False),
    ],
    ids=["timed-out", "reason-mismatch"],
)
def test_a_stub_standing_on_a_failed_replay_marks_the_leg_degraded(
    outcome, degraded, monkeypatch: pytest.MonkeyPatch
):
    """A replay that ran out of time leaves a stub a later read may not repeat, so the
    click reports a degraded leg and no cache stores it; a replay that refused for another
    reason is deterministic, and its stub stays cacheable."""
    assert _done_after_replay(outcome, monkeypatch).degraded_leg is degraded


def test_the_replay_budget_ends_at_the_first_form_past_it(monkeypatch: pytest.MonkeyPatch):
    """The budget keeps forms in entry order up to the first that would pass it: a smaller
    form after that one is not replayed either."""
    monkeypatch.setattr(placeholder_replay.settings(), "max_entities", 2)

    def placeholder(*names: str) -> ResubmitPlaceholderEntry:
        return ResubmitPlaceholderEntry(
            variable_text=FERTILITY,
            status="no_data",
            reason="entity_ambiguous",
            form=ParsedPart.model_validate(
                {"variable_text": FERTILITY, "entities": [{"text": name} for name in names]}
            ),
        )

    entries = [
        (0, placeholder("Congo")),
        (1, placeholder("Kenya", "Norway")),
        (2, placeholder("Congo")),
    ]
    assert [index for index, _ in placeholder_replay.within_budget(entries)] == [0]
