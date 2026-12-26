"""The sources a part lists on the wire and the requests they post (`Part.sources`,
`sources.wire.with_sources`).

The offline tests read `test_minted_sources`' release and coverage: DAC2a's net and gross ODA
from the UK and France to Kenya, the CRS's basic nutrition and humanitarian disbursements,
and the FCDO's IATI disbursements to Kenya and Uganda, each in 2022 to 2025. The unit tests
build parts by hand and mint each from a fixed menu.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import typing
from collections.abc import Callable, Sequence
from datetime import date
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel

from dfo_apis.search.families.dataset_content import content_names
from dfo_apis.search.models.outcomes import (
    NoData,
)
from dfo_apis.search.models.parts.asked import (
    AskedExclusion,
    AskedOrganisation,
    PartAsked,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    MAX_PLACEHOLDER_WARNINGS,
    DatasetResubmitInput,
    OriginPublisher,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    PartOrigin,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitEntry,
    ResubmitIdentityEntry,
    ResubmitParsedEntry,
    ResubmitPlaceholderEntry,
    SourceMention,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Part,
    PartSource,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.spec.options import (
    FacetOptions,
    SlotOption,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import (
    collecting_definitions,
    collecting_offers,
    identity_spec_id,
    note_offers,
    unrecorded_spec_id,
)
from dfo_apis.search.models.terms.dataset_ref import dataset_refs, offered_fields, offered_refs
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityWindowRange,
)
from dfo_apis.search.reading.matches.exclusion_admission import (
    ExcludedSource,
    LeftOut,
)
from dfo_apis.search.runtime.config import settings as search_settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.v2.answer.projection import project, projection_context
from dfo_apis.v2.edits import public_base
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
    ProvenanceRow,
    SourceRef,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine import core as search_core
from search.engine import enrichment
from search.engine.asked import measure_id, noting_left_out_once
from search.engine.definition_rows import DefinitionRowsUnavailable, definitions_first
from search.engine.entry import exclusions, parsed_fields
from search.engine.entry.describe import DescribeEntry, DescribeInput, DescribeRequest
from search.engine.envelope import make_query_echo, now_ms
from search.engine.events import FacetOptionsEvent, ResponseEvent, serialize_sse
from search.engine.region import option_coverage, phase_election
from search.engine.region.result import RegionResult
from search.engine.response_cache_keys import from_bundle, from_entry, to_bundle, to_entry
from search.engine.sources import mint as mint_module
from search.engine.sources import wire as wire_module
from search.engine.sources.mint import GreyedSource, MintedSource, SourceOffer
from search.engine.sources.wire import with_sources
from search.engine.withheld_figures import withhold
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    make_request,
    observe_answer,
    offline_events,
    offline_resolve,
)
from tests.apis.search.support._held_loop import HeldLoop
from tests.apis.search.support._reading import entity
from tests.apis.search.test_iati_dataset import (
    CRS,
    CRS_DISBURSEMENTS,
    DAC2A,
    DAC2A_NET_ODA,
    FCDO,
    FCDO_PARTY,
    GBR,
    IATI,
    IATI_DISBURSEMENTS,
    KEN,
    UGA,
    DefaultSeatLLM,
    resolve,
    role_names,
)
from tests.apis.search.test_minted_sources import (
    DAC2A_GROSS_ODA,
    FACETS,
    IN_2024,
    LATEST,
    MEMBERS,
    TO_KENYA,
    YEARS,
    _coverage,  # noqa: F401  # autouse fixture
    _extender_release,  # noqa: F401  # autouse fixture
    asked_part,
    crs_humanitarian,
    dac2a,
    iati_disbursements,
    listing,  # noqa: F401  # fixture
    minted_graph,
)
from tests.apis.search.test_response_cache_flow import READER, _new_cache, make_scope
from tests.apis.v2.answer.conftest import unchecked_edits  # noqa: F401  # fixture
from tests.conftest import base_response, minimal_spec
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
    "unchecked_edits",
)

_DAC1 = "provenance/OECDDAC1"
_DAC2B = "provenance/OECDDAC2B"
_TO_UGANDA = entity("Uganda", "destination")


class _Rows:
    """A definition-row writer that knows the ids it is given to know and the ids it writes."""

    def __init__(self, *known: str) -> None:
        self.known = set(known)

    async def write(self, rows: Any) -> None:
        self.known |= set(rows)

    async def confirm(self, dataset_ids: Any) -> set[str]:
        return self.known & set(dataset_ids)


def _posted_json(request: DatasetResubmitInput) -> DatasetResubmitInput:
    """`request` as a client posts it: through JSON, which carries nothing a model holds beside
    its fields."""
    return DatasetResubmitInput.model_validate_json(request.model_dump_json(exclude_none=True))


def _respond(request: DatasetResubmitInput, rows: _Rows | None = None) -> list[Part]:
    """The parts the resolve entry point answers for `request`, offline, storing definition
    rows through `rows` when given."""
    response = offline_resolve(
        ResolveRequest(input=_posted_json(request), response_options=ResolveOptions()),
        definition_rows=rows,
        graph=minted_graph("ODA"),
        llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return list(response.parts)


def _definite(parts: Sequence[Part]) -> list[DefinitePart]:
    for part in parts:
        assert isinstance(part, DefinitePart), part
    return list(parts)  # type: ignore[arg-type]  # each asserted definite above


def _posted(*documents: dict) -> list[DefinitePart]:
    """The parts the dataset_resubmit door answers for one identity entry per document."""
    return _definite(
        _respond(
            DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text="aid", identity=BaseIdentity.model_validate(document)
                    )
                    for document in documents
                ]
            )
        )
    )


def _menu(part: Part) -> list[tuple[str, str, str, bool]]:
    """Each row's key, kind, status and whether it is current."""
    return [(row.key, row.kind, row.status, row.current) for row in part.sources]


def _row(part: Part, key: str) -> PartSource:
    (row,) = (row for row in part.sources if row.key == key)
    return row


def _minted(part: DefinitePart) -> dict[str, SourceOffer]:
    """The mint's offers for `part`, by dataset, from the origin its sources read."""
    asked = part.asked
    assert asked is not None
    origin = part.origin or PartOrigin(
        identity=part.spec.definition.identity,
        entity_groups=part.spec.resolved.entity_groups,
        assumptions=part.assumptions,
        asked=asked,
    )
    menu = mint_module.mint_sources(
        origin,
        identity_version="spec1",
        variable_text=part.variable_text or "",
        coverage=search_core.get_coverage_service().snapshot(),
    )
    return {row.dataset: row for row in menu if isinstance(row, SourceOffer)}


def _rows(part: Part) -> list[tuple[str, str, bool]]:
    """Each row's key, status and whether its measure differs from the origin's."""
    return [(row.key, row.status, row.measure_differs) for row in part.sources]


def _assert_every_request_answers_its_row(parts: list[DefinitePart], at: int) -> None:
    """Each offered row of the part at `at` with a request, posted unchanged, answers the
    Spec the mint names for it on the row's measure label, marks that row current, keeps
    every other part's Spec, and lists the same rows on every part."""
    part = parts[at]
    minted = _minted(part)
    offered = [row for row in part.sources if row.request is not None]
    assert offered
    for row in offered:
        assert row.request is not None
        clicked = _definite(_respond(row.request))
        assert clicked[at].spec.spec_id == minted[row.key].spec_id, row.key
        assert clicked[at].spec.resolved.measure_label == row.measure_label, row.key
        if row.kind == "equivalent":
            resolved = clicked[at].spec.resolved
            window = None if resolved.download is None else resolved.download.window
            assert window is not None and row.years is not None, row.key
            assert (window.start_year, window.end_year) == (row.years.first, row.years.last)
            headline = resolved.headline
            assert (None if headline is None else headline.series) == row.series, row.key
        assert [p.spec.spec_id for i, p in enumerate(clicked) if i != at] == [
            p.spec.spec_id for i, p in enumerate(parts) if i != at
        ]
        assert [_rows(p) for p in clicked] == [_rows(p) for p in parts], row.key
        assert _row(clicked[at], row.key).current, row.key


def _publishers(part: DefinitePart) -> list[OriginPublisher]:
    """The publishers `part`'s Spec lists in its provenance facet options."""
    return [
        OriginPublisher(ref=option.value.ref.ref, label=option.value.ref.label)
        for options in part.spec.resolved.facet_options
        if options.axis == "provenance"
        for option in options.options
        if option.value.ref is not None
    ]


def test_every_offered_row_of_a_question_answers_its_spec_and_measure():
    """ "ODA to Kenya in 2024" lists every dataset of its quantity in serving order. The
    answer's own DAC2a row is current and posts nothing; IATI is offered on its gross
    disbursements, marked as another measure; the others are greyed with their reason and no
    request. Each offered row's request answers the row."""
    (part,) = [asked_part("ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)]

    assert _menu(part) == [
        (CRS, "equivalent", "greyed", False),
        (_DAC1, "equivalent", "greyed", False),
        (DAC2A, "equivalent", "offered", True),
        (_DAC2B, "equivalent", "greyed", False),
        (IATI, "equivalent", "offered", False),
    ]
    for row in part.sources:
        assert (row.request is None) is (row.status == "greyed" or row.current), row.key
        assert (row.reason is None) is (row.status == "offered"), row.key
        assert row.label == get_index().datasets[row.key].label
    assert _row(part, _DAC2B).reason == "no_counterpart"
    iati = _row(part, IATI)
    assert (iati.measure_differs, iati.caveats) == (True, ["overlapping_reporters"])
    assert iati.years is not None and (iati.years.first, iati.years.last) == (2024, 2024)
    _assert_every_request_answers_its_row([part], 0)


def test_a_described_part_mints_every_row_with_no_words_and_route_4_offers_them():
    """A describe posts no words, so its rows post no request: each offered row carries the
    identity the posted identity entry's row posts for it, no row fails to mint, and route
    4's source alternatives offer each one."""
    document = dac2a("DAC2aAidType216")
    (posted,) = _posted(document)
    identity = BaseIdentity.model_validate(document)
    entry = DescribeEntry(dataset_id=identity_spec_id(identity), identity=identity)
    response = offline_resolve(
        DescribeRequest(input=DescribeInput(entry=entry), response_options=ResolveOptions()),
        graph=minted_graph("ODA"),
        llm=_NoCallLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    (described,) = _definite(response.parts)

    assert described.variable_text is None
    assert _menu(described) == _menu(posted)
    assert all(row.reason != "mint_failed" for row in described.sources)
    offered = [row for row in posted.sources if row.request is not None]
    assert offered
    for row in offered:
        own = _row(described, row.key)
        assert own.request is None
        assert own.identity == row.request.entries[0].identity, row.key
        # The v1 wire leaves the identity out.
        assert "identity" not in own.model_dump(mode="json", exclude_none=True)

    answer = project(response, context=projection_context(release="r", as_of=date(2024, 6, 1)))
    available = {
        a["node"]: a
        for a in answer["parts"][0]["alternatives"]
        if a["relation"] == "scope" and a["axis"] == "source" and a["available"]
    }
    assert {row.key for row in offered} <= available.keys()
    # Each carries one action: an edit, or the dataset its identity mints.
    for row in offered:
        assert ("edit" in available[row.key]) != ("dataset" in available[row.key]), row.key


def _source_alternatives(response: ResolveResponse) -> list[dict[str, Any]]:
    """Route 4's `source` alternatives of each part of `response`."""
    answer = project(response, context=projection_context(release="r", as_of=date(2024, 6, 1)))
    return [
        a
        for part in answer["parts"]
        for a in part["alternatives"]
        if a["relation"] == "scope" and a["axis"] == "source"
    ]


@pytest.mark.parametrize("stored", ["entry", "bundle"])
@pytest.mark.parametrize("question", ["asked", "described"])
def test_a_cached_answer_offers_the_same_source_rows_as_the_answer_it_stored(
    question: str, stored: str
) -> None:
    """The response cache `/v2` shares stores each source row's identity beside the v1 bytes, so an
    answer rebuilt from its entry or its SSE bundle carries every row's minted identity and
    offers route 4 the same source alternatives as the answer it stored, a described part's
    rows included."""
    identity = BaseIdentity.model_validate(dac2a("DAC2aAidType216"))
    if question == "described":
        entry = DescribeEntry(dataset_id=identity_spec_id(identity), identity=identity)
        request: Any = DescribeRequest(
            input=DescribeInput(entry=entry), response_options=ResolveOptions()
        )
    else:
        posted = ResubmitIdentityEntry(variable_text="aid", identity=identity)
        request = ResolveRequest(
            input=DatasetResubmitInput(entries=[posted]), response_options=ResolveOptions()
        )
    response = offline_resolve(
        request,
        graph=minted_graph("ODA"),
        llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    if stored == "entry":
        restored = from_entry(
            to_entry(response, row_identities=True)[0],
            query=None,
            extract_skipped=False,
            start_ms=0,
            llm_usage=None,
        )
    else:
        events = offline_events(
            request,
            graph=minted_graph("ODA"),
            llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
        at = next(i for i, event in enumerate(events) if isinstance(event, ResponseEvent))
        bundle = from_bundle(to_bundle(events[at:], row_identities=True)[0])
        assert bundle.response == events[at]
        restored = bundle.response.response

    (part,) = _definite(response.parts)
    (again,) = _definite(restored.parts)
    offered = [row for row in part.sources if row.status == "offered" and not row.current]
    assert offered
    assert all(row.identity is not None for row in offered)
    assert [row.identity for row in again.sources] == [row.identity for row in part.sources]
    assert _source_alternatives(restored) == _source_alternatives(response)


def test_every_offered_row_of_a_two_part_answer_answers_its_spec_and_keeps_the_other():
    """Two parts, DAC2a's humanitarian aid and the CRS's: each part's rows post the other
    part as the identity entry that keeps its answer, echoing its asked and posting no
    origin, since it is its own."""
    parts = _posted(dac2a("DAC2aAidType216"), crs_humanitarian())

    for at in (0, 1):
        _assert_every_request_answers_its_row(parts, at)
    (request,) = (row.request for row in parts[0].sources if row.request is not None)
    assert parts[1].asked is not None
    assert request.entries[1] == ResubmitIdentityEntry(
        variable_text="aid",
        identity=parts[1].spec.definition.identity,
        entity_groups=parts[1].spec.resolved.entity_groups,
        assumptions=parts[1].assumptions,
        asked=parts[1].asked,
    )


def test_a_switch_on_one_part_of_a_question_keeps_every_parts_rows():
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024" answers DAC2a's ODA, its
    measure elected, and the CRS's basic nutrition aid. A click on any offered row of
    either part keeps every part's rows, IATI on the ODA part offered on its own measure
    included, since the other part posts its origin."""
    llm = DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(TO_KENYA,))
    graph = minted_graph(
        "ODA",
        DAC2A_NET_ODA,
        IATI_DISBURSEMENTS,
        also={"basic nutrition aid": (CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)},
    )
    response = resolve("ODA to Kenya and basic nutrition aid to Kenya in 2024", llm, graph)
    parts = _definite(response.parts)

    assert [[row.key for row in part.sources if row.current] for part in parts] == [
        [DAC2A],
        [CRS],
    ]
    assert _row(parts[0], IATI).measure_differs
    for at in (0, 1):
        _assert_every_request_answers_its_row(parts, at)
    timing = response.diagnostics.timing_ms
    assert timing is not None and timing.by_step is not None and "sources" in timing.by_step


def test_every_part_carries_the_entry_that_reproduces_it_when_its_sources_time_out(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024" answers DAC2a's ODA, its
    measure elected, and refuses basic nutrition aid. With the sources listing past the
    deadline, neither part lists a row, yet each carries its entry, built at assembly.
    Posting the entries unchanged answers the same parts, the measure still elected, and
    each rebuilt part carries the same entry."""

    def past_deadline(*_args: object, **_kwargs: object) -> Resolution:
        raise TimeoutError

    monkeypatch.setattr(wire_module, "response_with_sources", past_deadline)
    llm = DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(TO_KENYA,))
    graph = minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    parts = resolve("ODA to Kenya and basic nutrition aid to Kenya in 2024", llm, graph).parts
    oda, refused = parts
    assert isinstance(oda, DefinitePart) and isinstance(refused, NoDataPart)
    assert (oda.sources, refused.sources) == ([], [])
    assert isinstance(oda.entry, ResubmitIdentityEntry) and oda.entry.asked == oda.asked
    assert oda.asked is not None and {m.kind for m in oda.asked.measure} == {"elected"}
    assert refused.entry is not None and refused.entry.entry_kind == "placeholder"

    replayed = _respond(
        DatasetResubmitInput(entries=[cast("ResubmitEntry", part.entry) for part in parts])
    )

    again, restated = replayed
    assert isinstance(again, DefinitePart) and isinstance(restated, NoDataPart)
    assert again.spec.spec_id == oda.spec.spec_id
    assert again.asked == oda.asked
    assert restated.no_data.reason == refused.no_data.reason
    assert [part.entry for part in replayed] == [part.entry for part in parts]


def test_a_no_data_part_beside_a_clicked_part_comes_back_as_it_was():
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024" answers DAC2a's ODA, and the
    graph recalls nothing for basic nutrition aid, so that part refuses with a restatement.
    Each row of the ODA part posts the refusal as a placeholder, with no parsed entry that
    would bind it again, and the click restates it with the same status and reason."""
    llm = DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(TO_KENYA,))
    graph = minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    oda, refused = resolve(
        "ODA to Kenya and basic nutrition aid to Kenya in 2024", llm, graph
    ).parts
    assert isinstance(oda, DefinitePart) and isinstance(refused, NoDataPart)
    assert refused.restatement is not None
    offered = [row for row in oda.sources if row.request is not None]
    assert offered

    for row in offered:
        request = cast("DatasetResubmitInput", row.request)
        assert not any(isinstance(entry, ResubmitParsedEntry) for entry in request.entries)
        clicked = _respond(request)
        assert isinstance(clicked[1], NoDataPart), row.key
        assert clicked[1].no_data.reason == refused.no_data.reason, row.key
        assert _menu(clicked[1]) == _menu(refused), row.key


def test_the_origin_row_reproduces_the_first_answer_after_a_switch():
    """A switch to IATI rebuilds the part with its origin and lists the same rows, IATI
    current. The origin's own row then posts the first answer back, which lists the first
    menu again."""
    first = asked_part("ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    switch = _row(first, IATI).request
    assert switch is not None

    (switched,) = _definite(_respond(switch))
    back = _row(switched, DAC2A).request
    assert back is not None
    (returned,) = _definite(_respond(back))

    assert switched.origin is not None
    assert switched.origin.identity == first.spec.definition.identity
    assert [row.key for row in switched.sources if row.current] == [IATI]
    assert returned.spec.spec_id == first.spec.spec_id
    assert returned.spec.resolved.measure_label == first.spec.resolved.measure_label
    assert _menu(returned) == _menu(first)


def test_a_no_observations_refusal_lists_the_sources_of_its_flagged_series():
    """DAC2a holds no ODA to Uganda, so the part finds no observations and flags DAC2a's
    series. IATI holds the FCDO's disbursements to Uganda in 2024 and is offered, and its
    request answers."""
    response = resolve(
        "ODA to Uganda in 2024",
        DefaultSeatLLM("ODA", date=IN_2024, entities=(_TO_UGANDA,)),
        minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
    )
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "no_observations"
    timing = response.diagnostics.timing_ms
    assert timing is not None and timing.by_step is not None and "sources" in timing.by_step

    assert part.entry is not None
    (restated,) = _respond(DatasetResubmitInput(entries=[part.entry]))
    assert isinstance(restated, NoDataPart)
    assert restated.no_data.reason == part.no_data.reason
    assert restated.restatement == part.restatement
    assert restated.restatement is not None

    iati = _row(part, IATI)
    assert iati.status == "offered" and iati.request is not None
    (clicked,) = _definite(_respond(iati.request))
    assert clicked.spec.definition.identity.entities["destination"] == [UGA]
    assert clicked.spec.resolved.measure_label == iati.measure_label


# ---------------------------------------------------------------------------
# Unit tests: rows and requests built from fixed menus
# ---------------------------------------------------------------------------

_QUERY = "ODA to Kenya in 2022 and health aid"
_ASKED = PartAsked(window="named")
_EU = {"ref": "EuropeanUnion", "label": "European Union", "entity_type": "Organization"}
_RANK = {"verb": "rank", "phrase": "top 5", "over": "origin"}
_ASSUMED = {"kind": "open_role", "binding_ref": "origin:", "text": "every provider"}
_HEALTH = {"variable_text": "health aid", "entities": [{"text": "Kenya", "dcid": "country/KEN"}]}


def _identity(population: str) -> dict:
    identity = minimal_spec()["definition"]["identity"]
    return {**identity, "shape": {**identity["shape"], "population_type": population}}


def _spec(spec_id: str, population: str = "sh1", **resolved: Any) -> dict:
    spec = minimal_spec(spec_id)
    spec["definition"]["identity"] = _identity(population)
    spec["resolved"].update(resolved)
    return spec


def _definite_payload(variable_text: str, spec: dict, **extra: Any) -> dict:
    return {
        "status": "definite",
        "variable_text": variable_text,
        "spec": spec,
        "asked": {"window": "named"},
        **extra,
    }


def _parts(*payloads: dict) -> list[Part]:
    return Resolution.model_validate(base_response(parts=list(payloads))).parts


def _own_origin(part: Part) -> PartOrigin:
    assert isinstance(part, DefinitePart)
    return PartOrigin(
        identity=part.spec.definition.identity,
        entity_groups=part.spec.resolved.entity_groups,
        assumptions=part.assumptions,
        asked=_ASKED,
    )


def _offer(origin: PartOrigin, dataset: str, *, home: bool) -> SourceOffer:
    identity = origin.identity if home else BaseIdentity.model_validate(_identity(f"in-{dataset}"))
    return SourceOffer(
        dataset=dataset,
        identity=identity,
        entry=ResubmitIdentityEntry(variable_text="ODA", identity=identity, origin=origin),
        spec_id=f"s-{dataset}",
        served=identity,
        origin=home,
        measure_label="gross disbursements",
        measure_differs=not home,
        years=(2022, 2022),
        series=1,
        caveats=(),
    )


@pytest.fixture
def fixed_menu(monkeypatch: pytest.MonkeyPatch) -> list[PartOrigin]:
    """Mints DAC2a (the origin's own) and IATI for every origin, recording each origin."""
    seen: list[PartOrigin] = []

    def mint(origin: PartOrigin, **_kwargs: object) -> tuple[MintedSource, ...]:
        seen.append(origin)
        return (_offer(origin, DAC2A, home=True), _offer(origin, IATI, home=False))

    monkeypatch.setattr(wire_module, "mint_sources", mint)
    return seen


def _region(part: Part, own: dict | None = None) -> RegionResult:
    """The region a door read `part` from, holding `own`, its answer before any same-shape
    merge, else its own Spec; it excludes no source."""
    specs = (
        [Spec.model_validate(own) if own is not None else part.spec]
        if isinstance(part, DefinitePart)
        else []
    )
    region = SimpleNamespace(
        specs=specs,
        excluded_sources=frozenset(),
        named_measure=(),
        posted_identity=False,
        posted_entry=None,
        reading_carried_asked={},
        asked_exclusions=(),
        idle_exclusions=(),
        # No parsed form, so a refused part posts a stub placeholder.
        parsed_form=None,
    )
    region.spec = specs[0] if specs else None
    return cast("RegionResult", region)


def _with_sources(parts: list[Part], own: Sequence[dict | None]) -> list[Part]:
    """`parts` with their entries and sources, built as the doors build them
    (`wire.with_entry`, `wire.part_reading`), each part's region holding its entry in `own`,
    its answer before any merge, else its Spec."""
    regions = [_region(part, spec) for part, spec in zip(parts, own, strict=True)]
    parts = [
        wire_module.with_entry(part, region) for part, region in zip(parts, regions, strict=True)
    ]
    readings = [
        wire_module.part_reading(region, part) for part, region in zip(parts, regions, strict=True)
    ]
    return with_sources(
        parts,
        readings,
        identity_version="spec1",
        echo=make_query_echo(_QUERY, extract_skipped=False),
        coverage=search_core.get_coverage_service().snapshot(),
    )


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "fixed_menu",
)
def test_every_other_part_posts_an_entry_the_door_rebuilds_with_no_model_call():
    """A definite part of another spec posts its identity with its groups, operations,
    assumptions and origin; a part folded into this one posts the identity it was asked for
    before the merge with its asked and no origin, being its own; a no_data or unsupported
    part with no form posts a placeholder of its reason or code with its operations and its
    restatement, which the door restates as a stub. No row of any part posts a parsed entry,
    which would bind it again."""
    carried = _own_origin(_parts(_definite_payload("debt", _spec("s-debt", "debt")))[0])
    parts = _parts(
        _definite_payload("ODA", _spec("s-ODA")),
        _definite_payload(
            "health aid",
            _spec("s-health", "health", entity_groups={"origin": _EU}),
            operations=[_RANK],
            assumptions=[_ASSUMED],
            separate=True,
            origin=carried.model_dump(mode="json"),
        ),
        _definite_payload("ODA to Uganda", _spec("s-ODA")),
        {
            "status": "no_data",
            "variable_text": "debt",
            "no_data": {"reason": "no_observations"},
            "restatement": _HEALTH,
            "operations": [_RANK],
        },
        {
            "status": "no_data",
            "variable_text": "grants",
            "no_data": {"reason": "no_observations"},
            "operations": [_RANK],
        },
        {
            "status": "unsupported",
            "variable_text": "GDP in PPP dollars",
            "unsupported": {
                "code": "unit_request_unsupported",
                "pointer": "",
                "detail": "no PPP dollars",
                "definition": {},
            },
            "restatement": _HEALTH,
        },
    )
    built = _with_sources(parts, [None, None, _spec("s-uganda", "uganda"), None, None, None])

    request = _row(built[0], IATI).request
    assert request is not None and request.raw_query == _QUERY
    expected = DatasetResubmitInput.model_validate(
        {
            "entries": [
                request.entries[0].model_dump(mode="json"),
                {
                    "entry_kind": "identity",
                    "variable_text": "health aid",
                    "identity": _identity("health"),
                    "entity_groups": {"origin": _EU},
                    "separate": True,
                    "operations": [_RANK],
                    "assumptions": [_ASSUMED],
                    "origin": carried.model_dump(mode="json"),
                    "asked": {"window": "named"},
                },
                {
                    "entry_kind": "identity",
                    "variable_text": "ODA to Uganda",
                    "identity": _identity("uganda"),
                    "assumptions": [],
                    "asked": {"window": "named"},
                },
                {
                    "entry_kind": "placeholder",
                    "variable_text": "debt",
                    "status": "no_data",
                    "reason": "no_observations",
                    "operations": [_RANK],
                    "restatement": _HEALTH,
                },
                {
                    "entry_kind": "placeholder",
                    "variable_text": "grants",
                    "status": "no_data",
                    "reason": "no_observations",
                    "operations": [_RANK],
                },
                {
                    "entry_kind": "placeholder",
                    "variable_text": "GDP in PPP dollars",
                    "status": "unsupported",
                    "code": "unit_request_unsupported",
                    "restatement": _HEALTH,
                },
            ],
            "raw_query": _QUERY,
        }
    )
    assert request == expected
    assert ResolveRequest.model_validate({"input": request.model_dump(mode="json")})
    assert [bool(getattr(part, "sources", None)) for part in built] == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    posted = [
        entry
        for part in built
        for row in getattr(part, "sources", [])
        if row.request is not None
        for entry in row.request.entries
    ]
    assert posted
    assert not any(isinstance(entry, ResubmitParsedEntry) for entry in posted)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "fixed_menu",
)
def test_a_sibling_with_no_text_lists_nothing_and_a_long_one_posts_back():
    """A part beside a sibling with no text, which no entry can post, lists no sources,
    and the parts stand. A sibling whose text runs past a parsed part's 200 characters, as
    a raw-text part's can, carries its entry, which the other part's rows post."""
    parts = _parts(
        _definite_payload("ODA", _spec("s-ODA")),
        _definite_payload(None, _spec("s-debt", "debt")),
    )

    built = _with_sources(parts, [None, None])

    assert built[0].sources == []
    assert [part.model_dump(exclude={"sources", "entry"}) for part in built] == [
        part.model_dump(exclude={"sources", "entry"}) for part in parts
    ]
    assert built[1].entry is None

    long = "debt " * 100
    built = _with_sources(
        _parts(
            _definite_payload("ODA", _spec("s-ODA")),
            _definite_payload(long, _spec("s-debt", "debt")),
        ),
        [None, None],
    )

    request = _row(built[0], IATI).request
    assert request is not None and request.entries[1] == built[1].entry
    assert request.entries[1].variable_text == long  # type: ignore[union-attr]


def test_an_entry_over_the_query_cap_refuses_at_its_text():
    """An entry whose text is longer than a query may be refuses request_invalid at its
    variable_text, the cap /capabilities advertises as max_entry_variable_text_chars."""
    entry = ResubmitIdentityEntry(
        variable_text="x" * (search_settings().max_query_chars + 1),
        identity=BaseIdentity.model_validate(iati_disbursements()),
    )

    with pytest.raises(EngineInputError) as refused:
        _respond(DatasetResubmitInput(entries=[entry]))

    assert (refused.value.code, refused.value.pointer) == (
        "request_invalid",
        "/input/entries/0/variable_text",
    )


def test_same_series_rows_project_the_provenance_facet_options(monkeypatch: pytest.MonkeyPatch):
    """The Spec's provenance facet options become same_series rows after the minted rows,
    leaving out a publisher a minted row names, the minted IATI's member publisher the FCDO
    included. The answer's own provenance is current;
    another posts the origin's identity with that provenance pinned, carrying the origin.
    Other facet axes stay in facet_options alone."""
    wdi = {"ref": "dataset/WDI", "label": "World Development Indicators"}
    weo = {"ref": "dataset/WEO", "label": "World Economic Outlook"}
    options = [
        {"value": {"ref": ref, "value_kind": "source"}}
        for ref in (wdi, weo, {"ref": IATI, "label": "IATI"}, {"ref": FCDO, "label": "FCDO"})
    ]
    spec = _spec(
        "s-gdp",
        facets={"provenance": {"basis": "fallback", "ref": wdi["ref"], "label": wdi["label"]}},
        facet_options=[
            {"axis": "provenance", "options": options, "truncated": False, "source": "observed"},
            {"axis": "unit", "options": options[:1], "truncated": False, "source": "observed"},
        ],
        measure_label="current US dollars",
    )
    parts = _parts(_definite_payload("GDP", spec))
    origin = wire_module.part_reading(_region(parts[0]), parts[0]).origin
    monkeypatch.setattr(
        wire_module, "mint_sources", lambda origin, **_: (_offer(origin, IATI, home=False),)
    )

    (built,) = _with_sources(parts, [None])

    assert _menu(built) == [
        (IATI, "equivalent", "offered", False),
        (wdi["ref"], "same_series", "offered", True),
        (weo["ref"], "same_series", "offered", False),
    ]
    assert [row.label for row in built.sources[1:]] == [wdi["label"], weo["label"]]
    assert _row(built, wdi["ref"]).request is None
    (entry,) = _row(built, weo["ref"]).request.entries  # type: ignore[union-attr]
    assert isinstance(entry, ResubmitIdentityEntry)
    assert origin is not None
    assert entry.origin == origin.model_copy(update={"offers": [f"s-{IATI}"]})
    assert entry.identity.model_dump(mode="json", exclude_none=True)["facets"] == {
        "provenance": {"state": "value", "ref": weo["ref"]}
    }
    assert _row(built, weo["ref"]).measure_label == "current US dollars"


def test_a_described_part_lists_its_same_series_publishers_with_their_identities(
    monkeypatch: pytest.MonkeyPatch,
):
    """A described dataset posts no words, so its rows post no request, yet the publishers
    its Spec lists are its alternatives as for a question: each same_series row carries the
    stored definition's identity with its provenance pinned, and the answer's own is
    current."""
    wdi = {"ref": "dataset/WDI", "label": "World Development Indicators"}
    weo = {"ref": "dataset/WEO", "label": "World Economic Outlook"}
    options = [{"value": {"ref": ref, "value_kind": "source"}} for ref in (wdi, weo)]
    spec = _spec(
        "s-gdp",
        facets={"provenance": {"basis": "fallback", "ref": wdi["ref"], "label": wdi["label"]}},
        facet_options=[
            {"axis": "provenance", "options": options, "truncated": False, "source": "observed"}
        ],
        measure_label="current US dollars",
    )
    parts = _parts(_definite_payload("GDP", spec))
    parts = [parts[0].model_copy(update={"variable_text": None})]
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())

    (built,) = _with_sources(parts, [None])

    assert _menu(built) == [
        (wdi["ref"], "same_series", "offered", True),
        (weo["ref"], "same_series", "offered", False),
    ]
    assert all(row.request is None for row in built.sources)
    stored = cast("DefinitePart", parts[0]).spec.definition.identity
    for row in built.sources:
        assert row.identity is not None
        assert row.identity.model_dump(mode="json", exclude_none=True) == {
            **stored.model_dump(mode="json", exclude_none=True),
            "facets": {"provenance": {"state": "value", "ref": row.key}},
        }


def test_a_streamed_provenance_event_carries_each_answering_parts_complete_sources(
    monkeypatch: pytest.MonkeyPatch,
):
    """On SSE the Spec's facet options stream after the response, so its parts list no
    same_series rows. The provenance facet_options event carries the complete list of each
    part answering with the event's Spec, built with the streamed options, and names no
    other part."""
    wdi = {"ref": "dataset/WDI", "label": "World Development Indicators"}
    weo = {"ref": "dataset/WEO", "label": "World Economic Outlook"}
    spec = _spec(
        "s-gdp",
        facets={"provenance": {"basis": "fallback", "ref": wdi["ref"], "label": wdi["label"]}},
    )
    response = Resolution.model_validate(
        base_response(
            parts=[
                _definite_payload("GDP", spec),
                _definite_payload("debt", _spec("s-debt", "debt")),
            ]
        )
    )
    answered = [_region(part) for part in response.parts]
    response = response.model_copy(
        update={
            "parts": [
                wire_module.with_entry(part, region)
                for part, region in zip(response.parts, answered, strict=True)
            ]
        }
    )
    monkeypatch.setattr(
        wire_module, "mint_sources", lambda origin, **_: (_offer(origin, IATI, home=False),)
    )
    event = FacetOptionsEvent(
        spec_id="s-gdp",
        axis="provenance",
        options=[SlotOption(value={"ref": ref, "value_kind": "source"}) for ref in (wdi, weo)],
        truncated=False,
    )

    carried = enrichment._with_part_sources(
        event,
        identity_version="spec1",
        response=response,
        answered=answered,
        coverage=search_core.get_coverage_service().snapshot(),
    )

    assert carried.sources is not None
    ((part_index, rows),) = [(listed.part_index, listed.sources) for listed in carried.sources]
    assert part_index == 0
    (entry,) = [
        entry
        for row in rows
        if row.request is not None
        for entry in row.request.entries[:1]
        if row.kind == "same_series"
    ]
    assert isinstance(entry, ResubmitIdentityEntry) and entry.origin is not None
    assert [publisher.ref for publisher in entry.origin.publishers] == [wdi["ref"], weo["ref"]]
    assert [(row.key, row.kind, row.current) for row in rows] == [
        (IATI, "equivalent", False),
        (wdi["ref"], "same_series", True),
        (weo["ref"], "same_series", False),
    ]
    assert "sources" not in json.loads(serialize_sse(event).split("data: ")[1])


def test_on_sse_the_provenance_event_carries_the_list_with_its_same_series_rows(
    monkeypatch: pytest.MonkeyPatch,
):
    """Streamed with option coverage, "basic nutrition aid to Kenya in 2024" (the CRS) lists
    its equivalent rows in the response and no same_series row, since its facet options
    stream after it. The
    provenance facet_options event carries part 0's complete list: the response's rows,
    then the streamed publisher no equivalent row names, offered with a request that pins
    it on the origin's identity. Every request now carries the streamed publishers as the
    origin's, so a switch keeps them listed."""
    other = {"ref": "dataset/OtherPublisher", "label": "Other publisher"}
    streamed = FacetOptions(
        axis="provenance",
        options=[
            SlotOption(value={"ref": ref, "value_kind": "source"})
            for ref in ({"ref": CRS, "label": "OECD CRS"}, other)
        ],
        truncated=False,
        source="observed",
    )
    monkeypatch.setattr(
        option_coverage, "_maybe_build_facet_options", lambda *_a, **_k: ([streamed], None)
    )
    variable = "basic nutrition aid"
    request = make_request(f"{variable} to Kenya in 2024").model_copy(
        update={"response_options": ResolveOptions(include_option_coverage=True)}
    )

    events = offline_events(
        request,
        graph=minted_graph(variable, CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
        llm=DefaultSeatLLM(variable, date=IN_2024, entities=(TO_KENYA,)),
        stream_slot_options=True,
    )

    (response,) = [event.response for event in events if isinstance(event, ResponseEvent)]
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    assert {row.kind for row in part.sources} == {"equivalent"}
    (event,) = [
        event
        for event in events
        if isinstance(event, FacetOptionsEvent) and event.axis == "provenance"
    ]
    assert event.spec_id == part.spec.spec_id
    assert event.sources is not None
    ((part_index, rows),) = [(entry.part_index, entry.sources) for entry in event.sources]
    assert part_index == 0
    assert [row.model_copy(update={"request": None}) for row in rows[: len(part.sources)]] == [
        row.model_copy(update={"request": None}) for row in part.sources
    ]
    (added,) = rows[len(part.sources) :]
    assert (added.key, added.kind, added.current, added.status) == (
        other["ref"],
        "same_series",
        False,
        "offered",
    )
    assert added.request is not None
    (entry,) = added.request.entries
    assert isinstance(entry, ResubmitIdentityEntry)
    assert entry.origin is not None
    assert [publisher.ref for publisher in entry.origin.publishers] == [CRS, other["ref"]]
    assert entry.identity.facets == {"provenance": IdentityBindingValue(ref=other["ref"])}
    frame = json.loads(serialize_sse(event).split("data: ")[1])
    assert frame["sources"][0]["sources"][-1]["key"] == other["ref"]


def test_a_switch_and_back_on_one_of_two_merged_parts_keeps_both_menus(
    monkeypatch: pytest.MonkeyPatch,
):
    """DAC2a's ODA from the UK to Kenya and to Uganda answer one merged Spec. Switching
    Kenya to IATI and back merges the two again, Kenya carrying its origin and Uganda, its
    own origin, posting none, and each part posts its own answer before the merge beside
    the other's rows, so both list the rows they listed first."""
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_GROSS_ODA, "dac2a", GBR, KEN, YEARS),
            (DAC2A_GROSS_ODA, "dac2a", GBR, UGA, YEARS),
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, KEN, YEARS),
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, UGA, YEARS),
        ],
        role_names=role_names(MEMBERS),
        facet_metadata=FACETS,
    )
    uganda = dac2a("DAC2aAidType206")
    uganda["entities"] = {"origin": [GBR], "destination": [UGA]}
    first = _posted(dac2a("DAC2aAidType206"), uganda)
    assert first[0].spec.spec_id == first[1].spec.spec_id
    assert all(part.sources for part in first)
    switch = _row(first[0], IATI).request
    assert switch is not None

    switched = _definite(_respond(switch))
    back = _row(switched[0], DAC2A).request
    assert back is not None
    returned = _definite(_respond(back))

    assert [part.spec.spec_id for part in returned] == [part.spec.spec_id for part in first]
    assert [part.origin is not None for part in returned] == [True, False]
    assert [_menu(part) for part in returned] == [_menu(part) for part in first]
    assert [_rows(part) for part in returned] == [_rows(part) for part in first]


def test_a_click_on_a_lone_part_keeps_two_merged_parts_as_they_were(
    monkeypatch: pytest.MonkeyPatch,
):
    """IATI's disbursements to Kenya, compared with the others, stand alone beside DAC2a's
    ODA from the UK to Kenya and to Uganda, which answer one merged Spec. A click on the IATI part's offered row posts
    each merged part as its own answer before the merge, so the door merges them again:
    both answer the merged Spec and list the rows they listed first."""
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_GROSS_ODA, "dac2a", GBR, KEN, YEARS),
            (DAC2A_GROSS_ODA, "dac2a", GBR, UGA, YEARS),
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, KEN, YEARS),
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, UGA, YEARS),
        ],
        role_names=role_names(MEMBERS),
        facet_metadata=FACETS,
    )
    uganda = dac2a("DAC2aAidType206")
    uganda["entities"] = {"origin": [GBR], "destination": [UGA]}
    first = _definite(
        _respond(
            DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text="aid",
                        identity=BaseIdentity.model_validate(iati_disbursements()),
                        separate=True,
                    ),
                    *(
                        ResubmitIdentityEntry(
                            variable_text="aid", identity=BaseIdentity.model_validate(document)
                        )
                        for document in (dac2a("DAC2aAidType206"), uganda)
                    ),
                ]
            )
        )
    )
    assert first[1].spec.spec_id == first[2].spec.spec_id != first[0].spec.spec_id
    offered = [row for row in first[0].sources if row.request is not None]
    assert offered

    for row in offered:
        clicked = _definite(_respond(cast("DatasetResubmitInput", row.request)))

        assert [part.spec.spec_id for part in clicked[1:]] == [
            part.spec.spec_id for part in first[1:]
        ], row.key
        assert [_menu(part) for part in clicked[1:]] == [_menu(part) for part in first[1:]]
        assert [_rows(part) for part in clicked[1:]] == [_rows(part) for part in first[1:]]


_WDI = {"ref": "dc/base/WorldDevelopmentIndicators", "label": "World Development Indicators"}
_WIKIDATA = {"ref": "dc/base/WikidataPopulation", "label": "Wikidata"}
_UN = {"ref": "dc/base/UNPopulation", "label": "UN World Population Prospects"}


def _population(
    spec_id: str,
    shown: dict,
    listed: Sequence[dict],
    *,
    identity: BaseIdentity | None = None,
    **extra: Any,
) -> Part:
    """Ethiopia's population answered from `shown`, its Spec's provenance facet options
    listing `listed`, on `identity`, else an identity pinning no provenance."""
    spec = _spec(
        spec_id,
        "Person",
        facets={"provenance": {"basis": "bound", **shown}},
        facet_options=[
            {
                "axis": "provenance",
                "options": [{"value": {"ref": ref, "value_kind": "source"}} for ref in listed],
                "truncated": False,
                "source": "observed",
            }
        ],
        measure_label="people",
    )
    if identity is not None:
        spec["definition"]["identity"] = identity.model_dump(mode="json", exclude_none=True)
    (part,) = _parts(_definite_payload("population", spec, **extra))
    return part


def _pinned_identity(identity: BaseIdentity, provenance: str) -> BaseIdentity:
    """`identity` with its provenance facet bound to `provenance`."""
    facets = {**(identity.facets or {}), "provenance": IdentityBindingValue(ref=provenance)}
    return identity.model_copy(update={"facets": facets})


def _listed(part: Part) -> list[Part]:
    """`part` with its entry and sources, built as the doors build them
    (`wire.with_entry`, `wire.part_reading`)."""
    region = _region(part)
    part = wire_module.with_entry(part, region)
    return with_sources(
        [part],
        [wire_module.part_reading(region, part)],
        identity_version="spec1",
        echo=make_query_echo("population of Ethiopia", extract_skipped=False),
        coverage=search_core.get_coverage_service().snapshot(),
    )


def test_a_part_whose_entry_failed_lists_no_publisher_it_could_not_post(
    monkeypatch: pytest.MonkeyPatch,
):
    """A row offers another publisher by a request built from the part's entry, so a part with
    words whose entry failed lists none."""
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())
    part = _population("s-pop", _WDI, [_WDI, _WIKIDATA, _UN])
    assert len(_listed(part)[0].sources) == 3

    def fails(*_args: object, **_kwargs: object) -> None:
        raise ValueError("the entry cannot be built")

    monkeypatch.setattr(wire_module, "_part_entry", fails)
    (listed,) = _listed(part)

    assert (listed.entry, listed.sources) == (None, [])


def test_a_same_series_switch_keeps_the_other_publishers_and_the_way_back(
    monkeypatch: pytest.MonkeyPatch,
):
    """Ethiopia's population from the World Development Indicators, its provenance elected,
    lists Wikidata and the UN as other publishers. A switch to Wikidata pins the
    provenance, so the rebuilt Spec's own options list Wikidata alone; the part lists the
    publishers its origin listed, with Wikidata current, and a default row first, which
    posts the origin's identity with no provenance pin. That row leads back to a part
    listing the first menu, with no default row."""
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())
    (first,) = _listed(_population("s-pop", _WDI, [_WDI, _WIKIDATA, _UN]))
    switch = _row(first, _WIKIDATA["ref"]).request
    assert switch is not None
    (entry,) = switch.entries
    assert isinstance(entry, ResubmitIdentityEntry) and entry.origin is not None
    origin = entry.origin

    (switched,) = _listed(
        _population(
            "s-pop-wikidata",
            _WIKIDATA,
            [_WIKIDATA],
            identity=entry.identity,
            origin=origin.model_dump(mode="json"),
        )
    )
    pinned = _row(switched, _WDI["ref"]).request
    back = _row(switched, "default").request
    assert pinned is not None and back is not None
    (entry,) = back.entries
    assert isinstance(entry, ResubmitIdentityEntry)
    (returned,) = _listed(
        _population(
            "s-pop", _WDI, [_WDI], identity=entry.identity, origin=origin.model_dump(mode="json")
        )
    )

    refs = [_WDI["ref"], _WIKIDATA["ref"], _UN["ref"]]
    assert [(row.key, row.current) for row in first.sources] == list(
        zip(refs, [True, False, False], strict=True)
    )
    assert [(row.key, row.kind, row.current) for row in switched.sources] == [
        ("default", "default", False),
        *zip(refs, ["same_series"] * 3, [False, True, False], strict=True),
    ]
    assert _row(switched, "default").label == "Default source"
    (wdi,) = pinned.entries
    assert isinstance(wdi, ResubmitIdentityEntry)
    assert wdi.identity.facets == {"provenance": IdentityBindingValue(ref=_WDI["ref"])}
    assert (entry.identity, entry.origin) == (origin.identity, origin)
    assert _menu(returned) == _menu(first)


def _switched_to_wikidata() -> PartOrigin:
    """The origin a switch of Ethiopia's population from the World Development Indicators
    to Wikidata carries: its identity pins no provenance, and it lists the WDI, Wikidata
    and the UN as publishers."""
    (first,) = _listed(_population("s-pop", _WDI, [_WDI, _WIKIDATA, _UN]))
    switch = _row(first, _WIKIDATA["ref"]).request
    assert switch is not None
    (entry,) = switch.entries
    assert isinstance(entry, ResubmitIdentityEntry) and entry.origin is not None
    assert len(entry.origin.publishers) == 3
    return entry.origin


def test_the_default_row_is_left_out_where_the_origin_row_posts_its_identity(
    monkeypatch: pytest.MonkeyPatch,
):
    """An origin that pins no provenance and whose dataset the mint offers posts its own
    identity on that row, so a part a same_series row switched lists no default row
    posting the same identity."""
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())
    origin = _switched_to_wikidata()
    monkeypatch.setattr(
        wire_module, "mint_sources", lambda origin, **_: (_offer(origin, DAC2A, home=True),)
    )
    pinned = _pinned_identity(origin.identity, _WIKIDATA["ref"])

    (switched,) = _listed(
        _population(
            "s-pop-wikidata",
            _WIKIDATA,
            [_WIKIDATA],
            identity=pinned,
            origin=origin.model_dump(mode="json"),
        )
    )

    assert "default" not in [row.key for row in switched.sources]
    request = _row(switched, DAC2A).request
    assert request is not None
    (entry,) = request.entries
    assert isinstance(entry, ResubmitIdentityEntry) and entry.identity == origin.identity


def test_a_part_switched_to_another_dataset_lists_only_its_own_publishers(
    monkeypatch: pytest.MonkeyPatch,
):
    """The origin's publishers publish the origin's StatVars, so a part whose answer is
    another identity, after an equivalent switch, lists only the publishers its own Spec
    lists, each pinned on its own identity, after the default row leading back to the
    origin's identity, which no minted row posts."""
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())
    origin = _switched_to_wikidata()
    other = BaseIdentity.model_validate(_identity("Household"))

    (switched,) = _listed(
        _population("s-other", _UN, [_UN], identity=other, origin=origin.model_dump(mode="json"))
    )

    assert [(row.key, row.current) for row in switched.sources] == [
        ("default", False),
        (_UN["ref"], True),
    ]


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "fixed_menu",
)
def test_a_part_whose_origin_breaks_the_bounds_lists_nothing_and_the_others_stand():
    """A part whose Spec lists more publishers than an origin holds (500) lists no
    sources, and the response stands: the other part lists its rows, posting this part
    with no origin, which rebuilds it as its own origin."""
    options = [
        {"value": {"ref": {"ref": f"dc/base/P{i}", "label": f"P{i}"}, "value_kind": "source"}}
        for i in range(501)
    ]
    crowded = _spec(
        "s-crowded",
        facet_options=[
            {"axis": "provenance", "options": options, "truncated": False, "source": "observed"}
        ],
    )
    parts = _parts(
        _definite_payload("ODA", crowded), _definite_payload("debt", _spec("s-debt", "debt"))
    )

    built = _with_sources(parts, [None, None])

    assert built[0].sources == []
    request = _row(built[1], IATI).request
    assert request is not None
    crowded_entry = request.entries[0]
    assert isinstance(crowded_entry, ResubmitIdentityEntry) and crowded_entry.origin is None
    assert crowded_entry.identity == parts[0].spec.definition.identity  # type: ignore[union-attr]


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "fixed_menu",
)
@pytest.mark.parametrize("at", ["reading", "listing"])
def test_a_part_whose_sources_raise_lists_nothing_and_the_others_stand(
    at: str, monkeypatch: pytest.MonkeyPatch
):
    """An error while reading one part's origin or listing its rows leaves that part's list
    empty, logged, and the other part keeps its rows; the answer stands."""
    parts = _parts(
        _definite_payload("ODA", _spec("s-ODA")), _definite_payload("debt", _spec("s-debt", "debt"))
    )

    def fail(original):
        def wrapped(*args, **kwargs):
            part = args[1] if at == "reading" else args[0]
            if part.variable_text == "ODA":
                raise KeyError("injected")
            return original(*args, **kwargs)

        return wrapped

    if at == "reading":
        monkeypatch.setattr(wire_module, "_own_origin", fail(wire_module._own_origin))
    else:
        monkeypatch.setattr(wire_module, "_same_series", fail(wire_module._same_series))

    built = _with_sources(parts, [None, None])

    assert built[0].sources == []
    assert _row(built[1], IATI).request is not None


def test_a_streamed_rebuild_that_raises_or_runs_past_the_deadline_leaves_the_event(
    monkeypatch: pytest.MonkeyPatch,
):
    """The provenance event's rebuild of its parts' sources, raising or past the deadline,
    leaves the event as it came, so the stream goes on."""
    event = FacetOptionsEvent(spec_id="s-gdp", axis="provenance", options=[], truncated=False)

    def boom(*_args: object, **_kwargs: object) -> FacetOptionsEvent:
        raise KeyError("injected")

    monkeypatch.setattr(enrichment, "_with_part_sources", boom)

    def rebuilt(deadline: float) -> FacetOptionsEvent:
        return asyncio.run(
            enrichment._bounded_part_sources(
                event,
                identity_version="spec1",
                response=None,
                answered=[],
                coverage=None,
                deadline=deadline,
            )
        )

    assert rebuilt(time.monotonic() + 5) is event
    assert rebuilt(time.monotonic() - 1) is event


@pytest.mark.parametrize("fate", ["sent", "past_the_deadline", "raises"])
def test_a_streamed_rebuild_notes_its_offers_only_when_its_event_is_sent(
    fate: str, monkeypatch: pytest.MonkeyPatch
):
    """The provenance event's rebuild notes the offers it lists for the run only when the
    rebuilt event is the one sent: a rebuild that finishes past the deadline, or raises after
    its listing noted them, names none, so a posted origin carrying one passes unchecked."""
    event = FacetOptionsEvent(spec_id="s-gdp", axis="provenance", options=[], truncated=False)
    offer = "spec_" + "7" * 32

    def rebuild(*_args: object, **_kwargs: object) -> FacetOptionsEvent:
        note_offers([offer])
        if fate == "raises":
            raise KeyError("injected")
        return event.model_copy(update={"truncated": True})

    async def past_the_deadline(read: Callable[[], Any], **_: Any) -> Any:
        await asyncio.to_thread(read)
        raise TimeoutError

    monkeypatch.setattr(enrichment, "_with_part_sources", rebuild)
    if fate == "past_the_deadline":
        monkeypatch.setattr(enrichment, "await_read", past_the_deadline)

    async def rebuilt() -> FacetOptionsEvent:
        return await enrichment._bounded_part_sources(
            event,
            identity_version="spec1",
            response=None,
            answered=[],
            coverage=None,
            deadline=time.monotonic() + 5,
        )

    with collecting_offers() as listed:
        sent = asyncio.run(rebuilt())

    assert listed == ({offer} if fate == "sent" else set())
    assert (sent is event) is (fate != "sent")


@pytest.mark.parametrize("door", ["listing", "streamed_rebuild"])
def test_sources_finished_while_the_loop_was_held_are_kept(
    door: str, monkeypatch: pytest.MonkeyPatch, held_loop: HeldLoop
):
    """Other work holds the loop past the deadline's timer and the sources are built inside
    the hold, so the answer or the streamed event keeps them."""
    response = Resolution.model_validate(
        base_response(parts=[_definite_payload("ODA", _spec("s-ODA"))])
    )
    event = FacetOptionsEvent(spec_id="s-gdp", axis="provenance", options=[], truncated=False)
    listed = response.model_copy(
        update={"query_echo": make_query_echo("listed", extract_skipped=False)}
    )
    rebuilt = event.model_copy(update={"truncated": True})
    monkeypatch.setattr(wire_module, "response_with_sources", lambda *_a, **_k: listed)
    monkeypatch.setattr(enrichment, "_with_part_sources", lambda *_a, **_k: rebuilt)

    async def build() -> object:
        deadline = time.monotonic() + 600.0
        if door == "listing":
            return await wire_module.listed_sources(
                response, [], identity_version="spec1", coverage=cast(Any, None), deadline=deadline
            )
        return await enrichment._bounded_part_sources(
            event,
            identity_version="spec1",
            response=None,
            answered=[],
            coverage=None,
            deadline=deadline,
        )

    built = asyncio.run(build())

    assert built is (listed if door == "listing" else rebuilt)
    assert len(held_loop.loops) == 1


@pytest.mark.parametrize("case", ["timed-out", "past-deadline", "runs-past", "in-time"])
def test_sources_list_only_within_the_requests_deadline(case: str, monkeypatch: pytest.MonkeyPatch):
    """A door lists sources only for a run that did not time out, before its deadline, and
    stops waiting at the deadline, returning the response unlisted. The slow case sleeps
    0.3 s in the listing thread."""
    response = Resolution.model_validate(
        base_response(parts=[_definite_payload("ODA", _spec("s-ODA"))])
    )
    listed = response.model_copy(
        update={"query_echo": make_query_echo("listed", extract_skipped=False)}
    )
    calls: list[str] = []

    def slow_listing(*_args: object, **_kwargs: object) -> Resolution:
        calls.append(case)
        if case == "runs-past":
            time.sleep(0.3)
        return listed

    monkeypatch.setattr(wire_module, "response_with_sources", slow_listing)
    deadline = time.monotonic() + {"past-deadline": -1.0, "runs-past": 0.05}.get(case, 5.0)

    out = asyncio.run(
        wire_module.listed_sources(
            response,
            [],
            identity_version="spec1",
            coverage=search_core.get_coverage_service().snapshot(),
            deadline=deadline,
            timed_out=case == "timed-out",
        )
    )

    assert out is (listed if case == "in-time" else response)
    assert calls == ([case] if case in ("runs-past", "in-time") else [])


def test_an_origin_pinning_a_named_dataset_lists_no_default_row(
    monkeypatch: pytest.MonkeyPatch,
):
    """An origin whose question named the World Development Indicators pins its provenance,
    so a same_series switch to Wikidata lists no default row that would drop the named
    dataset."""
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())
    origin = _switched_to_wikidata()
    named = origin.model_copy(update={"identity": _pinned_identity(origin.identity, _WDI["ref"])})

    (switched,) = _listed(
        _population(
            "s-pop-wikidata",
            _WIKIDATA,
            [_WIKIDATA],
            identity=_pinned_identity(origin.identity, _WIKIDATA["ref"]),
            origin=named.model_dump(mode="json"),
        )
    )

    assert "default" not in [row.key for row in switched.sources]
    assert _row(switched, _WDI["ref"]).request is not None


@pytest.mark.parametrize(
    ("pin", "household", "dataset"),
    [
        (IdentityBindingSet(refs=[_WDI["ref"], _UN["ref"]]), False, None),
        (IdentityBindingValue(ref=_WDI["ref"]), True, None),
        (IdentityBindingValue(ref=FCDO), True, IATI),
        (IdentityBindingValue(ref="provenance/ONEDAC2aBilateral"), True, DAC2A),
    ],
    ids=["set", "listed-ref", "member-provenance", "composite"],
)
def test_a_pinned_origin_no_row_posts_lists_one_that_restores_its_pin(
    pin: IdentityBindingSet | IdentityBindingValue,
    household: bool,
    dataset: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    """An origin pinning the WDI and the UN, as a posted identity can, switched to
    Wikidata by a same_series row: no publisher row pins the pair, so a default row comes
    first, labelled as the origin's sources, posting the origin's identity exactly with its
    origin. An origin pinning one ref, switched to another identity the mint offers no row
    for, lists one labelled by the declared dataset the ref belongs to, the FCDO's IATI, a
    provider composite's by the dataset its component reads, DAC2a, and a ref no dataset
    declares by the name the origin's Spec listed it by. No door mints a set-pinned
    origin; a posted identity can."""
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())
    switched_from = _switched_to_wikidata()
    origin = switched_from.model_copy(
        update={
            "identity": switched_from.identity.model_copy(update={"facets": {"provenance": pin}})
        }
    )
    answer = (
        BaseIdentity.model_validate(_identity("Household"))
        if household
        else _pinned_identity(origin.identity, _WIKIDATA["ref"])
    )

    (switched,) = _listed(
        _population(
            "s-pop-switched",
            _WIKIDATA,
            [_WIKIDATA],
            identity=answer,
            origin=origin.model_dump(mode="json"),
        )
    )

    label = {
        "set": wire_module.ORIGINAL_SOURCES_LABEL,
        "ref": _WDI["label"] if dataset is None else get_index().datasets[dataset].label,
    }["set" if isinstance(pin, IdentityBindingSet) else "ref"]
    default = switched.sources[0]
    assert (default.key, default.kind, default.label) == ("default", "default", label)
    assert [row.key for row in switched.sources].count("default") == 1
    (entry,) = cast("DatasetResubmitInput", default.request).entries
    assert isinstance(entry, ResubmitIdentityEntry)
    assert (entry.identity, entry.origin) == (origin.identity, origin)
    assert identity_spec_id(entry.identity) == identity_spec_id(origin.identity)


@pytest.mark.parametrize("excluded", [[], [DAC2A]], ids=["none", "dac2a"])
def test_a_no_data_part_beside_the_edited_part_lists_its_rows_again(
    excluded: list[str],
):
    """DAC2a's ODA from the UK to Kenya answers, and to Uganda finds no observations and
    lists IATI from its flagged series. Uganda's entry posts the identity entry it was
    answered from with its excluded sources, so switching Kenya to IATI reads Uganda again,
    and the rebuilt Uganda part, its own origin, lists the same rows, each of whose
    requests posts Kenya's edited entry, not the one it was first built beside, and
    Uganda's exclusions."""
    uganda = dac2a("DAC2aAidType206")
    uganda["entities"] = {"origin": [GBR], "destination": [UGA]}
    first = _respond(
        DatasetResubmitInput(
            entries=[
                ResubmitIdentityEntry(
                    variable_text="aid",
                    identity=BaseIdentity.model_validate(dac2a("DAC2aAidType206")),
                ),
                ResubmitIdentityEntry(
                    variable_text="aid",
                    identity=BaseIdentity.model_validate(uganda),
                    excluded_sources=excluded,
                ),
            ]
        )
    )
    assert isinstance(first[1], NoDataPart) and first[1].restatement is None
    switch = _row(first[0], IATI).request
    assert switch is not None

    edited = _respond(switch)

    assert isinstance(edited[0], DefinitePart) and isinstance(edited[1], NoDataPart)
    assert isinstance(first[1].entry, ResubmitIdentityEntry)
    assert first[1].entry.excluded_sources == excluded
    assert edited[1].origin is None
    assert _rows(edited[1]) == _rows(first[1])
    offered = [row.request for row in edited[1].sources if row.request is not None]
    assert offered
    for request in offered:
        (kenya, restated) = request.entries
        assert isinstance(kenya, ResubmitIdentityEntry)
        assert kenya.identity == edited[0].spec.definition.identity
        assert kenya.identity != first[0].spec.definition.identity
        assert kenya.origin == edited[0].origin
        assert isinstance(restated, ResubmitIdentityEntry)
        assert restated.excluded_sources == excluded


def test_a_question_naming_a_dataset_offers_the_others_as_equivalent_rows(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya from the CRS in 2024" answers the CRS. It lists no default row: its
    equivalent rows offer the other datasets of its quantity, DAC2a and IATI among them,
    each as a minted identity whose request answers its row. The reading names the CRS as
    the part's source."""
    graph = minted_graph("ODA", DAC2A_NET_ODA, CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)
    llm = DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,))
    llm._reading["parts"][0]["sources"] = [{"name": "CRS"}]
    (named,) = _definite(resolve("ODA to Kenya from the CRS in 2024", llm, graph).parts)

    assert [row.key for row in named.sources if row.current] == [CRS]
    assert "default" not in [row.kind for row in named.sources]
    offered = [row.key for row in named.sources if row.request is not None]
    assert offered == [DAC2A, IATI]
    _assert_every_request_answers_its_row([named], 0)


@pytest.mark.parametrize(
    ("named", "excluded", "echoed"),
    [(None, DAC2A, [DAC2A]), (CRS, IATI, [])],
    ids=["dac2a", "iati"],
)
def test_a_question_excluding_a_table_offers_no_row_from_it_and_every_click_keeps_it_out(
    named: str | None, excluded: str, echoed: list[str]
):
    """ "ODA to Kenya in 2024, excluding DAC2a" answers the CRS. DAC2a, the table its
    bilateral composite reads, greys `source_excluded`, and every offered row's request
    posts the exclusion, so each click answers its row and lists DAC2a greyed again.
    "ODA to Kenya from the CRS in 2024, excluding IATI" posts no exclusion, since no
    composite reads IATI: IATI greys from what the first answer's request asked
    (`PartAsked.excluded_datasets`), which each click carries back in its origin."""
    mentions = [SourceMention(text=excluded, ref=excluded, polarity="exclude")]
    if named is not None:
        mentions.insert(0, SourceMention(text=named, ref=named, polarity="include"))
    part = ParsedPart(
        variable_text="ODA",
        entities=[ParsedEntity(text="Kenya", role_text="to")],
        time_text="2024",
        sources=mentions,
    )
    response = offline_resolve(
        ResolveRequest(input=ParsedInput(parts=[part]), response_options=ResolveOptions()),
        graph=minted_graph("ODA", DAC2A_NET_ODA, CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
        llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    (answer,) = _definite(response.parts)

    assert answer.excluded_sources == echoed
    assert answer.asked is not None and answer.asked.excluded_datasets == [excluded]
    assert (_row(answer, excluded).status, _row(answer, excluded).reason) == (
        "greyed",
        "source_excluded",
    )
    offered = [row for row in answer.sources if row.request is not None]
    assert offered
    for row in offered:
        (entry,) = row.request.entries  # type: ignore[union-attr]
        assert isinstance(entry, ResubmitIdentityEntry)
        assert entry.excluded_sources == echoed, row.key
        (clicked,) = _definite(_respond(row.request))  # type: ignore[arg-type]
        assert clicked.excluded_sources == echoed, row.key
        assert clicked.asked is not None, row.key
        assert clicked.asked.excluded_datasets == [excluded], row.key
        assert _row(clicked, excluded).reason == "source_excluded", row.key
    _assert_every_request_answers_its_row([answer], 0)


def _dated(entry: ResubmitEntry | None, year: int) -> ResubmitIdentityEntry:
    """`entry`, an identity entry, with only its identity's window moved to `year`, the
    edit a client makes to a part's date."""
    assert isinstance(entry, ResubmitIdentityEntry)
    window = IdentityWindowRange(start_year=year, end_year=year)
    return entry.model_copy(
        update={"identity": entry.identity.model_copy(update={"requested_window": window})}
    )


def _measure_kinds(part: DefinitePart) -> list[tuple[str, str, str]]:
    assert part.asked is not None
    return [(item.axis, item.value, item.kind) for item in part.asked.measure]


@pytest.mark.parametrize(("named", "excluded"), [(None, DAC2A), (CRS, IATI)], ids=["dac2a", "iati"])
def test_an_edit_of_intent_rebases_the_part_and_keeps_what_its_question_asked(
    named: str | None, excluded: str
):
    """ "ODA to Kenya in 2024, excluding DAC2a, and basic nutrition aid to Kenya", and the
    same naming the CRS and excluding IATI. A client edits the ODA part's date by changing
    only its entry's identity: the part becomes its own origin, answers the same table in
    2023, keeps the excluded dataset greyed and its measure kinds, elected ones included,
    and lists its answer's row current. A click on the sibling posts the edited entry
    verbatim, so the edited part comes back as it was. A switch of the edited part to
    another row keeps its new origin, and a second date edit rebases it again, listing a
    current row."""
    mentions = [SourceMention(text=excluded, ref=excluded, polarity="exclude")]
    if named is not None:
        mentions.insert(0, SourceMention(text=named, ref=named, polarity="include"))
    kenya = [ParsedEntity(text="Kenya", role_text="to")]
    parts = [
        ParsedPart(variable_text="ODA", entities=kenya, time_text="2024", sources=mentions),
        ParsedPart(variable_text="basic nutrition aid", entities=kenya, time_text="2024"),
    ]
    response = offline_resolve(
        ResolveRequest(input=ParsedInput(parts=parts), response_options=ResolveOptions()),
        graph=minted_graph(
            "ODA",
            DAC2A_NET_ODA,
            CRS_DISBURSEMENTS,
            IATI_DISBURSEMENTS,
            also={"basic nutrition aid": (CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)},
        ),
        llm=DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    first, nutrition = _definite(response.parts)
    assert first.asked is not None and first.asked.excluded_datasets == [excluded]
    assert "elected" in {kind for _, _, kind in _measure_kinds(first)}
    answering = [row.key for row in first.sources if row.current]

    edited, sibling = _definite(
        _respond(
            DatasetResubmitInput(
                entries=[_dated(first.entry, 2023), cast("ResubmitEntry", nutrition.entry)]
            )
        )
    )

    assert edited.origin is None
    assert edited.asked is not None and edited.asked.excluded_datasets == [excluded]
    assert _row(edited, excluded).reason == "source_excluded"
    identity = edited.spec.definition.identity
    assert identity.facets == first.spec.definition.identity.facets
    assert identity.requested_window == IdentityWindowRange(start_year=2023, end_year=2023)
    assert _measure_kinds(edited) == _measure_kinds(first)
    assert [row.key for row in edited.sources if row.current] == answering
    assert sibling.spec.spec_id == nutrition.spec.spec_id

    click = next(row.request for row in sibling.sources if row.request is not None)
    assert click is not None and click.entries[0] == edited.entry
    again, _ = _definite(_respond(click))
    assert (again.spec.spec_id, again.asked, again.origin) == (
        edited.spec.spec_id,
        edited.asked,
        edited.entry.origin,  # type: ignore[union-attr]  # an identity entry
    )
    assert _menu(again) == _menu(edited)

    switch = next(
        row for row in edited.sources if row.kind == "equivalent" and row.request is not None
    )
    switched, _ = _definite(_respond(cast("DatasetResubmitInput", switch.request)))
    assert switched.origin is not None
    assert switched.origin.identity == identity
    assert [row.key for row in switched.sources if row.current] == [switch.key]

    redated, _ = _definite(
        _respond(
            DatasetResubmitInput(
                entries=[_dated(switched.entry, 2022), cast("ResubmitEntry", sibling.entry)]
            )
        )
    )

    assert redated.origin is None
    assert redated.asked is not None and redated.asked.excluded_datasets == [excluded]
    assert [row.key for row in redated.sources if row.current] == [switch.key]
    assert _row(redated, excluded).reason == "source_excluded"


def _to_uganda(entry: ResubmitEntry | None) -> ResubmitIdentityEntry:
    """`entry`, an identity entry, with Kenya replaced by Uganda in its identity, the edit a
    client makes to a part's place."""
    assert isinstance(entry, ResubmitIdentityEntry)
    document = entry.identity.model_dump(mode="json", exclude_none=True)
    document["entities"] = {
        role: [UGA if ref == KEN else ref for ref in refs]
        for role, refs in document["entities"].items()
    }
    return entry.model_copy(update={"identity": BaseIdentity.model_validate(document)})


def test_a_place_edit_of_a_latest_answer_is_served_the_latest_year_of_the_new_place(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya, latest year" reads DAC2a's bilateral composite over the one year it
    elects for Kenya, 2025. Its entry posts the latest window, so an edit of the place to
    Uganda, where DAC2a holds data to 2023, is served 2023 and still reads as latest."""
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_NET_ODA, "dac2a", GBR, KEN, YEARS),
            (DAC2A_NET_ODA, "dac2a", GBR, UGA, [2022, 2023]),
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, KEN, YEARS),
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, UGA, YEARS),
        ],
        role_names=role_names(MEMBERS),
        facet_metadata=FACETS,
    )
    (first,) = _definite(
        resolve(
            "ODA to Kenya, latest year",
            DefaultSeatLLM("ODA", date=LATEST, entities=(TO_KENYA,)),
            minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
        ).parts
    )
    held = first.spec.definition.identity.requested_window
    assert first.asked is not None and first.asked.window == "latest"
    assert held == IdentityWindowRange(start_year=2025, end_year=2025)
    assert isinstance(first.entry, ResubmitIdentityEntry)
    assert first.entry.identity.requested_window.kind == "latest"

    (edited,) = _definite(_respond(DatasetResubmitInput(entries=[_to_uganda(first.entry)])))

    assert edited.spec.definition.identity.entities["destination"] == [UGA]
    assert edited.spec.definition.identity.requested_window == IdentityWindowRange(
        start_year=2023, end_year=2023
    )
    assert edited.asked is not None and edited.asked.window == "latest"


def test_a_composite_row_for_the_latest_year_is_withheld_under_every_id_it_has():
    """Beside IATI, DAC2a's bilateral composite posts the latest window and states the figures of
    the one year it elects. A takedown on `/v2` withdraws that dataset under its version 2 ids."""
    document = iati_disbursements() | {"requested_window": {"kind": "latest"}}
    parts = _respond(
        DatasetResubmitInput(
            entries=[
                ResubmitIdentityEntry(
                    variable_text="aid", identity=BaseIdentity.model_validate(document)
                )
            ]
        )
    )
    (part,) = _definite(parts)
    row = _row(part, DAC2A)
    assert row.years is not None and row.series is not None and not row.current
    assert row.identity is not None and row.identity.requested_window.kind == "latest"
    assert row.request is not None and row.spec_id is not None
    (answered,) = _definite(_respond(row.request))
    assert answered.spec.spec_id == row.spec_id != identity_spec_id(row.identity)
    identity = answered.spec.definition.identity
    imported = public_base(
        identity.model_dump(mode="json", exclude_none=True), rules=runtime.enabled_rules()
    )
    with admitting(2):
        version_2 = BaseIdentity.model_validate(runtime.registry_projection(imported, "2"))
        ids = {unrecorded_spec_id(version_2), *content_names(version_2)}

    for withdrawn in (frozenset({answered.spec.spec_id}), frozenset(ids)):
        held = withhold(Resolution.model_construct(parts=parts), withdrawn)
        (after,) = _definite(held.shown.parts)
        bare = _row(after, DAC2A)
        assert (bare.years, bare.series) == (None, None)
        assert after.spec == part.spec


def test_every_offer_id_a_switch_posts_is_minted_and_carried_as_an_offered_ref():
    """The spec_ids the origin of a source row lists are `OfferedRef`s the first run minted
    with their definitions."""
    with collecting_definitions() as minted:
        first = asked_part("ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    switch = _row(first, IATI).request
    assert switch is not None
    (entry,) = switch.entries
    assert isinstance(entry, ResubmitIdentityEntry) and entry.origin is not None
    offers = set(entry.origin.offers)
    assert offers
    assert offers <= offered_refs(first)
    assert offers <= minted.keys()


def _switch_of_a_first_answer() -> tuple[DatasetResubmitInput, ResubmitIdentityEntry, _Rows]:
    """The request of a click on IATI, its identity entry, and a definition-row writer that
    holds the rows of every id the first answer minted."""
    with collecting_definitions() as minted:
        first = asked_part("ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    switch = _row(first, IATI).request
    assert switch is not None
    (entry,) = switch.entries
    assert isinstance(entry, ResubmitIdentityEntry) and entry.origin is not None
    assert entry.origin.offers
    return switch, entry, _Rows(*minted)


@pytest.mark.parametrize("failure", [None, "greyed", "row_fails", "raises", "timeout"])
def test_with_definition_rows_on_a_click_keeps_every_offer_that_has_a_row(
    failure: str | None, monkeypatch: pytest.MonkeyPatch
):
    """With a writer, a posted origin's offers that have rows stay on the part and its rows
    however the listing fares: a plain click mints the origin's rows once, a row that greys
    or fails to mint, a mint that raises and a listing past its deadline leave the origin as
    posted, so the door still finds the answer among its offers."""
    switch, entry, rows = _switch_of_a_first_answer()
    assert entry.origin is not None
    minted: list[PartOrigin] = []
    mint = wire_module.mint_sources

    def at_click(origin: PartOrigin, **kwargs: Any) -> tuple[MintedSource, ...]:
        minted.append(origin)
        if failure == "raises":
            raise RuntimeError("injected")
        menu = mint(origin, **kwargs)
        if failure not in ("greyed", "row_fails"):
            return menu
        reason = "no_data" if failure == "greyed" else "mint_failed"
        return tuple(
            GreyedSource(
                dataset=row.dataset,
                reason=reason,
                caveats=(),
                spec_id=row.spec_id if reason == "no_data" else None,
            )
            if isinstance(row, SourceOffer) and row.dataset == IATI
            else row
            for row in menu
        )

    async def past_the_deadline(*args: Any, **kwargs: Any) -> Any:
        raise TimeoutError

    monkeypatch.setattr(wire_module, "mint_sources", at_click)
    if failure == "timeout":
        monkeypatch.setattr(wire_module, "await_read", past_the_deadline)

    (switched,) = _definite(_respond(switch, rows))

    assert switched.origin == entry.origin
    if failure is None:
        assert minted == [switched.origin]


class _Written(_Rows):
    """A writer that starts knowing nothing and keeps every id written to it."""

    def __init__(self) -> None:
        super().__init__()
        self.written: set[str] = set()

    async def write(self, rows: Any) -> None:
        self.written |= set(rows)
        await super().write(rows)


def test_with_definition_rows_on_the_offers_a_listing_puts_on_the_wire_are_written():
    """Each offer the listing adds to a click's origin is named by the answer, so its row is
    written in the run; dropping the offered ids from the writer's naming fails this."""
    switch, entry, _ = _switch_of_a_first_answer()
    assert entry.origin is not None
    recorder = _Written()

    (switched,) = _definite(_respond(switch, recorder))

    listed = set(entry.origin.offers) - {switched.spec.spec_id}
    assert listed
    assert listed <= recorder.written


class _Refusing(_Written):
    """A writer that refuses every write naming one of `refused`, as a store does on a
    conflicting row; the run then withholds its answer as a 503."""

    def __init__(self, refused: set[str]) -> None:
        super().__init__()
        self.refused = refused

    async def write(self, rows: Any) -> None:
        if self.refused & set(rows):
            raise RuntimeError("refused")
        await super().write(rows)


@pytest.mark.parametrize("discarded", ["finished_past_the_deadline", "list_dropped"])
def test_a_discarded_listing_names_none_of_the_posted_offers_it_minted(
    discarded: str, monkeypatch: pytest.MonkeyPatch
):
    """A click whose listing mints the offers its origin was posted with, then is discarded,
    writes none of them: they reach the answer only as posted. The listing runs to the end
    and then misses its deadline, or its part's list is dropped after the mint. A writer
    refusing those ids would otherwise withhold the answer as a 503."""
    switch, entry, _ = _switch_of_a_first_answer()
    assert entry.origin is not None
    if discarded == "finished_past_the_deadline":

        async def past_the_deadline(read: Callable[[], Any], **_: Any) -> Any:
            await asyncio.to_thread(read)
            raise TimeoutError

        monkeypatch.setattr(wire_module, "await_read", past_the_deadline)
    else:

        def fails(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("injected")

        monkeypatch.setattr(wire_module, "_minted_row", fails)
    probe = _Written()
    (switched,) = _definite(_respond(switch, probe))
    extra = set(entry.origin.offers) - {switched.spec.spec_id}
    assert extra
    recorder = _Refusing(extra)

    (switched,) = _definite(_respond(switch, recorder))

    assert switched.sources == []
    assert switched.origin == entry.origin
    assert not extra & recorder.written


class _Confirming(_Rows):
    """A writer that keeps every id it is asked to confirm."""

    def __init__(self, *known: str) -> None:
        super().__init__(*known)
        self.confirmed: set[str] = set()

    async def confirm(self, dataset_ids: Any) -> set[str]:
        self.confirmed |= set(dataset_ids)
        return await super().confirm(dataset_ids)


async def _replayed(served: str, response: Any, writer: _Rows) -> None:
    """Store `response` under the query "ODA to Kenya" and send it again through
    `definitions_first` to a `served` request: a later hit or a follower that waited on the
    leader."""
    cache = _new_cache()
    query = "ODA to Kenya"
    leader = make_scope(cache)
    assert await leader.lookup_raw(query, reader=READER) is None
    replay = make_scope(cache)
    if served == "hit":
        await observe_answer(leader, response)
        hit = await replay.lookup_raw(query, reader=READER)
    else:
        waiting = asyncio.create_task(replay.lookup_raw(query, reader=READER))
        await asyncio.sleep(0)
        assert not waiting.done()
        await observe_answer(leader, response)
        hit = await waiting
    assert hit is not None
    async for _ in definitions_first(replay.hit_events(hit, start_ms=now_ms()), writer):
        pass


@pytest.mark.parametrize("served", ["hit", "follower"])
def test_a_cached_answer_confirms_the_offers_it_carries_as_the_leader_named_them(served: str):
    """A hit or follower of an answer whose rows offer other datasets confirms each offer's
    row, which renews it and counts the use, and refuses as a 503 where an offer's row is
    gone, as the leader's listing did."""
    with collecting_definitions() as minted:
        response = resolve(
            "ODA to Kenya",
            DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
        )
    offers = offered_refs(response)
    assert offers
    named = dataset_refs(response) | offers
    writer = _Confirming(*named)

    asyncio.run(_replayed(served, response, writer))

    assert offers <= writer.confirmed
    with pytest.raises(DefinitionRowsUnavailable):
        asyncio.run(_replayed(served, response, _Rows(*(named - offers))))
    assert named <= minted.keys()


def test_an_invalidated_answer_is_not_replayed_and_a_fresh_run_writes_its_offers():
    """After the stamp an answer was stored under moves on, the next request misses, so no
    offer is replayed; its fresh run lists the offers again and writes their rows as listed,
    and a writer refusing them withholds the answer as a 503, as a hit's confirm does."""
    query = "ODA to Kenya"

    def fresh(writer: _Rows) -> Any:
        return offline_resolve(
            make_request(query),
            definition_rows=writer,
            graph=minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
            llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )

    recorder = _Written()
    response = fresh(recorder)
    offers = offered_refs(response)
    assert offers
    assert offers <= recorder.written

    async def after_the_stamp_moved() -> Any:
        cache = _new_cache()
        leader = make_scope(cache, generation=FakeGeneration(token="gen-a"))
        assert await leader.lookup_raw(query, reader=READER) is None
        await observe_answer(leader, response)
        assert await make_scope(cache, generation=FakeGeneration(token="gen-a")).lookup_raw(
            query, reader=READER
        )
        return await make_scope(cache, generation=FakeGeneration(token="gen-b")).lookup_raw(
            query, reader=READER
        )

    assert asyncio.run(after_the_stamp_moved()) is None
    with pytest.raises(DefinitionRowsUnavailable):
        fresh(_Refusing(offers))


def test_no_cached_door_takes_a_posted_offer():
    """Every offered id a cached answer carries is its leader's own listing's
    (`CacheScope.hit_events`) only while neither cached door's input has an `OfferedRef`
    field at any depth."""
    seen: set[type] = set()

    def offering(model: type[BaseModel]) -> set[str]:
        if model in seen:
            return set()
        seen.add(model)
        found = {f"{model.__name__}.{name}" for name in offered_fields(model)}
        for field in model.model_fields.values():
            for nested in _models(field.annotation):
                found |= offering(nested)
        return found

    assert offering(RawTextInput) | offering(ParsedInput) == set()
    assert offering(DatasetResubmitInput)


def _models(annotation: object) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [model for arg in typing.get_args(annotation) for model in _models(arg)]


def test_with_definition_rows_on_a_posted_identitys_own_id_in_offers_is_not_written():
    """A client posts the spec_id of the origin's identity among its offers. The run hashes
    that identity (`keeps_origin`) but its listing does not offer it, so the answer names it
    nowhere and the writer is never asked to write or renew it."""
    _, entry, _ = _switch_of_a_first_answer()
    assert entry.origin is not None
    own = identity_spec_id(entry.origin.identity)
    posted = entry.origin.model_copy(update={"offers": [*entry.origin.offers, own]})
    request = DatasetResubmitInput(entries=[entry.model_copy(update={"origin": posted})])
    recorder = _Written()

    (switched,) = _definite(_respond(request, recorder))

    assert switched.origin is not None and own in switched.origin.offers
    assert own not in recorder.written
    assert own not in recorder.known


def test_with_definition_rows_on_a_posted_offer_this_run_did_not_mint_is_carried_as_posted():
    """A posted id no row defines is carried back as posted and not named by the answer, so
    the answer is not refused; every id the answer names has a row, and the posted offers
    still decide the next click."""
    _, entry, rows = _switch_of_a_first_answer()
    assert entry.origin is not None
    stray = "spec_" + "9" * 32
    posted = entry.origin.model_copy(update={"offers": [*entry.origin.offers, stray]})
    request = DatasetResubmitInput(entries=[entry.model_copy(update={"origin": posted})])

    (switched,) = _definite(_respond(request, rows))

    assert switched.origin is not None
    assert switched.origin.offers == posted.offers
    assert stray not in dataset_refs(switched)
    assert dataset_refs(switched) <= rows.known
    assert (offered_refs(switched) - {stray}) <= rows.known


def test_with_no_writer_a_posted_offer_is_published_as_posted():
    _, entry, _ = _switch_of_a_first_answer()
    assert entry.origin is not None
    stray = "spec_" + "9" * 32
    posted = entry.origin.model_copy(update={"offers": [*entry.origin.offers, stray]})
    request = DatasetResubmitInput(entries=[entry.model_copy(update={"origin": posted})])

    (switched,) = _definite(_respond(request))

    assert switched.origin is not None and stray in switched.origin.offers


def test_a_part_keeps_its_origin_on_every_post_that_round_trips_through_json():
    """The first of two parts is switched to IATI. A click on the second part's IATI row, then
    one on its CRS row, post the first part's entry verbatim through JSON; the first part
    keeps its origin each time, with the offers it was posted."""
    llm = DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(TO_KENYA,))
    graph = minted_graph(
        "ODA",
        DAC2A_NET_ODA,
        IATI_DISBURSEMENTS,
        also={"basic nutrition aid": (CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)},
    )

    def answer(
        request: DatasetResubmitInput | None, rows: _Rows | None = None
    ) -> list[DefinitePart]:
        assert request is not None
        response = offline_resolve(
            ResolveRequest(input=_posted_json(request), response_options=ResolveOptions()),
            definition_rows=rows,
            graph=graph,
            llm=llm,
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
        return _definite(response.parts)

    first = _definite(
        resolve("ODA to Kenya and basic nutrition aid to Kenya in 2024", llm, graph).parts
    )
    after_first = answer(_row(first[0], IATI).request)
    assert after_first[0].origin is not None
    posted = after_first[0].origin.offers
    rows = _Rows()

    on_iati = answer(_row(after_first[1], IATI).request, rows)
    on_crs = answer(_row(on_iati[1], CRS).request, _Rows(*rows.known))
    replayed = answer(DatasetResubmitInput(entries=[part.entry for part in on_crs]))  # ty: ignore[invalid-argument-type]

    for parts in (on_iati, on_crs, replayed):
        assert parts[0].origin is not None
        assert parts[0].origin.offers == posted
        assert [row.key for row in parts[0].sources if row.current] == [IATI]


def test_a_click_mints_its_origin_once(monkeypatch: pytest.MonkeyPatch):
    """A click on IATI mints the origin's rows once, in the part's listing: the door reads
    that the answer is one of the origin's sources from the offers the origin carries."""
    first = asked_part("ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    switch = _row(first, IATI).request
    assert switch is not None
    minted: list[PartOrigin] = []
    mint = wire_module.mint_sources

    def counted(origin: PartOrigin, **kwargs: Any) -> tuple[MintedSource, ...]:
        minted.append(origin)
        return mint(origin, **kwargs)

    monkeypatch.setattr(wire_module, "mint_sources", counted)

    (switched,) = _definite(_respond(switch))

    assert switched.origin is not None
    assert [row.key for row in switched.sources if row.current] == [IATI]
    assert minted == [switched.origin]


@pytest.mark.parametrize("failure", ["greyed", "row_fails", "raises"])
def test_an_edit_rebases_with_no_mint_and_a_click_keeps_the_origin_past_a_failed_row(
    failure: str, monkeypatch: pytest.MonkeyPatch
):
    """The IATI row's request carries the origin with the spec_id each offered row answers.
    A click on IATI whose row greyed `no_data` since it was listed, whose row fails to mint
    at the click, or whose origin's rows all fail to mint keeps the origin, since the door
    reads the offers the origin carries and mints nothing. The switched part's rows keep
    IATI's offer however its listing fared. A date edit of the switched part, its origin's
    mint still failing, answers no offer and rebases."""
    first = asked_part("ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    switch = _row(first, IATI).request
    assert switch is not None
    (entry,) = switch.entries
    assert isinstance(entry, ResubmitIdentityEntry) and entry.origin is not None
    iati = _minted(first)[IATI].spec_id
    assert iati in entry.origin.offers
    mint = wire_module.mint_sources

    def at_click(origin: PartOrigin, **kwargs: Any) -> tuple[MintedSource, ...]:
        if failure == "raises":
            raise RuntimeError("injected")
        reason = "no_data" if failure == "greyed" else "mint_failed"
        return tuple(
            GreyedSource(
                dataset=row.dataset,
                reason=reason,
                caveats=(),
                spec_id=row.spec_id if reason == "no_data" else None,
            )
            if isinstance(row, SourceOffer) and row.dataset == IATI
            else row
            for row in mint(origin, **kwargs)
        )

    monkeypatch.setattr(wire_module, "mint_sources", at_click)

    (switched,) = _definite(_respond(switch))

    assert switched.origin == entry.origin
    assert switched.spec.spec_id == iati
    for row in switched.sources:
        if row.request is not None:
            (posted,) = row.request.entries
            assert isinstance(posted, ResubmitIdentityEntry)
            assert posted.origin is not None and iati in posted.origin.offers, row.key

    (edited,) = _definite(_respond(DatasetResubmitInput(entries=[_dated(switched.entry, 2023)])))

    assert edited.origin is None
    assert edited.spec.spec_id != iati


def test_an_edit_that_answers_no_data_stays_editable():
    """ "ODA to Kenya in 2024, excluding DAC2a" edited to 2010, a year no source holds,
    answers no data. Its entry posts the edited identity and what the question asked, so a
    client edits the date back, and the part answers as it first did."""
    mentions = [SourceMention(text=DAC2A, ref=DAC2A, polarity="exclude")]
    part = ParsedPart(
        variable_text="ODA",
        entities=[ParsedEntity(text="Kenya", role_text="to")],
        time_text="2024",
        sources=mentions,
    )
    (first,) = _definite(
        offline_resolve(
            ResolveRequest(input=ParsedInput(parts=[part]), response_options=ResolveOptions()),
            graph=minted_graph("ODA", DAC2A_NET_ODA, CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
            llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        ).parts
    )

    (refused,) = _respond(DatasetResubmitInput(entries=[_dated(first.entry, 2010)]))

    assert isinstance(refused, NoDataPart)
    entry = refused.entry
    assert isinstance(entry, ResubmitIdentityEntry)
    assert entry.identity == _dated(first.entry, 2010).identity
    assert entry.asked == first.asked
    (back,) = _definite(_respond(DatasetResubmitInput(entries=[_dated(entry, 2024)])))
    assert (back.spec.spec_id, back.asked) == (first.spec.spec_id, first.asked)
    assert _menu(back) == _menu(first)


def test_a_no_data_part_carrying_an_origin_lists_the_way_back(
    monkeypatch: pytest.MonkeyPatch,
):
    """A click that answers no data keeps its origin. Where no minted row posts the
    origin's identity, the part lists a default row that does, carrying the origin."""
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())
    origin = _switched_to_wikidata()
    clicked = ResubmitIdentityEntry(
        variable_text="population",
        identity=BaseIdentity.model_validate(_identity("Household")),
        origin=origin,
    )
    (part,) = _parts(
        {
            "status": "no_data",
            "variable_text": "population",
            "no_data": {"reason": "no_observations"},
            "origin": origin.model_dump(mode="json"),
        }
    )
    region = _region(part)
    region.posted_entry = clicked  # type: ignore[misc]  # a SimpleNamespace stand-in
    part = wire_module.with_entry(part, region)

    (listed,) = with_sources(
        [part],
        [wire_module.part_reading(region, part)],
        identity_version="spec1",
        echo=make_query_echo("population", extract_skipped=False),
        coverage=search_core.get_coverage_service().snapshot(),
    )

    assert part.entry == clicked
    (default,) = listed.sources
    assert default.kind == "default"
    (entry,) = cast("DatasetResubmitInput", default.request).entries
    assert isinstance(entry, ResubmitIdentityEntry)
    assert (entry.identity, entry.origin) == (origin.identity, origin)


def test_a_reading_picked_from_a_candidates_part_keeps_what_its_question_asked():
    """ "ODA to Kenya from the CRS in 2024, excluding IATI" answers the CRS with IATI
    excluded. Posted as one of two candidates, each echoing what the question asked, it
    rebuilds a candidates part whose ready pick entry for that reading carries the asked
    facts; posting the pick answers the CRS reading with IATI still excluded and greyed and
    each measure kind kept."""
    mentions = [
        SourceMention(text=CRS, ref=CRS, polarity="include"),
        SourceMention(text=IATI, ref=IATI, polarity="exclude"),
    ]
    question = ParsedPart(
        variable_text="ODA",
        entities=[ParsedEntity(text="Kenya", role_text="to")],
        time_text="2024",
        sources=mentions,
    )
    (first,) = _definite(
        offline_resolve(
            ResolveRequest(input=ParsedInput(parts=[question]), response_options=ResolveOptions()),
            graph=minted_graph("ODA", DAC2A_NET_ODA, CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
            llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        ).parts
    )
    assert first.asked is not None and first.asked.excluded_datasets == [IATI]
    candidates = ResubmitCandidatesEntry(
        variable_text="ODA",
        ordering="intent_rank",
        truncated=False,
        candidates=[
            ResubmitCandidate(
                identity=first.spec.definition.identity,
                entity_groups=first.spec.resolved.entity_groups,
                asked=first.asked,
            ),
            ResubmitCandidate(
                identity=BaseIdentity.model_validate(dac2a("DAC2aAidType206")),
                asked=first.asked.model_copy(update={"measure": []}),
            ),
        ],
    )

    (readings,) = _respond(DatasetResubmitInput(entries=[candidates]))

    assert isinstance(readings, CandidatesPart)
    pick = readings.reading_entries[first.spec.spec_id]
    assert pick.asked == first.asked
    (picked,) = _definite(_respond(DatasetResubmitInput(entries=[pick])))
    assert (picked.spec.spec_id, picked.asked) == (first.spec.spec_id, first.asked)
    assert _row(picked, IATI).reason == "source_excluded"


class _NoCallLLM:
    """A model a rebuilt part never calls."""

    async def generate_structured(self, *, prompt, system, schema):
        raise AssertionError(f"no model call expected; got {schema.__name__!r}")


_EXCLUDING_THE_FCDO = "excluding the FCDO"


def _oda_and_nutrition() -> Any:
    """The graph of DAC2a's ODA, the CRS's basic nutrition aid and IATI's disbursements."""
    return minted_graph(
        "ODA",
        DAC2A_NET_ODA,
        IATI_DISBURSEMENTS,
        also={"basic nutrition aid": (CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)},
    )


def _excluding_the_fcdo(
    monkeypatch: pytest.MonkeyPatch, parties: frozenset[str]
) -> list[DefinitePart]:
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024", answered by the raw-text
    door from DAC2a and the CRS, with "excluding the FCDO" read as leaving the FCDO out of
    both parts as a source, by its bare name, the entity pack storing `parties` for it. The
    reading posts "excluding the FCDO" on both parts, and the stretch is the one the door
    would admit."""
    fcdo = ExcludedSource(
        "FCDO",
        "FCDO",
        "the FCDO",
        ("dc/s/FCDO",),
        organisation=True,
        publisher=False,
        parties=parties,
    )
    stretch = LeftOut(_EXCLUDING_THE_FCDO, ("FCDO",), (0,), _EXCLUDING_THE_FCDO)
    found = (exclusions.OrganisationExclusion(stretch, (fcdo,), (0, 1)),)
    monkeypatch.setattr(parsed_fields, "organisation_exclusions", lambda *_args: found)
    monkeypatch.setattr(exclusions, "left_out_by", lambda _scope, _source: True)
    response = resolve(
        "ODA to Kenya and basic nutrition aid to Kenya in 2024",
        DefaultSeatLLM(
            "ODA",
            "basic nutrition aid",
            date=IN_2024,
            entities=(TO_KENYA,),
            dropped=(_EXCLUDING_THE_FCDO,),
        ),
        _oda_and_nutrition(),
    )
    return _definite(response.parts)


def _rebuilt(request: DatasetResubmitInput) -> list[DefinitePart]:
    """The parts the dataset_resubmit door answers for `request` with no model call."""
    response = offline_resolve(
        ResolveRequest(input=request, response_options=ResolveOptions()),
        graph=_oda_and_nutrition(),
        llm=_NoCallLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return _definite(response.parts)


def _exclusion_warnings(part: DefinitePart) -> list[tuple[str | None, dict[str, Any] | None]]:
    """The spec_id and params of each warning `part` states for an exclusion its question
    asked."""
    return [
        (warning.spec_id, warning.params)
        for warning in part.warnings
        if warning.code == "query_qualifier_dropped"
        and warning.message.startswith("The requested exclusion")
    ]


_FCDO_ELIGIBLE = {
    "exclusion": _EXCLUDING_THE_FCDO,
    "organisations": ["FCDO"],
    "roles": ["provider"],
    "evidence": ["eligible"],
}


def test_a_click_on_one_part_restates_its_siblings_organisation_warning(
    monkeypatch: pytest.MonkeyPatch,
):
    """The FCDO, as the UK, may be a provider of both answers. Each click on an offered row
    of the ODA part posts the nutrition part's entry, whose `asked` records the exclusion,
    and the rebuilt nutrition part warns again with equal params and no model call; posting
    every part's entry verbatim reproduces every part's warnings."""
    parts = _excluding_the_fcdo(monkeypatch, frozenset({GBR, FCDO_PARTY}))
    oda, nutrition = parts
    assert [_exclusion_warnings(part) for part in parts] == [
        [(part.spec.spec_id, _FCDO_ELIGIBLE)] for part in parts
    ]
    assert nutrition.asked is not None
    assert [exclusion.phrase for exclusion in nutrition.asked.exclusions] == [_EXCLUDING_THE_FCDO]
    offered = [row for row in oda.sources if row.request is not None]
    assert offered

    for row in offered:
        _, sibling = _rebuilt(cast("DatasetResubmitInput", row.request))
        assert _exclusion_warnings(sibling) == _exclusion_warnings(nutrition), row.key
        assert sibling.asked == nutrition.asked, row.key

    verbatim = _rebuilt(
        DatasetResubmitInput(entries=[cast("ResubmitEntry", part.entry) for part in parts])
    )
    assert [_exclusion_warnings(part) for part in verbatim] == [
        _exclusion_warnings(part) for part in parts
    ]


def test_a_switched_part_warns_for_the_roles_of_the_dataset_it_now_reads(
    monkeypatch: pytest.MonkeyPatch,
):
    """The FCDO's one party, the FCDO itself, is no DAC2a donor, so the DAC2a answer warns
    nothing. A switch to IATI, which the FCDO publishes as a provider, warns that its
    providers may include the FCDO, under the switched answer's spec_id; the CRS sibling
    warns nothing either way."""
    oda, nutrition = _excluding_the_fcdo(monkeypatch, frozenset({FCDO_PARTY}))
    assert (_exclusion_warnings(oda), _exclusion_warnings(nutrition)) == ([], [])

    switched, sibling = _rebuilt(cast("DatasetResubmitInput", _row(oda, IATI).request))

    assert [row.key for row in switched.sources if row.current] == [IATI]
    assert _exclusion_warnings(switched) == [(switched.spec.spec_id, _FCDO_ELIGIBLE)]
    assert _exclusion_warnings(sibling) == []

    back, _ = _rebuilt(cast("DatasetResubmitInput", _row(switched, DAC2A).request))
    assert back.spec.spec_id == oda.spec.spec_id
    assert _exclusion_warnings(back) == []


def test_an_edit_of_intent_keeps_the_organisation_warning(monkeypatch: pytest.MonkeyPatch):
    """A date edit rebases the nutrition part. Its asked exclusions ride the edited entry, so
    the 2023 answer warns again, under its own spec_id, and the ODA part is unchanged."""
    oda, nutrition = _excluding_the_fcdo(monkeypatch, frozenset({GBR, FCDO_PARTY}))

    same, edited = _rebuilt(
        DatasetResubmitInput(
            entries=[cast("ResubmitEntry", oda.entry), _dated(nutrition.entry, 2023)]
        )
    )

    assert edited.origin is None and edited.spec.spec_id != nutrition.spec.spec_id
    assert edited.asked is not None and nutrition.asked is not None
    assert edited.asked.exclusions == nutrition.asked.exclusions
    assert _exclusion_warnings(edited) == [(edited.spec.spec_id, _FCDO_ELIGIBLE)]
    assert _exclusion_warnings(same) == _exclusion_warnings(oda)


def _netting_edited(entry: ResubmitEntry | None) -> ResubmitIdentityEntry:
    """`entry`, an identity entry, with its netting basis moved from Net to Gross, the edit a
    client makes to a part's measure."""
    assert isinstance(entry, ResubmitIdentityEntry)
    document = entry.identity.model_dump(mode="json", exclude_none=True)
    for slot in document["slots"]:
        if slot["property"] == "nettingBasis":
            slot["binding"] = {"state": "value", "ref": "Gross"}
    return entry.model_copy(update={"identity": BaseIdentity.model_validate(document)})


@pytest.mark.parametrize(
    ("edit", "kept"),
    [
        pytest.param(lambda entry: entry, True, id="verbatim"),
        pytest.param(lambda entry: _dated(entry, 2023), True, id="date"),
        pytest.param(_netting_edited, False, id="measure"),
    ],
)
def test_an_exclusion_that_removed_nothing_is_restated_while_the_measure_holds(edit, kept):
    """ "ODA to Kenya in 2024, excluding the CRS" answers DAC2a's net ODA, which the CRS's
    exclusion removed nothing from, so it warns that the exclusion was not applied, with
    params {exclusion}. Whether it removed anything depends on the measure it was read
    against, so its entry posted verbatim or edited to 2023 warns again with equal params,
    and an edit to gross ODA, another measure, does not, while its asked still records the
    exclusion."""
    question = ParsedPart(
        variable_text="ODA",
        entities=[ParsedEntity(text="Kenya", role_text="to")],
        time_text="2024",
        sources=[SourceMention(text=CRS, ref=CRS, polarity="exclude")],
    )
    (first,) = _definite(
        offline_resolve(
            ResolveRequest(input=ParsedInput(parts=[question]), response_options=ResolveOptions()),
            graph=minted_graph("ODA", DAC2A_NET_ODA, DAC2A_GROSS_ODA),
            llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        ).parts
    )
    idle = [w for w in first.warnings if w.message.startswith("The requested exclusion")]
    assert [(w.code, w.params) for w in idle] == [("query_qualifier_dropped", {"exclusion": CRS})]
    assert first.asked is not None
    assert [(e.phrase, e.idle_measure) for e in first.asked.exclusions] == [
        (CRS, measure_id(first.spec.definition.identity))
    ]

    (rebuilt,) = _definite(
        _respond_without_model(
            [edit(first.entry)], graph=minted_graph("ODA", DAC2A_NET_ODA, DAC2A_GROSS_ODA)
        )
    )

    restated = [w for w in rebuilt.warnings if w.message.startswith("The requested exclusion")]
    assert restated == (idle if kept else [])
    assert rebuilt.asked is not None and rebuilt.asked.exclusions == first.asked.exclusions


def test_an_excluded_organisation_no_data_comes_from_is_still_counted(
    bind_catalogue: Callable[[Catalogue], None],
):
    """ "ODA to Kenya in 2024 excluding the World Bank" answers DAC2a's total of the official
    donors. No data the question reads comes from the World Bank, and the total counts its
    IDA and IBRD, so the warning names it as a provider and the sentence says the figure can
    include it, also where the reader posts the words as a qualifier. The part rebuilt from its entry warns alike."""
    rows = [
        ProvenanceRow(
            id=ref,
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher.replace(' ', '')}", label=publisher),
            name=ref.removeprefix("provenance/"),
            url="https://example.org",
        )
        for ref, publisher in [("provenance/IDS", "World Bank"), ("provenance/OECDDAC2A", "OECD")]
    ]
    bind_catalogue(FakeCatalogue(provenances={row.id: row for row in rows}))
    query = "ODA to Kenya in 2024 excluding the World Bank"
    question = ParsedPart(
        variable_text="ODA",
        entities=[
            ParsedEntity(text="Kenya", role_text="to"),
            ParsedEntity(text="World Bank", role_text="from", excluded=True),
        ],
        time_text="2024",
    )
    (first,) = _definite(
        offline_resolve(
            ResolveRequest(
                input=ParsedInput(parts=[question], raw_query=query),
                response_options=ResolveOptions(),
            ),
            graph=minted_graph("ODA", DAC2A_NET_ODA),
            llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        ).parts
    )

    ((spec_id, params),) = _exclusion_warnings(first)
    assert params is not None
    assert (spec_id, params["organisations"]) == (first.spec.spec_id, ["World Bank"])
    (message,) = (w.message for w in first.warnings if (w.params or {}).get("organisations"))
    assert "as a source of data" not in message
    (departure,) = (d for d in first.departures if d.code == "measure_not_applied")
    assert departure.text.endswith("The figure can still include the World Bank.")
    (as_qualifier,) = _definite(
        offline_resolve(
            ResolveRequest(
                input=ParsedInput(
                    parts=[
                        question.model_copy(
                            update={
                                "entities": question.entities[:1],
                                "qualifiers": ["excluding the World Bank"],
                            }
                        )
                    ],
                    raw_query=query,
                ),
                response_options=ResolveOptions(),
            ),
            graph=minted_graph("ODA", DAC2A_NET_ODA),
            llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        ).parts
    )
    assert departure.text in [d.text for d in as_qualifier.departures]
    (rebuilt,) = _respond_without_model([first.entry], graph=minted_graph("ODA", DAC2A_NET_ODA))
    assert _exclusion_warnings(rebuilt) == [(spec_id, params)]
    assert message in [w.message for w in rebuilt.warnings]


def test_an_organisation_with_more_parties_than_the_record_holds_still_warns(
    monkeypatch: pytest.MonkeyPatch,
):
    """An organisation the entity pack stores 40 more parties for than the UK and the FCDO
    answers with its warning: the first answer names it from every party, and its `asked`
    records the first 32 parties in order, which still hold the UK, so a verbatim post
    warns alike."""
    owners = frozenset({GBR, FCDO_PARTY, *(f"zz/party/{i:02d}" for i in range(40))})
    parts = _excluding_the_fcdo(monkeypatch, owners)

    assert [_exclusion_warnings(part) for part in parts] == [
        [(part.spec.spec_id, _FCDO_ELIGIBLE)] for part in parts
    ]
    for part in parts:
        assert part.asked is not None
        (organisation,) = part.asked.exclusions[0].organisations
        assert organisation.parties == sorted(owners)[:32]
    verbatim = _rebuilt(
        DatasetResubmitInput(entries=[cast("ResubmitEntry", part.entry) for part in parts])
    )
    assert [_exclusion_warnings(part) for part in verbatim] == [
        _exclusion_warnings(part) for part in parts
    ]


def test_an_edited_candidates_entry_restates_each_readings_exclusion_warning():
    """ "ODA to Kenya in 2024 excluding the World Bank", the World Bank counted among the
    UK's parties, posted as a candidates entry of DAC2a's net ODA and its aid type 206,
    both edited to 2023, rebuilds a set whose every reading warns under its own spec_id with
    no model call. Edited so the second reading reads 2010, where DAC2a holds nothing, the
    lone surviving reading warns as a definite part."""
    question = ParsedPart(
        variable_text="ODA",
        entities=[ParsedEntity(text="Kenya", role_text="to")],
        time_text="2024",
    )
    (first,) = _definite(
        offline_resolve(
            ResolveRequest(input=ParsedInput(parts=[question]), response_options=ResolveOptions()),
            graph=_oda_and_nutrition(),
            llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        ).parts
    )
    phrase = "excluding the World Bank"
    asked = cast("PartAsked", first.asked).model_copy(
        update={
            "exclusions": [
                AskedExclusion(
                    phrase=phrase,
                    organisations=[AskedOrganisation(name="World Bank", parties=[GBR])],
                )
            ]
        }
    )

    def candidates(second_year: int) -> ResubmitCandidatesEntry:
        aid_type = BaseIdentity.model_validate(dac2a("DAC2aAidType206"))
        return ResubmitCandidatesEntry(
            variable_text="ODA",
            ordering="intent_rank",
            truncated=False,
            candidates=[
                ResubmitCandidate(
                    identity=_dated(first.entry, 2023).identity,
                    entity_groups=first.spec.resolved.entity_groups,
                    asked=asked,
                ),
                ResubmitCandidate(
                    identity=aid_type.model_copy(
                        update={
                            "requested_window": IdentityWindowRange(
                                start_year=second_year, end_year=second_year
                            )
                        }
                    ),
                    asked=asked.model_copy(update={"measure": []}),
                ),
            ],
        )

    def warned(part: Part) -> list[tuple[str | None, object, object]]:
        return [
            (w.spec_id, (w.params or {}).get("exclusion"), (w.params or {}).get("organisations"))
            for w in part.warnings
            if w.code == "query_qualifier_dropped" and w.params
        ]

    (readings,) = _respond_without_model([candidates(2023)])
    assert isinstance(readings, CandidatesPart)
    assert warned(readings) == [
        (spec.spec_id, phrase, ["World Bank"]) for spec in readings.candidates.specs
    ]

    (lone,) = _respond_without_model([candidates(2010)])
    assert isinstance(lone, DefinitePart)
    assert warned(lone) == [(lone.spec.spec_id, phrase, ["World Bank"])]


def _respond_without_model(entries: list[ResubmitEntry], *, graph: Any = None) -> list[Part]:
    """The parts the dataset_resubmit door answers for `entries` with no model call, over
    `graph`, else `_oda_and_nutrition`."""
    response = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(entries=entries), response_options=ResolveOptions()
        ),
        graph=graph if graph is not None else _oda_and_nutrition(),
        llm=_NoCallLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return list(response.parts)


def _all_warnings(part: Part) -> list[tuple[str, str, str | None, str]]:
    """Every warning of `part`, code, message, spec_id and params, sorted, less
    `members_absent_from_graph`: the offline graph holds none of the CRS series coverage
    lists, which only an identity read checks, so that warning is the fixture's."""
    return sorted(
        (w.code, w.message, w.spec_id, json.dumps(w.params, sort_keys=True))
        for w in part.warnings
        if w.code != "members_absent_from_graph"
    )


def test_a_verbatim_replay_and_a_click_keep_every_parts_warnings(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024", "excluding the FCDO" left
    out of both, with each reading's match to the words weak. Every part warns
    retrieval_score_weak and that its providers may include the FCDO. Posting every part's
    entry verbatim reproduces every part's warnings, code, message and params, and each
    click on a row of the ODA part leaves the nutrition part's warnings as they were, with
    no model call."""
    monkeypatch.setattr(phase_election, "_representative_score_is_weak", lambda _score: True)
    parts = _excluding_the_fcdo(monkeypatch, frozenset({GBR, FCDO_PARTY}))
    oda, nutrition = parts
    for part in parts:
        assert {"retrieval_score_weak", "query_qualifier_dropped"} <= {
            w.code for w in part.warnings
        }, part.variable_text

    verbatim = _rebuilt(
        DatasetResubmitInput(entries=[cast("ResubmitEntry", part.entry) for part in parts])
    )

    assert [_all_warnings(part) for part in verbatim] == [_all_warnings(part) for part in parts]
    offered = [row for row in oda.sources if row.request is not None]
    assert offered
    for row in offered:
        _, sibling = _rebuilt(cast("DatasetResubmitInput", row.request))
        assert _all_warnings(sibling) == _all_warnings(nutrition), row.key


_IN_KENYA = entity("Kenya")


def _departures(part: Part) -> list[tuple[str, str | None, str | None, str | None, str]]:
    """Every departure `part` states, field by field."""
    return [
        (d.code, d.binding_ref, d.asked, d.shown, d.text) for d in getattr(part, "departures", ())
    ]


def test_a_verbatim_replay_and_a_click_keep_every_parts_direction():
    """ "ODA in Kenya and basic nutrition aid in Kenya in 2024", Kenya named with no
    direction, so each part reads it as the recipient, the only side holding data. Posting
    every part's entry verbatim states each part's departure again, and a click on any row
    of either part leaves the other part's as it was, with no model call."""
    first = resolve(
        "ODA in Kenya and basic nutrition aid in Kenya in 2024",
        DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(_IN_KENYA,)),
        _oda_and_nutrition(),
    )
    parts = list(first.parts)
    assert [[code for code, *_ in _departures(part)] for part in parts] == [
        ["direction_inferred"],
        ["direction_inferred"],
    ]

    verbatim = _respond_without_model([cast("ResubmitEntry", part.entry) for part in parts])

    assert [_departures(part) for part in verbatim] == [_departures(part) for part in parts]
    clicks = 0
    for clicked, part in enumerate(parts):
        for row in part.sources:
            if row.request is None:
                continue
            after = _respond_without_model(list(cast("DatasetResubmitInput", row.request).entries))
            for index, sibling in enumerate(parts):
                if index != clicked:
                    assert _departures(after[index]) == _departures(sibling), row.key
            clicks += 1
    assert clicks


def _response_warnings(response: Resolution) -> list[tuple[str, str, str]]:
    """The response's warnings and each part's, where the parsed door files a dropped
    qualifier's."""
    warnings = [*response.diagnostics.warnings, *(w for p in response.parts for w in p.warnings)]
    return sorted(
        (w.code, w.message, json.dumps(w.params, sort_keys=True))
        for w in warnings
        if w.code == "query_qualifier_dropped"
    )


def test_a_replay_and_a_click_keep_the_responses_not_applied_qualifier():
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024 in fragile states", the
    reading posting "in fragile states" on both parts, which neither applies, so each part
    warns that it was not applied. Each part records it under its measure, so posting every
    entry verbatim states it again exactly, and a click on a row of the ODA part keeps the
    nutrition part's, as on the parsed door
    (`test_a_replay_and_a_click_keep_a_parsed_parts_not_applied_qualifier`)."""
    phrase = "in fragile states"
    first = resolve(
        "ODA to Kenya and basic nutrition aid to Kenya in 2024 in fragile states",
        DefaultSeatLLM(
            "ODA", "basic nutrition aid", dropped=(phrase,), date=IN_2024, entities=(TO_KENYA,)
        ),
        _oda_and_nutrition(),
    )
    stated = _response_warnings(first)
    assert [(code, phrase in message) for code, message, _ in stated] == [
        ("query_qualifier_dropped", True)
    ] * 2
    parts = _definite(first.parts)

    def replayed(request: DatasetResubmitInput) -> Resolution:
        return offline_resolve(
            ResolveRequest(input=request, response_options=ResolveOptions()),
            graph=_oda_and_nutrition(),
            llm=_NoCallLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )

    verbatim = replayed(
        DatasetResubmitInput(entries=[cast("ResubmitEntry", part.entry) for part in parts])
    )
    assert _response_warnings(verbatim) == stated
    offered = [row for row in parts[0].sources if row.request is not None]
    assert offered
    nutrition = [w.message for w in parts[1].warnings if w.code == "query_qualifier_dropped"]
    for row in offered:
        _, sibling = replayed(cast("DatasetResubmitInput", row.request)).parts
        kept = [w.message for w in sibling.warnings if w.code == "query_qualifier_dropped"]
        assert kept == nutrition, row.key


def test_a_replay_and_a_click_keep_a_parsed_parts_not_applied_qualifier():
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024 in fragile states", posted as
    two parsed parts each qualified "in fragile states", which neither applies, so each part
    warns that it was not applied. Each part records the warning under its measure, so
    posting every entry verbatim states every part's warnings again, and a click on a row of
    the ODA part leaves the nutrition part's as they were, with no model call."""
    query = "ODA to Kenya and basic nutrition aid to Kenya in 2024 in fragile states"
    kenya = [ParsedEntity(text="Kenya", role_text="to")]
    first = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                raw_query=query,
                user_message=query,
                parts=[
                    ParsedPart(
                        variable_text=variable,
                        entities=kenya,
                        time_text="2024",
                        qualifiers=["in fragile states"],
                    )
                    for variable in ("ODA", "basic nutrition aid")
                ],
            ),
            response_options=ResolveOptions(),
        ),
        graph=_oda_and_nutrition(),
        llm=DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(first, Resolution), first
    parts = _definite(first.parts)
    oda, nutrition = parts
    for part in parts:
        assert "query_qualifier_dropped" in {w.code for w in part.warnings}, part.variable_text

    verbatim = _rebuilt(
        DatasetResubmitInput(entries=[cast("ResubmitEntry", part.entry) for part in parts])
    )

    assert [_all_warnings(part) for part in verbatim] == [_all_warnings(part) for part in parts]
    offered = [row for row in oda.sources if row.request is not None]
    assert offered
    for row in offered:
        _, sibling = _rebuilt(cast("DatasetResubmitInput", row.request))
        assert _all_warnings(sibling) == _all_warnings(nutrition), row.key


def test_a_placeholder_entry_logs_the_warnings_it_leaves_out_once_per_request(
    caplog: pytest.LogCaptureFixture,
):
    """A no_data part stating more warnings than a placeholder entry carries posts the
    first `MAX_PLACEHOLDER_WARNINGS` of them and logs the count left out at WARNING, once
    in a request however many entries leave some out."""
    warnings = [
        Warning(code="slot_defaulted", severity="info", message=f"note {n}") for n in range(40)
    ]
    part = NoDataPart(
        status="no_data",
        no_data=NoData(reason="entity_not_resolved"),
        variable_text="aid",
        warnings=warnings,
    )

    with caplog.at_level(logging.WARNING, logger="search.engine.asked"), noting_left_out_once():
        entries = [wire_module.with_entry(part, None).entry for _ in range(2)]

    for entry in entries:
        assert isinstance(entry, ResubmitPlaceholderEntry)
        assert entry.warnings == warnings[:MAX_PLACEHOLDER_WARNINGS]
    assert [
        (log.record, log.field, log.left_out)
        for log in caplog.records
        if log.name == "search.engine.asked"
    ] == [("placeholder entry", "warnings", 40 - MAX_PLACEHOLDER_WARNINGS)]
