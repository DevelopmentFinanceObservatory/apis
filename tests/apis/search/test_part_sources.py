"""The sources a part lists and the identities they read (`Part.sources`,
`sources.wire.with_sources`).

The offline tests read `test_minted_sources`' release and coverage: DAC2a's net and gross ODA
from the UK and France to Kenya, the CRS's basic nutrition and humanitarian disbursements,
and the FCDO's IATI disbursements to Kenya and Uganda, each in 2022 to 2025. The unit tests
build parts by hand and mint each from a fixed menu.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Sequence
from datetime import date
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.families.dataset_content import content_names
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveOptions,
    ResolveRequest,
    SourceMention,
)
from dfo_apis.search.models.response import (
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
from dfo_apis.search.models.spec.scope import PartScope
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import (
    identity_spec_id,
)
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    IdentityWindowRange,
)
from dfo_apis.search.reading.matches.exclusion_admission import (
    ExcludedSource,
    LeftOut,
)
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
from search.engine import core as search_core
from search.engine.entry import exclusions, parsed_fields
from search.engine.envelope import make_query_echo
from search.engine.region import phase_answer, phase_election
from search.engine.region.result import RegionResult
from search.engine.response_cache_keys import from_entry, to_entry
from search.engine.sources import wire as wire_module
from search.engine.sources.mint import MintedSource, PartOrigin, SourceOffer
from search.engine.sources.wire import with_sources
from search.engine.withheld_figures import withhold
from tests.apis.search.support._described import describe_request, described, edited_scope
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    make_request,
    offline_resolve,
)
from tests.apis.search.support._held_loop import HeldLoop
from tests.apis.search.support._merged import answered_together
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


def _described(identity: BaseIdentity) -> DefinitePart:
    """The definite part a describe of `identity` answers."""
    part = described(
        identity,
        ResolveOptions(),
        graph=minted_graph("ODA"),
        llm=_NoCallLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(part, DefinitePart), part
    return part


def _definite(parts: Sequence[Part]) -> list[DefinitePart]:
    for part in parts:
        assert isinstance(part, DefinitePart), part
    return list(parts)  # type: ignore[arg-type]  # each asserted definite above


def _together(*documents: dict) -> list[DefinitePart]:
    """The parts of one answer to the definitions `documents`."""
    response = answered_together(
        [BaseIdentity.model_validate(document) for document in documents],
        ResolveOptions(),
        graph=minted_graph("ODA"),
        llm=_NoCallLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return _definite(response.parts)


def _menu(part: Part) -> list[tuple[str, str, str, bool]]:
    """Each row's key, kind, status and whether it is current."""
    return [(row.key, row.kind, row.status, row.current) for row in part.sources]


def _row(part: Part, key: str) -> PartSource:
    (row,) = (row for row in part.sources if row.key == key)
    return row


def _offered(part: Part) -> list[PartSource]:
    """The rows of `part` another source answers."""
    return [row for row in part.sources if row.status == "offered" and not row.current]


def _assert_every_offered_row_answers(part: Part) -> None:
    """The dataset each offered row reads answers the Spec the row names, on the row's measure
    label, years and series."""
    offered = _offered(part)
    assert offered
    for row in offered:
        assert row.identity is not None
        answered = _described(row.identity).spec
        assert answered.resolved.measure_label == row.measure_label, row.key
        if row.kind == "equivalent":
            assert answered.definition.identity == (row.served or row.identity), row.key
            window = (
                None if answered.resolved.download is None else answered.resolved.download.window
            )
            assert window is not None and row.years is not None, row.key
            assert (window.start_year, window.end_year) == (row.years.first, row.years.last)
            headline = answered.resolved.headline
            assert (None if headline is None else headline.series) == row.series, row.key


def test_every_offered_row_of_a_question_answers_its_spec_and_measure():
    """ "ODA to Kenya in 2024" lists every dataset of its quantity in serving order. The
    answer's own DAC2a row is current; IATI is offered on its gross disbursements, marked as
    another measure; the others are greyed with their reason and no identity. The dataset
    each offered row reads answers the row."""
    part = asked_part("ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)

    assert _menu(part) == [
        (CRS, "equivalent", "greyed", False),
        (_DAC1, "equivalent", "greyed", False),
        (DAC2A, "equivalent", "offered", True),
        (_DAC2B, "equivalent", "greyed", False),
        (IATI, "equivalent", "offered", False),
    ]
    for row in part.sources:
        assert (row.identity is None) is (row.status == "greyed"), row.key
        assert (row.reason is None) is (row.status == "offered"), row.key
        assert row.label == get_index().datasets[row.key].label
    assert _row(part, _DAC2B).reason == "no_counterpart"
    iati = _row(part, IATI)
    assert (iati.measure_differs, iati.caveats) == (True, ["overlapping_reporters"])
    assert iati.years is not None and (iati.years.first, iati.years.last) == (2024, 2024)
    _assert_every_offered_row_answers(part)


def test_a_described_part_mints_every_row_with_no_words_and_route_4_offers_them():
    """A described part has no words, and no row fails to mint: each offered row carries the
    identity it reads, the dataset that identity defines answers the row, and route 4's source
    alternatives offer each one."""
    identity = BaseIdentity.model_validate(dac2a("DAC2aAidType216"))
    response = offline_resolve(
        describe_request(identity, ResolveOptions()),
        graph=minted_graph("ODA"),
        llm=_NoCallLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    (described_part,) = _definite(response.parts)

    assert described_part.variable_text is None
    assert [row.key for row in described_part.sources if row.current] == [DAC2A]
    assert all(row.reason != "mint_failed" for row in described_part.sources)
    _assert_every_offered_row_answers(described_part)
    offered = _offered(described_part)
    for row in offered:
        # The v1 wire leaves the identity out.
        assert "identity" not in row.model_dump(mode="json", exclude_none=True)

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


@pytest.mark.parametrize("question", ["asked", "described"])
def test_a_cached_answer_offers_the_same_source_rows_as_the_answer_it_stored(
    question: str,
) -> None:
    """The response cache `/v2` shares stores each source row's identity beside the v1 bytes, so an
    answer rebuilt from its entry carries every row's minted identity and offers route 4 the same source alternatives as the answer it stored, a described part's
    rows included."""
    if question == "described":
        response = offline_resolve(
            describe_request(
                BaseIdentity.model_validate(dac2a("DAC2aAidType216")), ResolveOptions()
            ),
            graph=minted_graph("ODA"),
            llm=_NoCallLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
    else:
        response = resolve(
            "ODA to Kenya in 2024",
            DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
            minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
        )
    restored = from_entry(
        to_entry(response, row_identities=True)[0],
        query=None,
        extract_skipped=False,
        start_ms=0,
        llm_usage=None,
    )

    (part,) = _definite(response.parts)
    (again,) = _definite(restored.parts)
    offered = [row for row in part.sources if row.status == "offered" and not row.current]
    assert offered
    assert all(row.identity is not None for row in offered)
    assert [row.identity for row in again.sources] == [row.identity for row in part.sources]
    assert _source_alternatives(restored) == _source_alternatives(response)


def test_every_part_of_an_answer_lists_its_own_rows():
    """Two parts, DAC2a's humanitarian aid and the CRS's: each lists the rows of its own
    answer, and the dataset each offered row reads answers the row."""
    parts = _together(dac2a("DAC2aAidType216"), crs_humanitarian())

    assert [[row.key for row in part.sources if row.current] for part in parts] == [[DAC2A], [CRS]]
    for part in parts:
        _assert_every_offered_row_answers(part)


def test_every_part_of_a_question_lists_its_own_rows():
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024" answers DAC2a's ODA, its
    measure elected, and the CRS's basic nutrition aid. The ODA part offers IATI on its own
    measure, and the answer states the time its rows took to mint."""
    llm = DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(TO_KENYA,))
    response = resolve(
        "ODA to Kenya and basic nutrition aid to Kenya in 2024", llm, _oda_and_nutrition()
    )
    parts = _definite(response.parts)

    assert [[row.key for row in part.sources if row.current] for part in parts] == [[DAC2A], [CRS]]
    assert _row(parts[0], IATI).measure_differs
    for part in parts:
        _assert_every_offered_row_answers(part)
    timing = response.diagnostics.timing_ms
    assert timing is not None and timing.by_step is not None and "sources" in timing.by_step


def test_a_listing_past_the_deadline_leaves_every_part_answered_and_listing_none(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024" answers DAC2a's ODA, its
    measure elected, and refuses basic nutrition aid. With the sources listing past the
    deadline, neither part lists a row, and each answers as it would with its rows."""

    def past_deadline(*_args: object, **_kwargs: object) -> Resolution:
        raise TimeoutError

    monkeypatch.setattr(wire_module, "response_with_sources", past_deadline)
    llm = DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(TO_KENYA,))
    graph = minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS)

    oda, refused = resolve(
        "ODA to Kenya and basic nutrition aid to Kenya in 2024", llm, graph
    ).parts

    assert isinstance(oda, DefinitePart) and isinstance(refused, NoDataPart)
    assert (oda.sources, refused.sources) == ([], [])
    assert oda.asked is not None and {m.kind for m in oda.asked.measure} == {"elected"}
    assert refused.restatement is not None


def test_a_no_observations_refusal_lists_the_sources_of_its_flagged_series():
    """DAC2a holds no ODA to Uganda, so the part finds no observations and flags DAC2a's
    series. IATI holds the FCDO's disbursements to Uganda in 2024 and is offered, and the
    dataset its row reads answers."""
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

    assert part.restatement is not None

    iati = _row(part, IATI)
    assert iati.status == "offered" and iati.identity is not None
    assert iati.identity.entities["destination"] == [UGA]
    _assert_every_offered_row_answers(part)


# ---------------------------------------------------------------------------
# Unit tests: rows built from fixed menus
# ---------------------------------------------------------------------------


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


def _offer(origin: PartOrigin, dataset: str, *, home: bool) -> SourceOffer:
    identity = origin.identity if home else BaseIdentity.model_validate(_identity(f"in-{dataset}"))
    return SourceOffer(
        dataset=dataset,
        identity=identity,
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
    )
    region.spec = specs[0] if specs else None
    return cast("RegionResult", region)


def _with_sources(parts: list[Part], own: Sequence[dict | None]) -> list[Part]:
    """`parts` with their sources, built as the doors build them (`wire.part_readings`), each
    part's region holding its answer before any merge in `own`, else its Spec."""
    regions = [_region(part, spec) for part, spec in zip(parts, own, strict=True)]
    return with_sources(
        parts,
        wire_module.part_readings(regions, parts),
        identity_version="spec1",
        coverage=search_core.get_coverage_service().snapshot(),
    )


def test_each_part_mints_from_its_own_answer(fixed_menu: list[PartOrigin]):
    """A definite part mints its rows from its answer, a part folded into another one from the
    answer it had before the merge. A refusal with no flagged series lists none, and an
    unsupported part has no sources."""
    parts = _parts(
        _definite_payload("ODA", _spec("s-ODA")),
        _definite_payload("ODA to Uganda", _spec("s-ODA")),
        {
            "status": "no_data",
            "variable_text": "grants",
            "no_data": {"reason": "no_observations"},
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
        },
    )

    built = _with_sources(parts, [None, _spec("s-uganda", "uganda"), None, None])

    assert [origin.identity for origin in fixed_menu] == [
        BaseIdentity.model_validate(_identity(population)) for population in ("sh1", "uganda")
    ]
    assert [bool(getattr(part, "sources", None)) for part in built] == [True, True, False, False]


def test_same_series_rows_project_the_provenance_facet_options(monkeypatch: pytest.MonkeyPatch):
    """The Spec's provenance facet options become same_series rows after the minted rows,
    leaving out a publisher a minted row names, the minted IATI's member publisher the FCDO
    included. The answer's own provenance is current;
    another reads the answer's identity with that provenance pinned.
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
    pinned = _row(built, weo["ref"]).identity
    assert pinned is not None
    assert pinned.model_dump(mode="json", exclude_none=True)["facets"] == {
        "provenance": {"state": "value", "ref": weo["ref"]}
    }
    assert _row(built, weo["ref"]).measure_label == "current US dollars"


def test_a_described_part_lists_its_same_series_publishers_with_their_identities(
    monkeypatch: pytest.MonkeyPatch,
):
    """The publishers a described dataset's Spec lists are its alternatives as for a question:
    each same_series row carries the stored definition's identity with its provenance pinned,
    and the answer's own is current."""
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
    stored = cast("DefinitePart", parts[0]).spec.definition.identity
    for row in built.sources:
        assert row.identity is not None
        assert row.identity.model_dump(mode="json", exclude_none=True) == {
            **stored.model_dump(mode="json", exclude_none=True),
            "facets": {"provenance": {"state": "value", "ref": row.key}},
        }


def test_a_part_alone_lists_the_publishers_of_its_own_spec(monkeypatch: pytest.MonkeyPatch):
    """A part's provenance facet options add same_series rows to that part's list alone: the
    other part keeps its minted row."""
    wdi = {"ref": "dataset/WDI", "label": "World Development Indicators"}
    weo = {"ref": "dataset/WEO", "label": "World Economic Outlook"}
    options = [{"value": {"ref": ref, "value_kind": "source"}} for ref in (wdi, weo)]
    spec = _spec(
        "s-gdp",
        facets={"provenance": {"basis": "fallback", "ref": wdi["ref"], "label": wdi["label"]}},
        facet_options=[
            {"axis": "provenance", "options": options, "truncated": False, "source": "observed"}
        ],
    )
    monkeypatch.setattr(
        wire_module, "mint_sources", lambda origin, **_: (_offer(origin, IATI, home=False),)
    )

    gdp, debt = _with_sources(
        _parts(_definite_payload("GDP", spec), _definite_payload("debt", _spec("s-debt", "debt"))),
        [None, None],
    )

    assert [(row.key, row.kind, row.current) for row in gdp.sources] == [
        (IATI, "equivalent", False),
        (wdi["ref"], "same_series", True),
        (weo["ref"], "same_series", False),
    ]
    assert [(row.key, row.kind) for row in debt.sources] == [(IATI, "equivalent")]


def test_a_merged_part_lists_the_publishers_of_the_merged_answer_alone(
    monkeypatch: pytest.MonkeyPatch,
):
    """A merged part's rows follow the merged Spec's provenance options, in that Spec's order.
    A publisher the part's own answer lists and the merged one withholds adds no row. Every row
    has the part's own identity."""

    def options(*names: str) -> list[dict[str, Any]]:
        refs = [{"ref": f"dataset/{name}", "label": f"Publisher {name}"} for name in names]
        values = [{"value": {"ref": ref, "value_kind": "source"}} for ref in refs]
        return [{"axis": "provenance", "options": values, "truncated": False, "source": "observed"}]

    own = _spec("s-own", "own", facet_options=options("A", "B", "C"))
    merged = _spec("s-merged", "merged", facet_options=options("C", "A"))
    monkeypatch.setattr(wire_module, "mint_sources", lambda origin, **_: ())
    (part,) = _parts(_definite_payload("GDP", merged))
    assert isinstance(part, DefinitePart)

    reading = wire_module.part_reading(_region(part, own), part)
    (listed,) = _with_sources([part], [own])

    own_identity = Spec.model_validate(own).definition.identity
    assert part.asked is not None
    assert reading == wire_module.PartReading(
        origin=PartOrigin(
            identity=own_identity,
            entity_groups=None,
            assumptions=part.assumptions,
            asked=part.asked,
        ),
        excluded=frozenset(),
        publishers=(
            GraphRef(ref="dataset/C", label="Publisher C"),
            GraphRef(ref="dataset/A", label="Publisher A"),
        ),
    )
    assert [row.key for row in listed.sources] == ["dataset/C", "dataset/A"]
    for row in listed.sources:
        assert row.identity == own_identity.model_copy(
            update={"facets": {"provenance": IdentityBindingValue(ref=row.key)}}
        )


def test_an_answer_with_option_coverage_lists_its_same_series_rows(
    monkeypatch: pytest.MonkeyPatch,
):
    """Asked with option coverage, "basic nutrition aid to Kenya in 2024" (the CRS) lists its
    equivalent rows, then the publisher no equivalent row names, offered on the answer's
    identity with that publisher pinned."""
    other = {"ref": "dataset/OtherPublisher", "label": "Other publisher"}
    options = FacetOptions(
        axis="provenance",
        options=[
            SlotOption(value={"ref": ref, "value_kind": "source"})
            for ref in ({"ref": CRS, "label": "OECD CRS"}, other)
        ],
        truncated=False,
        source="observed",
    )
    monkeypatch.setattr(
        phase_answer, "_maybe_build_facet_options", lambda *_a, **_k: ([options], None)
    )
    variable = "basic nutrition aid"
    request = make_request(f"{variable} to Kenya in 2024").model_copy(
        update={"response_options": ResolveOptions(include_option_coverage=True)}
    )

    response = offline_resolve(
        request,
        graph=minted_graph(variable, CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
        llm=DefaultSeatLLM(variable, date=IN_2024, entities=(TO_KENYA,)),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    *equivalent, added = part.sources
    assert equivalent
    assert {row.kind for row in equivalent} == {"equivalent"}
    assert (added.key, added.kind, added.current, added.status) == (
        other["ref"],
        "same_series",
        False,
        "offered",
    )
    assert added.identity is not None
    assert added.identity.facets == {"provenance": IdentityBindingValue(ref=other["ref"])}
    sent = json.loads(response.model_dump_json())["parts"][0]["sources"]
    assert sent[-1]["key"] == other["ref"]


def test_two_merged_parts_each_list_the_rows_of_their_own_answer(
    monkeypatch: pytest.MonkeyPatch,
):
    """DAC2a's ODA from the UK to Kenya and to Uganda answer one merged Spec. Each part mints
    from its own answer before the merge, so its rows read its own recipient alone."""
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

    parts = _together(dac2a("DAC2aAidType206"), uganda)

    assert parts[0].spec.spec_id == parts[1].spec.spec_id
    assert _menu(parts[0]) == _menu(parts[1])
    for part, place in zip(parts, (KEN, UGA), strict=True):
        assert IATI in [row.key for row in _offered(part)]
        for row in _offered(part):
            assert row.identity is not None
            assert row.identity.entities["destination"] == [place], row.key
        _assert_every_offered_row_answers(part)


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
        monkeypatch.setattr(wire_module, "_origin", fail(wire_module._origin))
    else:
        monkeypatch.setattr(wire_module, "_same_series", fail(wire_module._same_series))

    built = _with_sources(parts, [None, None])

    assert built[0].sources == []
    assert _row(built[1], IATI).status == "offered"


def test_sources_finished_while_the_loop_was_held_are_kept(
    monkeypatch: pytest.MonkeyPatch, held_loop: HeldLoop
):
    """Other work holds the loop past the deadline's timer and the sources are built inside
    the hold, so the answer keeps them."""
    response = Resolution.model_validate(
        base_response(parts=[_definite_payload("ODA", _spec("s-ODA"))])
    )
    listed = response.model_copy(
        update={"query_echo": make_query_echo("listed", extract_skipped=False)}
    )
    monkeypatch.setattr(wire_module, "response_with_sources", lambda *_a, **_k: listed)

    async def build() -> object:
        return await wire_module.listed_sources(
            response,
            [],
            identity_version="spec1",
            coverage=cast(Any, None),
            deadline=time.monotonic() + 600.0,
        )

    built = asyncio.run(build())

    assert built is listed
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


def test_a_question_naming_a_dataset_offers_the_others_as_equivalent_rows(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya from the CRS in 2024" answers the CRS. Its
    equivalent rows offer the other datasets of its quantity, DAC2a and IATI among them,
    each as a minted identity that answers its row. The reading names the CRS as
    the part's source."""
    graph = minted_graph("ODA", DAC2A_NET_ODA, CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)
    llm = DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,))
    llm._reading["parts"][0]["sources"] = [{"name": "CRS"}]
    (named,) = _definite(resolve("ODA to Kenya from the CRS in 2024", llm, graph).parts)

    assert [row.key for row in named.sources if row.current] == [CRS]
    assert [row.key for row in _offered(named)] == [DAC2A, IATI]
    _assert_every_offered_row_answers(named)


@pytest.mark.parametrize(
    ("named", "excluded", "echoed"),
    [(None, DAC2A, [DAC2A]), (CRS, IATI, [])],
    ids=["dac2a", "iati"],
)
def test_a_question_excluding_a_table_offers_no_row_from_it(
    named: str | None, excluded: str, echoed: list[str]
):
    """ "ODA to Kenya in 2024, excluding DAC2a" answers the CRS. DAC2a, the table its
    bilateral composite reads, greys `source_excluded`, and the part states it in
    `excluded_sources`. "ODA to Kenya from the CRS in 2024, excluding IATI" states none there,
    since no composite reads IATI: IATI greys from what the question asked
    (`PartAsked.excluded_datasets`)."""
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
    _assert_every_offered_row_answers(answer)


def test_a_place_edit_of_a_latest_answer_is_served_the_latest_year_of_the_new_place(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya, latest year" reads DAC2a's bilateral composite over the one year it
    elects for Kenya, 2025. The base of its scope keeps the latest window, so an edit of the
    place to Uganda, where DAC2a holds data to 2023, is served 2023."""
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
    assert first.spec.resolved.scope_choices is not None
    base = first.spec.resolved.scope_choices.base.identity
    assert base.requested_window.kind == "latest"

    moved = base.model_copy(update={"entities": {**base.entities, "destination": [UGA]}})
    edited = edited_scope(moved)

    assert isinstance(edited, PartScope), edited
    assert edited.compiled.identity.requested_window == IdentityWindowRange(
        start_year=2023, end_year=2023
    )


def test_a_composite_row_for_the_latest_year_is_withheld_under_every_id_it_has():
    """Beside IATI, DAC2a's bilateral composite reads the latest window and states the figures of
    the one year it elects. A takedown on `/v2` withdraws that dataset under its version 2 ids."""
    document = iati_disbursements() | {"requested_window": {"kind": "latest"}}
    part = _described(BaseIdentity.model_validate(document))
    row = _row(part, DAC2A)
    assert row.years is not None and row.series is not None and not row.current
    assert row.identity is not None and row.identity.requested_window.kind == "latest"
    assert row.spec_id is not None
    edited = edited_scope(row.identity)
    assert isinstance(edited, PartScope), edited
    answered = _described(edited.compiled.identity)
    assert answered.spec.spec_id == row.spec_id != identity_spec_id(row.identity)
    identity = answered.spec.definition.identity
    imported = public_base(
        identity.model_dump(mode="json", exclude_none=True), rules=runtime.enabled_rules()
    )
    with admitting(2):
        version_2 = BaseIdentity.model_validate(runtime.registry_projection(imported, "2"))
        ids = {identity_spec_id(version_2), *content_names(version_2)}

    for withdrawn in (frozenset({answered.spec.spec_id}), frozenset(ids)):
        held = withhold(Resolution.model_construct(parts=[part]), withdrawn)
        (after,) = _definite(held.shown.parts)
        bare = _row(after, DAC2A)
        assert (bare.years, bare.series) == (None, None)
        assert after.spec == part.spec


class _NoCallLLM:
    """A model a described part never calls."""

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
    monkeypatch: pytest.MonkeyPatch, parties: frozenset[str], *, source: str | None = None
) -> list[DefinitePart]:
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024", answered by the raw-text
    door from DAC2a and the CRS, with "excluding the FCDO" read as leaving the FCDO out of
    both parts as a source, by its bare name, the entity pack storing `parties` for it. The
    ODA is asked "from `source`" where one is given. The reading posts "excluding the FCDO" on both parts, and the stretch is the one the door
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
    llm = DefaultSeatLLM(
        "ODA",
        "basic nutrition aid",
        date=IN_2024,
        entities=(TO_KENYA,),
        dropped=(_EXCLUDING_THE_FCDO,),
    )
    asked_from = ""
    if source is not None:
        llm._reading["parts"][0]["sources"] = [{"name": source}]
        asked_from = f" from {source}"
    response = resolve(
        f"ODA to Kenya{asked_from} and basic nutrition aid to Kenya in 2024",
        llm,
        _oda_and_nutrition(),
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


@pytest.mark.parametrize("others", [0, 40], ids=["two-parties", "many-parties"])
def test_each_part_warns_of_an_excluded_organisation_it_may_count(
    monkeypatch: pytest.MonkeyPatch, others: int
):
    """The FCDO, as the UK, may be a provider of both answers, whose parts each warn under
    their own spec_id, however many parties the entity pack stores for it."""
    owners = frozenset({GBR, FCDO_PARTY, *(f"zz/party/{i:02d}" for i in range(others))})

    parts = _excluding_the_fcdo(monkeypatch, owners)

    assert [_exclusion_warnings(part) for part in parts] == [
        [(part.spec.spec_id, _FCDO_ELIGIBLE)] for part in parts
    ]


def test_a_part_warns_of_an_organisation_for_the_roles_of_the_dataset_it_reads(
    monkeypatch: pytest.MonkeyPatch,
):
    """The FCDO's one party, the FCDO itself, is no donor of DAC2a or the CRS, so their answers
    warn nothing. IATI, which the FCDO publishes as a provider, warns that its providers may
    include the FCDO."""
    party = frozenset({FCDO_PARTY})
    parts = _excluding_the_fcdo(monkeypatch, party)
    assert [_exclusion_warnings(part) for part in parts] == [[], []]

    from_iati, _nutrition = _excluding_the_fcdo(monkeypatch, party, source="IATI")

    assert [row.key for row in from_iati.sources if row.current] == [IATI]
    assert _exclusion_warnings(from_iati) == [(from_iati.spec.spec_id, _FCDO_ELIGIBLE)]


def test_an_exclusion_that_removed_nothing_is_stated_as_not_applied():
    """ "ODA to Kenya in 2024, excluding the CRS" answers DAC2a's net ODA, which the CRS's
    exclusion removed nothing from, so it warns that the exclusion was not applied, with
    params {exclusion}."""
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


def test_an_excluded_organisation_no_data_comes_from_is_still_counted(
    bind_catalogue: Callable[[Catalogue], None],
):
    """ "ODA to Kenya in 2024 excluding the World Bank" answers DAC2a's total of the official
    donors. No data the question reads comes from the World Bank, and the total counts its
    IDA and IBRD, so the warning names it as a provider and the sentence says the figure can
    include it, also where the reader posts the words as a qualifier."""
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


def test_a_part_warns_of_a_weak_match_beside_its_excluded_organisation(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024", "excluding the FCDO" left
    out of both, with each reading's match to the words weak. Every part warns
    retrieval_score_weak and that its providers may include the FCDO."""
    monkeypatch.setattr(phase_election, "_representative_score_is_weak", lambda _score: True)

    for part in _excluding_the_fcdo(monkeypatch, frozenset({GBR, FCDO_PARTY})):
        assert {"retrieval_score_weak", "query_qualifier_dropped"} <= {
            w.code for w in part.warnings
        }, part.variable_text


_IN_KENYA = entity("Kenya")


def test_every_part_states_the_direction_it_read_a_place_on():
    """ "ODA in Kenya and basic nutrition aid in Kenya in 2024", Kenya named with no
    direction, so each part reads it as the recipient, the only side holding data."""
    response = resolve(
        "ODA in Kenya and basic nutrition aid in Kenya in 2024",
        DefaultSeatLLM("ODA", "basic nutrition aid", date=IN_2024, entities=(_IN_KENYA,)),
        _oda_and_nutrition(),
    )

    assert [[d.code for d in part.departures] for part in _definite(response.parts)] == [
        ["direction_inferred"],
        ["direction_inferred"],
    ]


def _response_warnings(response: Resolution) -> list[tuple[str, str, str]]:
    """The response's warnings and each part's, where the parsed door files a dropped
    qualifier's."""
    warnings = [*response.diagnostics.warnings, *(w for p in response.parts for w in p.warnings)]
    return sorted(
        (w.code, w.message, json.dumps(w.params, sort_keys=True))
        for w in warnings
        if w.code == "query_qualifier_dropped"
    )


def test_every_part_states_the_qualifier_the_question_left_unapplied():
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024 in fragile states", the
    reading posting "in fragile states" on both parts, which neither applies, so each part
    warns that it was not applied, as on the parsed door
    (`test_every_parsed_part_states_the_qualifier_it_left_unapplied`)."""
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


def test_every_parsed_part_states_the_qualifier_it_left_unapplied():
    """ "ODA to Kenya and basic nutrition aid to Kenya in 2024 in fragile states", posted as
    two parsed parts each qualified "in fragile states", which neither applies, so each part
    warns that it was not applied."""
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
    for part in _definite(first.parts):
        assert "query_qualifier_dropped" in {w.code for w in part.warnings}, part.variable_text
