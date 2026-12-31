"""The provider axis: a named donor's total of a CRS sector counts its bilateral flows plus
its imputed share of multilateral spending when both tables cover the years asked for; a
window the imputed table covers in part offers the inclusive scope over the years it covers,
which a switch or a stated scope applies; a typed "bilateral" applies; a latest window elects
the latest year both tables cover; and a resubmit of a composite with its own entries keeps its spec_id.

The parts resolve through the parsed door over the fixture graph of `test_basis`: CRS health
members under CRS 120 and 130 from the United States to Kenya. The imputed multilateral table
holds two health members of its own, which only the code index and the coverage snapshot
read, as the deployed service reads them.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from typing import cast

import pytest

from dfo_apis.search.models.parts.asked import MAX_EXCLUDED_DATASETS, MAX_MEASURE_AXES
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    MAX_EXCLUDED_SOURCES,
    DatasetResubmitInput,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    PartOrigin,
    ResolveRequest,
    ResubmitIdentityEntry,
    SourceMention,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Resolution,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
    PartScope,
    ProviderBinding,
    ScopeChoice,
    SlotBinding,
    TextOrigin,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityWindowLatest,
    IdentityWindowRange,
)
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.parts.departures import departure_text
from dfo_apis.search.retrieval.units import departures
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.search.scope.axes import provider, provider_options
from dfo_apis.search.scope.axes.basis import BASIS_RULE
from dfo_apis.search.scope.axes.provider import (
    elect_latest_window,
    provider_rule,
    settle_provider,
    settled,
    without_unoffered_multilateral,
)
from dfo_apis.search.scope.axes.provider_options import (
    inclusive_reach,
    not_offered,
)
from dfo_apis.search.scope.build import build_part_scope
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.composite import composite_exclusions
from dfo_apis.search.scope.edits import ScopeTableError, apply_binding
from dfo_apis.search.scope.rules import AXIS_RULES
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_apis.search.scope.tables import AxisTable, PartFacts, ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, scoped_reads
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    CompositeNotServable,
    component_identities,
)
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BILATERAL_SOURCES,
    INCLUSIVE_SOURCES,
    OPTION_LABELS,
    PROVIDER_CONVENTIONS,
    PROVIDER_SCOPE_RULES,
    PUBLISHED_PROVIDER_SCOPES,
    ProviderScope,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from search.engine.asked import excluded_datasets_of
from search.engine.assemble import ScopeNotServedError, with_scope_choices
from search.engine.entry import dataset_resubmit
from search.engine.events import DoneEvent, ResponseEvent
from search.engine.region import pipeline
from search.engine.region.result import RegionResult
from search.engine.region.scope_decision import (
    ScopeDecision,
    carries_withheld,
    decide_scope,
    stated_scope_warnings,
)
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope._axes import carried, explicit, switch
from tests.apis.search.scope.test_basis import _crs_member, _graph, _PickingLLM
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_events, offline_resolve
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import FakeGraph

_USA = "country/USA"
_KEN = "country/KEN"
_CRS = "provenance/OECDCreditorReportingSystem"
_IMPUTED = "provenance/ONEImputedMultilateralSectors"
_DAC2A = "provenance/OECDDAC2A"
_INCLUSIVE_SOURCE = "provenance/ONEBilateralAndImputedMultilateral"
_ODA = "CRSTypeOfFlow10"

_CRS_MEMBERS = tuple(
    _crs_member(
        code,
        measured_property="amount",
        netting="Gross",
        flow=_ODA,
        modality="CRSCooperationModalityA01",
    )
    for code in ("CRSPurposeCode120", "CRSPurposeCode130")
)
_IMPUTED_MEMBERS = (
    "AttributedAmount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_DAC2aAidType106_"
    "CRSPurposeCode12110_Nominal",
    "AttributedAmount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_DAC2aAidType106_"
    "CRSPurposeCode13010_Nominal",
)
_BILATERAL_YEARS = tuple(range(2005, 2025))
_FLOW = RoleNames(donor="financingProvider", recipient="financingRecipient")


def _coverage_rows(imputed_years: Sequence[int]) -> tuple[list, dict]:
    """CRS health series from the United States to Kenya in every year from 2005 to 2024,
    and imputed multilateral health series in `imputed_years`, with their role names and
    facets."""
    rows = [
        *((dcid, "crs", _USA, _KEN, list(_BILATERAL_YEARS)) for dcid in _CRS_MEMBERS),
        *((dcid, "imputed", _USA, _KEN, list(imputed_years)) for dcid in _IMPUTED_MEMBERS),
    ]
    return rows, {
        "role_names": dict.fromkeys((*_CRS_MEMBERS, *_IMPUTED_MEMBERS), _FLOW),
        "facet_metadata": {
            "crs": FacetMetadata(provenance_id=_CRS, unit="USD"),
            "imputed": FacetMetadata(provenance_id=_IMPUTED, unit="USD"),
        },
    }


def _cover(monkeypatch: pytest.MonkeyPatch, imputed_years: Sequence[int]) -> None:
    rows, extra = _coverage_rows(imputed_years)
    patch_coverage(monkeypatch, rows, **extra)


def _resolve(request: ResolveRequest, *, identity_version: IdentityVersion = "spec1") -> Spec:
    response = offline_resolve(
        request,
        identity_version=identity_version,
        graph=_graph("health aid", _CRS_MEMBERS),
        llm=_PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part.spec


def _ask(message: str, *, time: str | None, identity_version: IdentityVersion = "spec1") -> Spec:
    return _resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="health aid",
                        entities=[
                            ParsedEntity(text="United States", role_text="from"),
                            ParsedEntity(text="Kenya", role_text="to"),
                        ],
                        time_text=time,
                    )
                ],
                user_message=message,
            )
        ),
        identity_version=identity_version,
    )


def _resubmit(
    identity: BaseIdentity, entries: list[Entry] | None, *, excluded_sources: Sequence[str] = ()
) -> Spec:
    return _resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text="health aid",
                        identity=identity,
                        scope_entries=entries,
                        excluded_sources=list(excluded_sources),
                    )
                ]
            )
        )
    )


def _scope(spec: Spec) -> PartScope:
    scope = spec.resolved.scope_choices
    assert scope is not None
    return scope


def _provider(spec: Spec) -> ScopeChoice:
    (choice,) = (c for c in _scope(spec).choices if c.axis == "provider")
    return choice


def _source(spec: Spec) -> str | None:
    binding = (spec.definition.identity.facets or {}).get("provenance")
    return binding.ref if isinstance(binding, IdentityBindingValue) else None


def _switch(option_id: str, choice: ScopeChoice) -> Entry:
    return Entry(
        axis="provider",
        option_id=option_id,
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=choice.id),
    )


def _answer_warnings(decision: ScopeDecision) -> tuple[Warning, ...]:
    """The warnings a definite answer attaching `decision` carries: the decision's own, then
    the `stated_choice_not_applied` warnings of its scope (`pipeline._with_decided_scope`)."""
    stated = stated_scope_warnings(
        decision.spec_id,
        decision.scope,
        facts=decision.facts,
        withheld=carries_withheld(decision.spec_id, decision.warnings),
    )
    return (*decision.warnings, *stated)


def _served_window_texts(spec: Spec) -> dict[str, object]:
    """The years an answer states it serves: its served date range, its when slot's window,
    and the period its sentence names."""
    served = spec.resolved.stat_vars.data_date_range
    (when,) = (s for s in spec.resolved.slots if s.key.axis == "when")
    window = when.binding.value.time_window
    (token,) = (t for t in spec.resolved.sentence_plan or () if t.axis == "when")
    return {
        "data_date_range": (served.start, served.end) if served is not None else None,
        "when_slot": (window.start_year, window.end_year) if window is not None else None,
        "sentence_when": token.text,
    }


_SCOPE_RULE = {f"provider:{row.scope}": row.rule for row in PROVIDER_SCOPE_RULES}
"""The rule each provider option names on a part the CRS serves where no convention settles
it."""
_RULE_SCOPES = {
    **{row.rule: row.scope for row in PROVIDER_SCOPE_RULES},
    **{row.rule: row.scope for row in PROVIDER_CONVENTIONS},
    **{row.rule: row.scope for row in PUBLISHED_PROVIDER_SCOPES},
}
"""The provider scope each declared provider rule describes."""

_ALL_YEARS = tuple(range(2005, 2025))
_FROM_2011 = tuple(range(2011, 2025))


@pytest.mark.parametrize(
    ("message", "time", "imputed", "active", "provenance", "rule", "inclusive"),
    [
        pytest.param(
            "total health aid from the United States to Kenya, 2015 to 2020",
            "2015-2020",
            _ALL_YEARS,
            "provider:inclusive",
            "default",
            "named_donor_total",
            "available",
            id="named-donor-total-covered",
        ),
        pytest.param(
            "total health aid from the United States to Kenya, 2005 to 2024",
            "2005-2024",
            _FROM_2011,
            "provider:bilateral",
            "default",
            "bilateral_flows",
            "partial",
            id="named-donor-total-shortened",
        ),
        pytest.param(
            "health aid from the United States to Kenya, 2015 to 2020",
            "2015-2020",
            _ALL_YEARS,
            "provider:bilateral",
            "default",
            "bilateral_flows",
            "available",
            id="no-total",
        ),
        pytest.param(
            "total bilateral health aid from the United States to Kenya, 2015 to 2020",
            "2015-2020",
            _ALL_YEARS,
            "provider:bilateral",
            "explicit",
            "bilateral_flows",
            "available",
            id="bilateral-typed",
        ),
        # The request asks for no total, so the convention does not match and the stated
        # scope names its own rule.
        pytest.param(
            "health aid from the United States to Kenya including multilateral, 2015 to 2020",
            "2015-2020",
            _ALL_YEARS,
            "provider:inclusive",
            "explicit",
            "bilateral_plus_imputed",
            "available",
            id="inclusive-typed-no-total",
        ),
        pytest.param(
            "total health aid from the United States to Kenya including multilateral, 2015 to 2020",
            "2015-2020",
            _ALL_YEARS,
            "provider:inclusive",
            "explicit",
            "named_donor_total",
            "available",
            id="inclusive-typed-total",
        ),
    ],
)
def test_the_provider_default_rule(
    monkeypatch, message, time, imputed, active, provenance, rule, inclusive
):
    _cover(monkeypatch, imputed)

    spec = _ask(message, time=time)

    choice = _provider(spec)
    assert (choice.active, choice.provenance, choice.rule) == (active, provenance, rule)
    (option,) = (o for o in choice.options if o.option_id == "provider:inclusive")
    assert option.availability.status == inclusive
    expected_source = _INCLUSIVE_SOURCE if active == "provider:inclusive" else None
    assert _source(spec) == expected_source
    entry = next((e for e in _scope(spec).entries if e.axis == "provider"), None)
    if provenance == "explicit":
        assert entry is not None
        assert entry.option_id == active
    else:
        assert entry is None
    # A resubmit matches no convention: it holds the option the search settled, posted as
    # the identity or chosen by a switch, under the option's own rule.
    own = _SCOPE_RULE[active]
    again = _provider(_resubmit(spec.definition.identity, []))
    assert (again.active, again.rule) == (active, own)
    chosen = _provider(_resubmit(_scope(spec).base.identity, [_switch(active, choice)]))
    assert (chosen.active, chosen.rule) == (active, own)


def test_a_covered_total_answers_the_composite_with_its_components(monkeypatch):
    _cover(monkeypatch, _ALL_YEARS)

    spec = _ask("total health aid from the United States to Kenya, 2015 to 2020", time="2015-2020")

    scope = _scope(spec)
    assert spec.spec_id == scope.compiled.spec_id == scope.id
    assert spec.spec_id == identity_spec_id(spec.definition.identity)
    assert spec.resolved.facets["provenance"].ref == _INCLUSIVE_SOURCE
    assert [(c.role, c.provenance, c.periods) for c in scope.compiled.components] == [
        ("bilateral", _CRS, [(2015, 2020)]),
        ("imputed", _IMPUTED, [(2015, 2020)]),
    ]
    # A mint serves every member of each component's family; two CRS and two imputed of
    # them hold a series from the US to Kenya.
    counts = [c.stat_vars for c in scope.compiled.components]
    assert all(isinstance(count, int) and count >= 2 for count in counts)
    assert spec.resolved.stat_vars.member_count == len(_CRS_MEMBERS) + len(_IMPUTED_MEMBERS)
    assert spec.resolved.stat_vars.served_count == sum(counts)
    headline = spec.resolved.headline
    assert headline is not None
    assert (headline.year, headline.series) == (2020, 4)
    assert [year.year for year in headline.recent_years] == [2020, 2019, 2018]
    components = component_identities(
        get_index(), spec.definition.identity.model_dump(mode="json", exclude_none=True)
    )
    assert components is not None
    assert [
        c.identity.model_dump(mode="json", exclude_none=True) for c in scope.compiled.components
    ] == [dict(c.identity) for c in components]


def test_a_composite_answer_cites_both_tables_and_names_its_measure_by_the_declaration(
    monkeypatch,
):
    _cover(monkeypatch, _ALL_YEARS)
    bilateral = _ask("health aid from the United States to Kenya, 2015 to 2020", time="2015-2020")
    declaration = get_index().composite(_INCLUSIVE_SOURCE)
    assert declaration is not None and bilateral.resolved.measure_label is not None

    spec = _ask("total health aid from the United States to Kenya, 2015 to 2020", time="2015-2020")

    sources = spec.resolved.trace.resolved_sources
    assert [source.ref for source in sources] == [_CRS, _IMPUTED]
    assert spec.resolved.measure_label == (
        f"{bilateral.resolved.measure_label} {declaration.measure_noun}"
    )
    sentence = spec.resolved.rendered_sentence or ""
    assert declaration.measure_noun in sentence
    assert all(source.label.split(" (")[0] in sentence for source in sources)
    # The tables are named with no provider scope, and the concept is the bilateral part's.
    assert spec.resolved.published_tables == " and ".join(source.label for source in sources)
    assert spec.resolved.concept_label == bilateral.resolved.concept_label == "health"


def test_a_window_the_imputed_table_covers_in_part_is_offered_shortened_and_switched_back(
    monkeypatch,
):
    """2005 to 2024 with imputed series from 2011: the inclusive scope is offered over 2011 to
    2024 and the part stays bilateral over 2005 to 2024. A switch compiles a 2011 to 2024
    composite, and the switch back returns the base spec_id."""
    _cover(monkeypatch, _FROM_2011)
    first = _ask("total health aid from the United States to Kenya, 2005 to 2024", time="2005-2024")
    scope = _scope(first)
    choice = _provider(first)
    (inclusive,) = (o for o in choice.options if o.option_id == "provider:inclusive")

    assert inclusive.availability.years == [(2011, 2024)]
    assert inclusive.availability.code == "imputed_coverage"
    assert inclusive.binding.model_dump() == {
        "kind": "provider",
        "scope": "inclusive",
        "window": (2011, 2024),
        "provenance": _INCLUSIVE_SOURCE,
    }
    assert inclusive.label == "bilateral plus imputed multilateral, 2011 to 2024"
    assert choice.active == "provider:bilateral"
    assert first.definition.identity.requested_window == IdentityWindowRange(
        start_year=2005, end_year=2024
    )

    switched = _resubmit(scope.base.identity, [_switch("provider:inclusive", choice)])
    assert _source(switched) == _INCLUSIVE_SOURCE
    assert switched.definition.identity.requested_window == IdentityWindowRange(
        start_year=2011, end_year=2024
    )
    assert _provider(switched).active == "provider:inclusive"
    assert _scope(switched).base.spec_id == first.spec_id

    back = _resubmit(scope.base.identity, [_switch("provider:bilateral", choice)])
    assert back.spec_id == first.spec_id


def _ask_part(
    message: str, *, time: str | None, sources: Sequence[SourceMention] = ()
) -> DefinitePart:
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="health aid",
                        entities=[
                            ParsedEntity(text="United States", role_text="from"),
                            ParsedEntity(text="Kenya", role_text="to"),
                        ],
                        time_text=time,
                        sources=list(sources),
                    )
                ],
                user_message=message,
            )
        ),
        graph=_graph("health aid", _CRS_MEMBERS),
        llm=_PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


_IMPUTED_NAME = "ONE Imputed Multilateral Sectors"
_DAC2A_NAME = "OECD DAC2a"
_NAMES = {_CRS: "Creditor Reporting System", _IMPUTED: _IMPUTED_NAME, _DAC2A: _DAC2A_NAME}
_WITHHELD = ("unavailable", "source_excluded", {"source": _IMPUTED})
_OFFERED = ("available", None, {})
_DROPPED = "query_qualifier_dropped"


def _excluding(
    excluded: str, message: str = "total health aid from the United States to Kenya in 2015"
) -> DefinitePart:
    """The part asking `message` for 2015 that excludes the source `excluded` names, posted
    as a mention, as the raw-text door blanks its words from the question."""
    with bound_catalogue(listing(_NAMES)):
        return _ask_part(
            message, time="2015", sources=[SourceMention(text=excluded, polarity="exclude")]
        )


@pytest.mark.parametrize(
    ("excluded", "source", "inclusive", "echoed", "dropped"),
    [
        pytest.param(_IMPUTED_NAME, _CRS, _WITHHELD, [_IMPUTED], 0, id="imputed-excluded"),
        pytest.param(
            _DAC2A_NAME, _INCLUSIVE_SOURCE, _OFFERED, [_DAC2A], 1, id="other-table-excluded"
        ),
    ],
)
def test_a_composite_reading_an_excluded_table_is_not_offered(
    monkeypatch, excluded, source, inclusive, echoed, dropped
):
    """Each component of a composite reads with no source scope but its own pin, so a part
    excluding the imputed table is not offered the inclusive composite, which would read it
    back: its named donor's covered total reads the CRS alone, and the exclusion, which
    withheld the composite, is applied, so it raises no `query_qualifier_dropped`. Excluding
    DAC2a, whose composites the CRS part reaches none of, leaves the composite and raises
    it. The part echoes the composite tables it excludes."""
    _cover(monkeypatch, _ALL_YEARS)

    part = _excluding(excluded)

    spec = part.spec
    assert _source(spec) == source
    assert _provider_options(spec)["provider:inclusive"] == inclusive
    assert part.excluded_sources == echoed
    assert [w.code for w in part.warnings].count(_DROPPED) == dropped


def test_a_stated_inclusive_scope_beside_the_exclusion_is_dropped(monkeypatch):
    """A question asking for the inclusive scope while excluding the imputed table reads the
    CRS alone and reports the stated entry dropped for the exclusion."""
    _cover(monkeypatch, _ALL_YEARS)

    part = _excluding(
        _IMPUTED_NAME,
        "total health aid from the United States to Kenya including multilateral in 2015",
    )

    scope = _scope(part.spec)
    assert _source(part.spec) == _CRS
    assert _provider(part.spec).active == "provider:bilateral"
    assert [(d.entry.option_id, d.code, d.cause) for d in scope.dropped_entries] == [
        ("provider:inclusive", "stated_choice_not_applied", "source_excluded")
    ]


@pytest.mark.parametrize("echo", [True, False], ids=["echoed", "not-echoed"])
def test_a_resubmit_echoing_the_exclusion_offers_what_the_search_offered(monkeypatch, echo):
    """A switch posted over the part's base with its `excluded_sources` echoed withholds the
    composite as the search did, and an echoed identity binding the composite is served the
    CRS line it stacks on. Without the echo the switch offers it, as for any posted identity."""
    _cover(monkeypatch, _ALL_YEARS)
    part = _excluding(_IMPUTED_NAME)
    composite = _ask("total health aid from the United States to Kenya, 2015", time="2015")
    assert _source(composite) == _INCLUSIVE_SOURCE
    excluded = part.excluded_sources if echo else []

    switched = _resubmit(_scope(part.spec).base.identity, [], excluded_sources=excluded)
    posted = _resubmit(composite.definition.identity, None, excluded_sources=excluded)

    assert _provider_options(switched)["provider:inclusive"] == (_WITHHELD if echo else _OFFERED)
    # Served the bilateral line it stacks on, the CRS family with no pin.
    assert _source(posted) == (None if echo else _INCLUSIVE_SOURCE)


def test_two_parts_excluding_different_tables_read_their_own_provider_tables():
    """The scope rules read a part's exclusions from its facts (`PartFacts.excluded`), and
    the memo of one part's tables keys on them, so the same identity under two parts'
    facts offers the composite to the part that keeps the imputed table alone."""
    base = _facts()
    excluding = dataclasses.replace(base, part=PartFacts(excluded=frozenset({_IMPUTED})))
    keeping = dataclasses.replace(base, part=PartFacts(excluded=frozenset({_DAC2A})))

    tables = [
        provider_rule(_bilateral_identity(), None, facts)
        for facts in (excluding, keeping, excluding)
    ]

    statuses = [table.option("provider:inclusive").availability.code for table in tables if table]
    assert statuses == ["source_excluded", None, "source_excluded"]


@pytest.mark.parametrize(
    ("message", "time", "base_window", "text"),
    [
        pytest.param(
            "health aid from the United States to Kenya including imputed multilateral",
            None,
            {"kind": "all"},
            "Imputed multilateral aid covers only 2011 to 2024, so this shows those years.",
            id="no-years",
        ),
        pytest.param(
            "health aid from the United States to Kenya including multilateral, 2005 to 2024",
            "2005-2024",
            {"kind": "range", "start_year": 2005, "end_year": 2024},
            "You asked for 2005 to 2024. Imputed multilateral aid covers only 2011 to 2024, "
            "so this shows those years.",
            id="stated-range",
        ),
    ],
)
def test_a_stated_inclusive_scope_the_imputed_table_covers_in_part_serves_its_years(
    monkeypatch, message, time, base_window, text
):
    """Bilateral series from 2005 and imputed ones from 2011: a stated inclusive scope is
    served over 2011 to 2024, as a switch to it is, and the answer states the years it
    leaves out. The base keeps the years asked for, so a switch back serves the bilateral
    answer over them."""
    _cover(monkeypatch, _FROM_2011)
    bilateral = _ask("health aid from the United States to Kenya", time=time)

    part = _ask_part(message, time=time)

    spec = part.spec
    scope = _scope(spec)
    choice = _provider(spec)
    assert (choice.active, choice.provenance) == ("provider:inclusive", "explicit")
    assert _source(spec) == _INCLUSIVE_SOURCE
    assert spec.definition.identity.requested_window == IdentityWindowRange(
        start_year=2011, end_year=2024
    )
    assert not [d for d in scope.dropped_entries if d.entry.axis == "provider"]
    assert scope.base.identity.requested_window.model_dump(exclude_none=True) == base_window
    assert scope.base.spec_id == bilateral.spec_id
    assert [(d.code, d.binding_ref, d.text) for d in part.departures] == [
        ("year_unavailable", "when:", text)
    ]

    again = _resubmit(scope.base.identity, list(scope.entries))
    assert again.spec_id == spec.spec_id
    back = _resubmit(scope.base.identity, [_switch("provider:bilateral", choice)])
    assert back.spec_id == bilateral.spec_id


@pytest.mark.parametrize(
    "words",
    [
        pytest.param("including imputed multilateral", id="including-imputed"),
        # Bilateral plus multilateral sums to the inclusive composite on the CRS.
        pytest.param("bilateral plus multilateral", id="bilateral-plus-multilateral"),
    ],
)
def test_a_stated_inclusive_scope_both_tables_cover_departs_nothing(monkeypatch, words):
    _cover(monkeypatch, _FROM_2011)

    part = _ask_part(f"health aid from the United States to Kenya {words}, 2023", time="2023")

    assert (_provider(part.spec).active, _provider(part.spec).provenance) == (
        "provider:inclusive",
        "explicit",
    )
    assert part.spec.definition.identity.requested_window == IdentityWindowRange(
        start_year=2023, end_year=2023
    )
    assert part.departures == []


@pytest.mark.parametrize(
    "message",
    [
        # Corpus dq-mls-021's question; the parsed part names the fixture's donor.
        pytest.param("Multilateral ODA from Norway to Kenya", id="dq-mls-021"),
        pytest.param("multilateral ODA received by Kenya in 2022", id="received-by"),
    ],
)
def test_multilateral_oda_words_on_a_crs_part_are_reported_not_offered(monkeypatch, message):
    """Words naming "multilateral ODA" name DAC1's multilateral row, which the CRS does not
    publish, and the CRS part binds no multilateral party, so the axis takes its default and
    the stated entry is reported as not applied with `provider_not_offered`, beside a part
    warning naming both options."""
    _cover(monkeypatch, _FROM_2011)

    part = _ask_part(message, time=None)
    scope = _scope(part.spec)

    assert (_provider(part.spec).active, _provider(part.spec).provenance) == (
        "provider:bilateral",
        "default",
    )
    assert not [e for e in scope.entries if e.axis == "provider"]
    (dropped,) = (d for d in scope.dropped_entries if d.entry.axis == "provider")
    assert (dropped.entry.option_id, dropped.code, dropped.cause) == (
        "provider:multilateral",
        "stated_choice_not_applied",
        "provider_not_offered",
    )
    (warning,) = (w for w in part.warnings if w.code == "stated_choice_not_applied")
    assert (warning.severity, warning.spec_id, warning.params) == (
        "info",
        part.spec.spec_id,
        {
            "axis": "provider",
            "stated": "provider:multilateral",
            "served": "provider:bilateral",
            "cause": "provider_not_offered",
        },
    )


_MERGED_TEXT = "health aid to multilaterals"


@pytest.mark.parametrize(
    ("senegal_text", "senegal_states"),
    [
        pytest.param(_MERGED_TEXT, True, id="both-state"),
        pytest.param("health aid", False, id="kenya-states"),
    ],
)
def test_multilateral_oda_words_on_crs_parts_a_merge_folds_warn_from_the_merged_scope(
    monkeypatch, senegal_text: str, senegal_states: bool
):
    """Two CRS parts, Kenya's naming multilateral ODA ("to multilaterals", DAC1's row; the
    words "multilateral ODA" in a part's own text refuse as a qualifier the CRS does not
    bind), fold into one Spec. The merged scope reads each stated entry its members left
    out and reports it as a single part does, and each part, the folded one included,
    carries the `dropped_entries` row and the `stated_choice_not_applied` warning of the
    entries its own words state, offsets into its own text, keyed to the merged spec_id.
    Senegal's "health aid" states none, so it carries neither."""
    rows, extra = _coverage_rows(_FROM_2011)
    senegal = [(dcid, source, donor, _SEN, years) for dcid, source, donor, _, years in rows]
    patch_coverage(monkeypatch, [*rows, *senegal], **extra)
    recall = {"svs": list(_CRS_MEMBERS), "cosine_scores": [0.9, 0.9]}
    graph = FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            _SEN: {"label": "Senegal", "type": "Country"},
            **{dcid: basis._member_node(dcid) for dcid in _CRS_MEMBERS},
        },
        detect={_MERGED_TEXT: recall, senegal_text: recall},
        resolve={"United States": _USA, "Kenya": _KEN, "Senegal": _SEN},
    )
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text=text,
                        entities=[
                            ParsedEntity(text="United States", role_text="from"),
                            ParsedEntity(text=place, role_text="to"),
                        ],
                    )
                    for place, text in (("Kenya", _MERGED_TEXT), ("Senegal", senegal_text))
                ],
            )
        ),
        graph=graph,
        llm=_PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert isinstance(response, Resolution), response
    parts = [part for part in response.parts if isinstance(part, DefinitePart)]
    assert len(parts) == 2
    assert parts[0].spec.spec_id == parts[1].spec.spec_id
    spec_id = parts[0].spec.spec_id
    assert any(w.code == "binding_folded" for w in parts[1].warnings)
    stated_row = (
        "provider:multilateral",
        "stated_choice_not_applied",
        "provider_not_offered",
        ("to multilaterals", 11, 27),
    )
    stated_warning = (
        spec_id,
        {
            "axis": "provider",
            "stated": "provider:multilateral",
            "served": "provider:bilateral",
            "cause": "provider_not_offered",
        },
    )
    for part, states in zip(parts, (True, senegal_states), strict=True):
        scope = _scope(part.spec)
        assert [
            (
                d.entry.option_id,
                d.code,
                d.cause,
                (d.entry.origin.text, d.entry.origin.start, d.entry.origin.end),
            )
            for d in scope.dropped_entries
            if d.entry.axis == "provider" and isinstance(d.entry.origin, TextOrigin)
        ] == ([stated_row] if states else [])
        assert [
            (w.spec_id, w.params) for w in part.warnings if w.code == "stated_choice_not_applied"
        ] == ([stated_warning] if states else [])
        # Its question record holds the entries its own words stated, which a resubmit of
        # its entry judges again.
        assert part.asked is not None and part.asked.question is not None
        assert [
            (e.option_id, (e.origin.text, e.origin.start, e.origin.end))
            for e in part.asked.question.stated_scope or ()
            if isinstance(e.origin, TextOrigin)
        ] == ([(stated_row[0], stated_row[3])] if states else [])


def _health_part(request: ResolveRequest) -> DefinitePart:
    """The one definite part the US-to-Kenya health aid world answers for `request`."""
    response = offline_resolve(
        request,
        graph=_graph("health aid", _CRS_MEMBERS),
        llm=_PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _health_entries(*entries: ResubmitIdentityEntry) -> list[DefinitePart]:
    """The definite parts the dataset_resubmit door answers for `entries`."""
    response = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput(entries=list(entries))),
        graph=_graph("health aid", _CRS_MEMBERS),
        llm=_PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    assert all(isinstance(part, DefinitePart) for part in response.parts), response.parts
    return cast(list[DefinitePart], list(response.parts))


def _health_entry(message: str, time: str) -> ResubmitIdentityEntry:
    """The entry of the first answer to `message`, US health aid to Kenya over `time`."""
    part = _health_part(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="health aid",
                        entities=[
                            ParsedEntity(text="United States", role_text="from"),
                            ParsedEntity(text="Kenya", role_text="to"),
                        ],
                        time_text=time,
                    )
                ],
                user_message=message,
            )
        )
    )
    assert isinstance(part.entry, ResubmitIdentityEntry)
    return part.entry


# The imputed table covers 2011 on, so "including multilateral" over 2005 to 2010 is left out.
_INCLUSIVE_BEFORE_2011 = (
    "health aid from the United States to Kenya including multilateral, 2005 to 2010"
)


def _stated(part: DefinitePart) -> list[tuple[str | None, dict[str, object] | None]]:
    """The `stated_choice_not_applied` warnings `part` states, with their spec_id."""
    return [(w.spec_id, w.params) for w in part.warnings if w.code == "stated_choice_not_applied"]


def _stated_rows(part: DefinitePart) -> list[tuple[str, str]]:
    """The option and cause of each stated row the scope `part` attaches leaves out."""
    scope = part.spec.resolved.scope_choices
    return [
        (d.entry.option_id, d.cause)
        for d in ([] if scope is None else scope.dropped_entries)
        if d.code == "stated_choice_not_applied"
    ]


def _with_window(entry: ResubmitIdentityEntry, start: int, end: int) -> ResubmitIdentityEntry:
    window = IdentityWindowRange(start_year=start, end_year=end)
    return entry.model_copy(
        update={"identity": entry.identity.model_copy(update={"requested_window": window})}
    )


def test_a_shared_entry_states_the_stated_choice_its_first_answer_left_out(monkeypatch):
    """The first answer records the stated entry it left out in its question record, and its
    entry, posted verbatim as a share replays it, answers the same Spec, carries the record
    back and states the same warning, with its row."""
    _cover(monkeypatch, _FROM_2011)
    first = _health_part(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="health aid",
                        entities=[
                            ParsedEntity(text="United States", role_text="from"),
                            ParsedEntity(text="Kenya", role_text="to"),
                        ],
                        time_text="2005-2010",
                    )
                ],
                user_message=_INCLUSIVE_BEFORE_2011,
            )
        )
    )
    assert first.asked is not None and first.asked.question is not None
    assert [
        (e.option_id, e.origin.text if isinstance(e.origin, TextOrigin) else None)
        for e in first.asked.question.stated_scope or ()
    ] == [("provider:inclusive", "including multilateral")]
    assert _stated_rows(first) == [("provider:inclusive", "imputed_coverage")]
    assert isinstance(first.entry, ResubmitIdentityEntry)

    (replayed,) = _health_entries(first.entry)

    assert replayed.spec.spec_id == first.spec.spec_id
    assert _stated(replayed) == _stated(first) != []
    assert _stated_rows(replayed) == _stated_rows(first)
    assert replayed.asked is not None and replayed.asked.question is not None
    assert replayed.asked.question.stated_scope == first.asked.question.stated_scope


def test_a_date_edit_judges_a_stated_choice_again_and_a_switch_to_it_clears_it(monkeypatch):
    """A date edit into years the imputed table covers makes the stated inclusive scope
    available while the part holds the bilateral one, so the part warns again with
    `not_served`. A switch to the stated option serves it, so it has no row and no warning,
    and the record still holds it, so a switch back warns again."""
    _cover(monkeypatch, _FROM_2011)
    dated = _with_window(_health_entry(_INCLUSIVE_BEFORE_2011, "2005-2010"), 2015, 2020)

    (edited,) = _health_entries(dated)

    assert _stated_rows(edited) == [("provider:inclusive", "not_served")]
    assert [params["cause"] for _, params in _stated(edited) if params] == ["not_served"]
    scope = edited.spec.resolved.scope_choices
    assert scope is not None
    to_inclusive = switch("provider:inclusive")

    (switched,) = _health_entries(
        dated.model_copy(update={"scope_entries": [*scope.entries, to_inclusive]})
    )

    assert _provider(switched.spec).active == "provider:inclusive"
    assert _stated_rows(switched) == []
    assert _stated(switched) == []
    assert switched.asked is not None and switched.asked.question is not None
    assert [e.option_id for e in switched.asked.question.stated_scope or ()] == [
        "provider:inclusive"
    ]


def test_a_sibling_edit_keeps_a_parts_stated_choice_warning(monkeypatch):
    """A request editing one part posts every other part's entry verbatim, so the part
    whose words stated an option its answer left out still says so."""
    _cover(monkeypatch, _FROM_2011)
    stated = _health_entry(_INCLUSIVE_BEFORE_2011, "2005-2010")
    sibling = _health_entry("health aid from the United States to Kenya, 2015 to 2020", "2015-2020")
    (alone,) = _health_entries(stated)

    kept, edited = _health_entries(stated, _with_window(sibling, 2016, 2018))

    assert _stated(kept) == _stated(alone) != []
    assert _stated(edited) == []


def test_an_entry_whose_record_holds_no_stated_scope_states_none(monkeypatch):
    """An entry whose question record holds no stated entry, as one stored before the
    record held them, states no warning and, posting no scope entry, no scope."""
    _cover(monkeypatch, _FROM_2011)
    entry = _health_entry(_INCLUSIVE_BEFORE_2011, "2005-2010")
    assert entry.asked is not None and entry.asked.question is not None
    question = entry.asked.question.model_copy(update={"stated_scope": None})
    bare = entry.model_copy(update={"asked": entry.asked.model_copy(update={"question": question})})

    (part,) = _health_entries(bare)

    assert _stated(part) == []
    assert part.spec.resolved.scope_choices is None


@pytest.mark.parametrize("record", ["origin", "entry"])
def test_a_kept_origins_record_alone_decides_the_stated_choice(monkeypatch, record):
    """A part that keeps its origin returns the origin's question record, so it states
    `stated_choice_not_applied` only where that record holds the stated entry, whatever
    the entry's own `asked` holds."""
    _cover(monkeypatch, _FROM_2011)
    entry = _health_entry(_INCLUSIVE_BEFORE_2011, "2005-2010")
    assert entry.asked is not None and entry.asked.question is not None
    question = entry.asked.question.model_copy(update={"stated_scope": None})
    bare = entry.asked.model_copy(update={"question": question})
    holding, empty = (entry.asked, bare) if record == "origin" else (bare, entry.asked)
    origin = PartOrigin(identity=entry.identity, entity_groups=entry.entity_groups, asked=holding)

    (part,) = _health_entries(entry.model_copy(update={"asked": empty, "origin": origin}))

    assert part.origin is not None
    assert part.asked is not None and part.asked.question is not None
    assert part.asked.question.stated_scope == holding.question.stated_scope
    assert [params["cause"] for _, params in _stated(part) if params] == (
        ["imputed_coverage"] if record == "origin" else []
    )
    assert _stated_rows(part) == (
        [("provider:inclusive", "imputed_coverage")] if record == "origin" else []
    )


def test_a_carried_inclusive_scope_the_imputed_table_covers_in_part_is_dropped(monkeypatch):
    """Only the user's own words or a switch accept fewer years than asked for, so an
    inclusive scope carried from an earlier part is reported with the option's reason and
    the part stays bilateral."""
    _cover(monkeypatch, _FROM_2011)
    entry = Entry(
        axis="provider",
        option_id="provider:inclusive",
        provenance="carried",
        origin=ChoiceOrigin(choice_id="earlier:provider"),
    )

    spec = _resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="health aid",
                        entities=[
                            ParsedEntity(text="United States", role_text="from"),
                            ParsedEntity(text="Kenya", role_text="to"),
                        ],
                        time_text="2005-2024",
                    )
                ],
                user_message="health aid from the United States to Kenya, 2005 to 2024",
                carried_entries=[entry],
            )
        )
    )

    assert _provider(spec).active == "provider:bilateral"
    (dropped,) = (d for d in _scope(spec).dropped_entries if d.entry.axis == "provider")
    assert (dropped.code, dropped.cause) == ("carried_choice_not_applied", "imputed_coverage")


def test_a_latest_window_elects_the_latest_year_both_tables_cover_and_switches_back(
    monkeypatch,
):
    """CRS series through 2024 and imputed ones through 2023: the inclusive answer reads 2023,
    the base keeps the `latest` window, a switch to bilateral answers the bilateral search's
    own latest year, and the switch back returns the inclusive spec_id."""
    _cover(monkeypatch, tuple(range(2011, 2024)))
    bilateral = _ask("health aid from the United States to Kenya, latest year", time="latest")
    latest_year = IdentityWindowRange(start_year=2023, end_year=2023)

    spec = _ask("total health aid from the United States to Kenya, latest year", time="latest")

    scope = _scope(spec)
    choice = _provider(spec)
    assert choice.active == "provider:inclusive"
    assert _source(spec) == _INCLUSIVE_SOURCE
    assert spec.definition.identity.requested_window == latest_year
    assert scope.base.identity.requested_window.kind == "latest"
    assert [c.periods for c in scope.compiled.components] == [[(2023, 2023)], [(2023, 2023)]]
    assert _served_window_texts(spec) == {
        "data_date_range": ("2023", "2023"),
        "when_slot": (2023, 2023),
        "sentence_when": "in 2023",
    }
    # The snapshot holds two of the bilateral component's members, so the file's rows may be
    # more than the count can see and the facts state none, as a single table's do.
    crs, _imputed = scope.compiled.components
    assert isinstance(crs.stat_vars, int)
    assert crs.stat_vars > len(_CRS_MEMBERS)
    download = spec.resolved.download
    assert download is not None
    assert (download.rows, download.series, download.window) == (None, None, None)

    to_bilateral = _resubmit(scope.base.identity, [_switch("provider:bilateral", choice)])
    assert _source(to_bilateral) is None
    assert to_bilateral.spec_id == bilateral.spec_id

    back = _resubmit(scope.base.identity, [_switch("provider:inclusive", choice)])
    assert back.spec_id == spec.spec_id
    assert _resubmit(scope.base.identity, []).spec_id == spec.spec_id
    # Posted with no scope entries, the composite still reads the year both tables cover.
    posted = _resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(variable_text="health aid", identity=scope.base.identity)
                ]
            )
        )
    )
    assert posted.definition.identity.requested_window == latest_year
    assert posted.spec_id == spec.spec_id


def test_a_resubmit_of_a_composite_with_its_own_entries_returns_its_spec_id(monkeypatch):
    _cover(monkeypatch, _ALL_YEARS)
    first = _ask("total health aid from the United States to Kenya, 2015 to 2020", time="2015-2020")
    scope = _scope(first)

    again = _resubmit(scope.base.identity, list(scope.entries))

    assert again.spec_id == first.spec_id
    assert _scope(again).compiled.spec_id == first.spec_id
    assert _provider(again).active == "provider:inclusive"


def test_a_resubmit_of_a_composite_identity_answers_the_composite(monkeypatch):
    """A composite identity posted with no scope entries resolves the identity its option
    was set on and answers as the composite, under the composite's spec_id."""
    _cover(monkeypatch, _ALL_YEARS)
    first = _ask("total health aid from the United States to Kenya, 2015 to 2020", time="2015-2020")

    again = _resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text="health aid", identity=first.definition.identity
                    )
                ]
            )
        )
    )

    assert again.spec_id == first.spec_id
    assert again.resolved.facets["provenance"].ref == _INCLUSIVE_SOURCE


def test_a_resubmit_of_a_composite_times_its_scope_compile_and_composite_answer(monkeypatch):
    """The part books `_served_entry` and `_as_composite`, which run outside
    `resolve_spec_resubmit`, as steps of its own."""
    _cover(monkeypatch, _ALL_YEARS)
    first = _ask("total health aid from the United States to Kenya, 2015 to 2020", time="2015-2020")
    scope = _scope(first)
    response = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text="health aid",
                        identity=scope.base.identity,
                        scope_entries=list(scope.entries),
                    )
                ]
            )
        ),
        graph=_graph("health aid", _CRS_MEMBERS),
        llm=_PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert isinstance(response, Resolution)
    (part,) = response.parts
    assert isinstance(part, DefinitePart) and part.timing_ms is not None
    by_step = part.timing_ms.by_step or {}
    assert {"served_entry", "as_composite"} <= by_step.keys()


def _bilateral_identity(
    *, origin: Sequence[str] = (_USA,), latest: bool = False, **slots: str
) -> BaseIdentity:
    document = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "slots": sorted(
            [
                {
                    "property": "crsPurpose",
                    "binding": {"state": "set", "refs": ["CRSPurposeCode120", "CRSPurposeCode130"]},
                },
                {"property": "crsTypeOfFlow", "binding": {"state": "value", "ref": _ODA}},
                *(
                    {"property": prop, "binding": {"state": "unbound"}}
                    for prop in ("crsCooperationModality", "crsTypeOfFinance")
                    if prop not in slots
                ),
                {
                    "property": "financialFlowType",
                    "binding": {"state": "value", "ref": "Disbursement"},
                },
                {"property": "nettingBasis", "binding": {"state": "value", "ref": "Gross"}},
                *(
                    {"property": prop, "binding": {"state": "value", "ref": code}}
                    for prop, code in slots.items()
                ),
            ],
            key=lambda slot: slot["property"],
        ),
        "entities": {"origin": list(origin), "destination": [_KEN]},
        "requested_window": (
            {"kind": "latest"}
            if latest
            else {"kind": "range", "start_year": 2015, "end_year": 2020}
        ),
    }
    if not origin:
        del document["entities"]["origin"]
    return BaseIdentity.model_validate(document)


def _facts(rows: Sequence[tuple] | None = None) -> ScopeFacts:
    """The fixture code index and a coverage snapshot of `rows`, by default
    `_coverage_rows(_ALL_YEARS)`'s."""
    default, extra = _coverage_rows(_ALL_YEARS)
    index = build_coverage_index(list(rows) if rows is not None else default, **extra)
    return ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=FakeCoverageService(index).snapshot()
    )


def _total() -> ScopeState:
    return ScopeState(total=True)


@pytest.mark.parametrize(
    ("slots", "slot"),
    [
        pytest.param(
            {"crsCooperationModality": "CRSCooperationModalityA01"},
            "crsCooperationModality",
            id="modality",
        ),
        pytest.param(
            {"crsTypeOfFinance": "CRSTypeOfFinance110"}, "crsTypeOfFinance", id="finance-type"
        ),
    ],
)
def test_a_bound_modality_or_instrument_keeps_a_total_bilateral_with_the_reason(slots, slot):
    facts = _facts()
    identity = _bilateral_identity(**slots)
    table = provider_rule(identity, None, facts)
    record = settle_provider(identity, _total(), facts)

    assert table is not None
    assert record is not None
    (inclusive,) = (o for o in table.options if o.option_id == "provider:inclusive")
    assert (inclusive.availability.status, inclusive.availability.code) == (
        "unavailable",
        "provider_not_offered",
    )
    assert inclusive.availability.detail == {"why": "slot_not_served", "slot": slot}
    assert (record.active, record.provenance, record.rule) == (
        "provider:bilateral",
        "default",
        "bilateral_flows",
    )


def test_the_inclusive_edit_replaces_a_pin_to_the_table_its_bilateral_line_reads():
    pinned = _pinned(_bilateral_identity(), {"state": "value", "ref": _CRS})

    edited = apply_binding(
        pinned,
        ProviderBinding(scope="inclusive", provenance=_INCLUSIVE_SOURCE),
        [],
        identity_version="spec1",
    )

    assert (edited.facets or {})["provenance"] == IdentityBindingValue(ref=_INCLUSIVE_SOURCE)


def test_the_bilateral_and_inclusive_edits_are_inverses():
    base = _bilateral_identity()
    inclusive = apply_binding(
        base,
        ProviderBinding(scope="inclusive", provenance=_INCLUSIVE_SOURCE),
        [],
        identity_version="spec1",
    )
    back = apply_binding(
        inclusive, ProviderBinding(scope="bilateral"), [], identity_version="spec1"
    )

    assert (inclusive.facets or {})["provenance"] == IdentityBindingValue(ref=_INCLUSIVE_SOURCE)
    assert identity_spec_id(back) == identity_spec_id(base)
    windowed = apply_binding(
        base,
        ProviderBinding(scope="inclusive", window=(2011, 2024), provenance=_INCLUSIVE_SOURCE),
        [],
        identity_version="spec1",
    )
    assert windowed.requested_window == IdentityWindowRange(start_year=2011, end_year=2024)


def test_an_option_window_keeps_the_windows_opt_in():
    """An option that sets its own window keeps the opt-in the part's window carries, so its
    identity serves the held-back years its label names."""
    base = _bilateral_identity().model_copy(
        update={
            "requested_window": IdentityWindowRange(
                start_year=2020, end_year=2025, include=["partial"]
            )
        }
    )

    windowed = apply_binding(
        base,
        ProviderBinding(scope="inclusive", window=(2021, 2025), provenance=_INCLUSIVE_SOURCE),
        [],
        identity_version="spec1",
    )

    assert windowed.requested_window == IdentityWindowRange(
        start_year=2021, end_year=2025, include=["partial"]
    )


_GBR = "country/GBR"
_IDA = "InternationalDevelopmentAssociation"
_EU = "EuropeanUnionInstitutions"
_FRA = "country/FRA"
_JPN = "country/JPN"


def _rows_for(donors: Sequence[str], *, imputed: Sequence[str]) -> list[tuple]:
    """CRS health series to Kenya from each of `donors` in every year from 2005 to 2024, and
    imputed ones from each of `imputed`, the providers the imputed table carries rows for."""
    return [
        *(
            (dcid, "crs", donor, _KEN, list(_ALL_YEARS))
            for donor in donors
            for dcid in _CRS_MEMBERS
        ),
        *(
            (dcid, "imputed", donor, _KEN, list(_ALL_YEARS))
            for donor in imputed
            for dcid in _IMPUTED_MEMBERS
        ),
    ]


@pytest.mark.parametrize(
    ("origin", "carried", "active", "inclusive", "why"),
    [
        pytest.param((_USA,), (_USA,), "provider:inclusive", "available", None, id="us-alone"),
        # The imputed table attributes each multilateral's spending to each bilateral
        # provider by that provider's own share of its core resources, so two providers'
        # imputed shares are disjoint and add.
        pytest.param(
            (_USA, _GBR), (_USA, _GBR), "provider:inclusive", "available", None, id="two-donors"
        ),
        # IDA's own outflows are what the imputed rows attribute to the US, so the pool
        # would count them twice. The imputed table carries no rows for IDA.
        pytest.param(
            (_USA, _IDA),
            (_USA,),
            "provider:bilateral",
            "unavailable",
            "pooled_providers",
            id="us-and-ida",
        ),
        # EU institutions are a provider the imputed table carries, and a multilateral
        # whose own outflows its rows attribute to the EU members.
        pytest.param(
            (_FRA, _EU),
            (_FRA, _EU),
            "provider:bilateral",
            "unavailable",
            "pooled_providers",
            id="france-and-eu-institutions",
        ),
        # The EU institutions pooled with a donor outside the EU still pool a multilateral
        # whose outflows the rows attribute to its funders.
        pytest.param(
            (_JPN, _EU),
            (_JPN, _EU),
            "provider:bilateral",
            "unavailable",
            "pooled_providers",
            id="japan-and-eu-institutions",
        ),
        pytest.param(
            (_IDA,), (_USA,), "provider:bilateral", "unavailable", "provider", id="ida-alone"
        ),
        # An organisation the imputed table carries rows for counts its own share.
        pytest.param((_IDA,), (_IDA,), "provider:inclusive", "available", None, id="ida-carried"),
        pytest.param(
            (), (_USA,), "provider:bilateral", "unavailable", "all_providers", id="all-providers"
        ),
    ],
)
def test_the_inclusive_scope_is_offered_only_for_providers_the_imputed_table_allocates_to(
    origin, carried, active, inclusive, why
):
    """The inclusive scope adds each named provider's imputed share of multilateral
    spending. It is offered when the imputed table carries rows for every named provider
    and none of them is a multilateral whose outflows its rows redistribute; otherwise it is
    unavailable, `provider_not_offered`, with the reason, and neither the default, a typed
    "including multilateral" nor a switch applies it. A resubmit posting the inclusive
    composite over the same providers keeps it exactly where it is offered."""
    facts = _facts(_rows_for((_USA, _GBR, _IDA, _FRA, _EU, _JPN), imputed=carried))
    identity = _bilateral_identity(origin=origin)
    composite = apply_binding(
        identity,
        ProviderBinding(scope="inclusive", provenance=_INCLUSIVE_SOURCE),
        [],
        identity_version="spec1",
    )

    table = provider_rule(identity, None, facts)
    record = settle_provider(identity, _total(), facts)
    typed = settle_provider(
        identity,
        ScopeState(entries=(explicit("provider:inclusive"),), total=True),
        facts,
    )
    switched = build_part_scope(
        base=identity, entries=[switch("provider:inclusive")], records={}, facts=facts
    )
    posted, _ = provider.without_uncounted_inclusive(composite, None, facts=facts)

    assert table is not None and record is not None and typed is not None
    (option,) = (o for o in table.options if o.option_id == "provider:inclusive")
    assert option.availability.status == inclusive
    assert record.active == active
    assert (posted is composite) == (why is None)
    if why is None:
        assert option.availability.code is None
        assert typed.active == "provider:inclusive"
        assert isinstance(switched, PartScope)
        assert (switched.compiled.identity.facets or {}).get("provenance") == (
            IdentityBindingValue(ref=_INCLUSIVE_SOURCE)
        )
    else:
        assert option.availability.code == "provider_not_offered"
        assert option.availability.detail == {"why": why}
        assert typed.active == "provider:bilateral"
        assert switched == Refusal(
            code="requested_option_unavailable", entry=0, cause="provider_not_offered"
        )


def test_a_latest_window_elects_the_latest_year_both_tables_hold():
    """Bilateral series in 2022 and 2024 and imputed ones in 2022 and 2023: the only year
    both hold is 2022, so the inclusive scope reads 2022."""
    rows = [
        *((dcid, "crs", _USA, _KEN, [2022, 2024]) for dcid in _CRS_MEMBERS),
        *((dcid, "imputed", _USA, _KEN, [2022, 2023]) for dcid in _IMPUTED_MEMBERS),
    ]
    facts = _facts(rows)
    identity = _bilateral_identity(latest=True)

    reach = inclusive_reach(identity, facts, composite=_INCLUSIVE_SOURCE)
    table = provider_rule(identity, None, facts)

    assert reach.latest == 2022
    assert table is not None
    (option,) = (o for o in table.options if o.option_id == "provider:inclusive")
    assert option.binding.model_dump()["window"] == (2022, 2022)


def test_the_inclusive_scope_serves_the_years_the_imputed_table_covers_not_those_the_part_holds():
    """The imputed table carries no row to Kenya before 2018 but covers every year (it holds
    Ghana's), so the mint writes zero imputed rows for Kenya there: the inclusive scope
    serves every year the bilateral answer holds, as the mint does."""
    rows = [
        *((dcid, "crs", _USA, _KEN, list(_BILATERAL_YEARS)) for dcid in _CRS_MEMBERS),
        *((dcid, "imputed", _USA, _KEN, list(range(2018, 2025))) for dcid in _IMPUTED_MEMBERS),
        *((dcid, "imputed", _USA, "country/GHA", list(_ALL_YEARS)) for dcid in _IMPUTED_MEMBERS),
    ]
    _, extra = _coverage_rows(_ALL_YEARS)
    facts = ScopeFacts(
        identity_version="spec1",
        index=get_index(),
        coverage=FakeCoverageService(build_coverage_index(rows, **extra)).snapshot(),
    )
    identity = _bilateral_identity()

    reach = inclusive_reach(identity, facts, composite=_INCLUSIVE_SOURCE)
    table = provider_rule(identity, None, facts)

    assert reach.covered == reach.asked == frozenset(range(2015, 2021))
    assert table is not None
    (option,) = (o for o in table.options if o.option_id == "provider:inclusive")
    assert option.availability.status == "available"


def test_the_inclusive_reach_reads_the_bilateral_years_asked_under_the_part_s_scope():
    """A part read under the imputed table's source scope holds no bilateral CRS series, so
    the years its bilateral answer asks for are none, while the composite's components read
    under their own pins and cover the years both tables hold."""
    rows = [
        *((dcid, "crs", _USA, _KEN, list(_BILATERAL_YEARS)) for dcid in _CRS_MEMBERS),
        *((dcid, "imputed", _USA, _KEN, list(_BILATERAL_YEARS)) for dcid in _IMPUTED_MEMBERS),
    ]
    facts = _facts(rows)
    identity = _bilateral_identity()

    unscoped = inclusive_reach(identity, facts, composite=_INCLUSIVE_SOURCE)
    with scoped_reads(frozenset({_IMPUTED})):
        scoped = inclusive_reach(identity, facts, composite=_INCLUSIVE_SOURCE)

    assert unscoped.asked == frozenset(range(2015, 2021))
    assert scoped.asked == frozenset()
    assert scoped.covered == unscoped.covered == frozenset(range(2015, 2021))


# DAC1's published totals: a donor's total ODA counts its core contributions to
# multilaterals, and its bilateral ODA its bilateral flows alone. The parts resolve over
# `test_basis`'s fixture graph, where DAC1's total ODA members sit beside the CRS's.
_DAC1 = basis._DAC1
_HEADLINE = basis._HEADLINE
_DAC1_TOTAL_ODA = "DAC1AidType1010"
_DAC1_BILATERAL_ODA = "DAC1AidType1015"
_DAC1_MULTILATERAL_ODA = "DAC1AidType2000"
_DAC_MULTILATERALS = "DACMultilaterals"
_DAC1_TOTAL_MEMBERS = basis._DAC1_MEMBERS
_DAC1_BILATERAL_MEMBERS = (
    "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1015_Nominal",
    "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1015_Nominal",
    "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1015_Nominal",
)
_DAC1_MULTILATERAL_MEMBERS = (
    "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType2000_Nominal",
    "Amount_FinancialFlow_Net_Disbursement_DAC1AidType2000_Nominal",
    "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType2000_Nominal",
)
_DAC1_MEMBERS_BY_CODE = {
    _DAC1_TOTAL_ODA: _DAC1_TOTAL_MEMBERS,
    _DAC1_BILATERAL_ODA: _DAC1_BILATERAL_MEMBERS,
    _DAC1_MULTILATERAL_ODA: _DAC1_MULTILATERAL_MEMBERS,
}
_DAC1_ROWS = tuple(row for row in PUBLISHED_PROVIDER_SCOPES if row.dataset == _DAC1)
_DAC1_PAIRS = [
    pytest.param(row, sibling, id=f"{row.code}-offers-{sibling.code}")
    for row in _DAC1_ROWS
    for sibling in _DAC1_ROWS
    if sibling is not row
]
"""Each DAC1 total and each other DAC1 total it offers as an option binding its aid type."""


def _provider_options(spec: Spec) -> dict[str, tuple[str, str | None, dict[str, str]]]:
    """The spec's provider options, by id: each one's status, reason code and detail."""
    return {
        o.option_id: (o.availability.status, o.availability.code, o.availability.detail)
        for o in _provider(spec).options
    }


def _ask_dac1(monkeypatch: pytest.MonkeyPatch, cell: str, *, message: str | None = None) -> Spec:
    """`basis._CELLS[cell]` asked with `message`, over US series of DAC1's total, bilateral
    and multilateral ODA."""
    basis._cover(monkeypatch, tuple(m for ms in _DAC1_MEMBERS_BY_CODE.values() for m in ms))
    row = basis._CELLS[cell]
    return basis._ask(row.variable, time=row.time, recipient=row.recipient, message=message)


def _slot_ref(identity: BaseIdentity, prop: str) -> str | None:
    """The code `identity` binds on `prop` as a value, None when it binds none."""
    binding = next((s.binding for s in identity.slots if s.property == prop), None)
    return binding.ref if isinstance(binding, IdentityBindingValue) else None


@pytest.mark.parametrize("named", [False, True])
def test_an_answer_counts_an_open_side_in_the_years_beside_its_own_where_its_profile_asks(
    monkeypatch, named: bool
):
    """`/api` counts none, and neither does an answer that names its one side."""
    basis._cover(monkeypatch, tuple(m for ms in _DAC1_MEMBERS_BY_CODE.values() for m in ms))
    entities = [ParsedEntity(text="United States", role_text="from")] if named else []
    request = ResolveRequest(
        input=ParsedInput(
            parts=[ParsedPart(variable_text="aid", entities=entities, time_text="2019")]
        )
    )
    plain = basis._resolve(request, "aid").resolved
    with answering(AnswerProfile(counts_recent_parties=True)):
        counted = basis._resolve(request, "aid").resolved

    assert plain.headline is not None and counted.headline is not None
    assert plain.headline.recent_parties is None
    assert counted.headline.recent_parties == (
        None if named else {year: {"origin": 1} for year in (2019, 2018, 2017)}
    )


@pytest.mark.parametrize("cell", ["donor-only-2019", "donor-only-2016", "donor-only-2010-2024"])
def test_a_dac1_total_holds_the_contributions_it_counts_and_offers_bilateral_and_multilateral_oda(
    monkeypatch, cell: str
):
    """DAC1's total ODA counts core contributions to multilaterals, on every basis and on
    the OECD headline composite. It holds the contributions scope, offers bilateral flows as
    DAC1's bilateral ODA and core contributions alone as its multilateral ODA, and the
    inclusive scope as unavailable since it counts the contributions in place of an imputed
    share."""
    spec = _ask_dac1(monkeypatch, cell)

    choice = _provider(spec)
    assert (choice.active, choice.provenance, choice.rule) == (
        "provider:contributions",
        "default",
        "contribution_total",
    )
    assert _provider_options(spec) == {
        "provider:bilateral": ("available", None, {}),
        "provider:inclusive": ("unavailable", "contributions_counted", {"dataset": _DAC1}),
        "provider:contributions": ("available", None, {}),
        "provider:multilateral": ("available", None, {}),
    }
    (bilateral,) = (o for o in choice.options if o.option_id == "provider:bilateral")
    assert bilateral.binding == SlotBinding(
        slot="dac1AidType", state="value", refs=[_DAC1_BILATERAL_ODA]
    )
    (multilateral,) = (o for o in choice.options if o.option_id == "provider:multilateral")
    assert multilateral.binding == SlotBinding(
        slot="dac1AidType", state="value", refs=[_DAC1_MULTILATERAL_ODA]
    )
    assert multilateral.label == OPTION_LABELS.provider_multilateral
    # On every basis, the OECD headline included, the series count ODA from DAC1's table.
    assert spec.resolved.concept_label == "official development assistance"
    assert spec.resolved.published_tables == get_index().datasets[_DAC1].label


@pytest.mark.parametrize("cell", ["donor-only-2019", "donor-only-2010-2024"])
def test_the_contributions_scope_leaves_a_dac1_totals_spec_id_as_it_is(monkeypatch, cell: str):
    """The provider record edits nothing. A DAC1 total compiles to the spec_id its scope
    compiles to with no provider rule, and a switch to the contributions scope it holds
    resubmits to the same spec_id."""
    spec = _ask_dac1(monkeypatch, cell)
    scope = _scope(spec)
    choice = _provider(spec)
    facts = ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=empty_coverage_snapshot()
    )
    without_provider = {axis: rule for axis, rule in AXIS_RULES.items() if axis != "provider"}

    with_rule = build_part_scope(base=scope.base.identity, entries=[], records={}, facts=facts)
    without_rule = build_part_scope(
        base=scope.base.identity, entries=[], records={}, facts=facts, rules=without_provider
    )
    row = basis._CELLS[cell]
    switched = basis._resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text=row.variable,
                        identity=scope.base.identity,
                        scope_entries=[_switch("provider:contributions", choice)],
                    )
                ]
            )
        ),
        row.variable,
    )

    assert isinstance(with_rule, PartScope) and isinstance(without_rule, PartScope)
    assert any(c.axis == "provider" for c in with_rule.choices)
    assert with_rule.compiled.spec_id == without_rule.compiled.spec_id == spec.spec_id
    assert switched.spec_id == spec.spec_id


def test_a_switch_to_bilateral_on_a_dac1_total_reads_bilateral_oda_and_switches_back(
    monkeypatch,
):
    """A switch to bilateral flows on DAC1's total ODA compiles the part's identity onto
    bilateral ODA. That identity holds the bilateral scope under its own rule, and a switch
    back to core contributions compiles to the total's spec_id."""
    spec = _ask_dac1(monkeypatch, "donor-only-2019")
    base = _scope(spec).base.identity
    facts = _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA)

    to_bilateral = build_part_scope(
        base=base, entries=[switch("provider:bilateral")], records={}, facts=facts
    )
    assert isinstance(to_bilateral, PartScope)
    bilateral_oda = to_bilateral.compiled.identity
    assert _slot_ref(base, "dac1AidType") == _DAC1_TOTAL_ODA
    assert _slot_ref(bilateral_oda, "dac1AidType") == _DAC1_BILATERAL_ODA
    (choice,) = (c for c in to_bilateral.choices if c.axis == "provider")
    assert (choice.active, choice.rule) == ("provider:bilateral", "bilateral_total")

    held = build_part_scope(base=bilateral_oda, entries=[], records={}, facts=facts)
    back = build_part_scope(
        base=bilateral_oda, entries=[switch("provider:contributions")], records={}, facts=facts
    )
    assert isinstance(held, PartScope) and isinstance(back, PartScope)
    (choice,) = (c for c in held.choices if c.axis == "provider")
    assert (choice.active, choice.rule) == ("provider:bilateral", "bilateral_total")
    assert back.compiled.spec_id == spec.spec_id


@pytest.mark.parametrize(
    ("message", "option_id", "cause", "switched"),
    [
        pytest.param(
            "bilateral aid from the US in 2019",
            "provider:bilateral",
            "not_served",
            _DAC1_BILATERAL_ODA,
            id="bilateral",
        ),
        pytest.param(
            "aid from the US including multilateral in 2019",
            "provider:inclusive",
            "contributions_counted",
            None,
            id="including-multilateral",
        ),
        pytest.param(
            "bilateral plus imputed multilateral aid from the US in 2019",
            "provider:inclusive",
            "contributions_counted",
            None,
            id="bilateral-plus-imputed-multilateral",
        ),
    ],
)
def test_a_stated_provider_scope_on_a_dac1_total_is_reported_and_left_to_a_switch(
    monkeypatch, message: str, option_id: str, cause: str, switched: str | None
):
    """A fresh search answers the total it resolved. A typed "bilateral" on a donor's DAC1
    total is reported as not served, and a switch to it reads bilateral ODA. A typed
    "including multilateral" is reported as the total counting core contributions in place
    of an imputed share, and a switch to it refuses with that cause."""
    spec = _ask_dac1(monkeypatch, "donor-only-2019", message=message)
    scope = _scope(spec)

    assert _provider(spec).active == "provider:contributions"
    assert _provider_options(spec)["provider:contributions"] == ("available", None, {})
    assert _slot_ref(spec.definition.identity, "dac1AidType") == _DAC1_TOTAL_ODA
    (dropped,) = (d for d in scope.dropped_entries if d.entry.axis == "provider")
    assert (dropped.entry.option_id, dropped.code, dropped.cause) == (
        option_id,
        "stated_choice_not_applied",
        cause,
    )
    compiled = build_part_scope(
        base=scope.base.identity,
        entries=[switch(option_id)],
        records={},
        facts=_dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA),
    )
    if switched is None:
        assert compiled == Refusal(code="requested_option_unavailable", entry=0, cause=cause)
    else:
        assert isinstance(compiled, PartScope)
        assert _slot_ref(compiled.compiled.identity, "dac1AidType") == switched


def test_bilateral_plus_multilateral_on_a_dac1_total_states_the_total_it_sums(monkeypatch):
    """DAC1's total ODA counts bilateral flows plus core contributions to multilaterals, so
    words summing the two lines with no imputed share name it: the answer holds the
    contributions scope as the user's choice, and nothing is reported as not applied."""
    spec = _ask_dac1(
        monkeypatch, "donor-only-2019", message="US bilateral plus multilateral ODA in 2019"
    )
    scope = _scope(spec)

    assert _slot_ref(spec.definition.identity, "dac1AidType") == _DAC1_TOTAL_ODA
    choice = _provider(spec)
    assert (choice.active, choice.provenance) == ("provider:contributions", "explicit")
    assert [(e.option_id, e.origin.kind) for e in scope.entries if e.axis == "provider"] == [
        ("provider:contributions", "text")
    ]
    assert not any(d.entry.axis == "provider" for d in scope.dropped_entries)


@pytest.mark.parametrize(
    ("message", "stated"),
    [
        pytest.param("multilateral ODA from the US in 2019", True, id="multilateral-oda"),
        pytest.param("what share of US ODA goes to multilaterals", True, id="to-multilaterals"),
        pytest.param("aid from multilaterals in 2019", False, id="multilaterals-as-donors"),
    ],
)
def test_a_dac1_multilateral_oda_answer_the_words_pick_is_stated(
    monkeypatch, message: str, stated: bool
):
    """Words asking for what the US pays the multilaterals pick DAC1's multilateral ODA, so
    the answer holding it reports the provider row as the user's, an explicit choice no
    entry from a choice holds, as the harness reads a choice made in words. The
    multilaterals named as donors pick no row, and the row stays the default."""
    members = tuple(m for ms in _DAC1_MEMBERS_BY_CODE.values() for m in ms)
    basis._cover(monkeypatch, members)
    spec = basis._ask(
        "multilateral ODA", time="2019", recipient=False, message=message, members=members
    )
    scope = _scope(spec)

    assert _slot_ref(spec.definition.identity, "dac1AidType") == _DAC1_MULTILATERAL_ODA
    choice = _provider(spec)
    assert (choice.active, choice.provenance) == (
        "provider:multilateral",
        "explicit" if stated else "default",
    )
    assert not any(
        entry.axis == "provider" and isinstance(entry.origin, ChoiceOrigin)
        for entry in scope.entries
    )
    assert not any(d.entry.axis == "provider" for d in scope.dropped_entries)


_DAC1_LINES = {
    "bilateral": _DAC1_BILATERAL_MEMBERS,
    "multilateral": _DAC1_MULTILATERAL_MEMBERS,
    "total": _DAC1_TOTAL_MEMBERS,
}
_DAC1_ALL_MEMBERS = tuple(m for ms in _DAC1_MEMBERS_BY_CODE.values() for m in ms)


def _dac1_lines_graph(texts: Sequence[str]) -> FakeGraph:
    """The United States and every DAC1 member, each of `texts` recalling the members of the
    line its first word names (`_DAC1_LINES`)."""
    return FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            **{dcid: basis._member_node(dcid) for dcid in _DAC1_ALL_MEMBERS},
        },
        detect={
            text: {"svs": list(found), "cosine_scores": [0.9] * len(found)}
            for text in texts
            for found in [_DAC1_LINES[text.split()[0]]]
        },
        resolve={"United States": _USA},
    )


def _dac1_lines_request(texts: Sequence[str], *, message: str | None = None) -> ResolveRequest:
    """The US parts `texts` over 2010 to 2023, with `message`."""
    return ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(
                    variable_text=text,
                    entities=[ParsedEntity(text="United States", role_text="from")],
                    time_text="2010 to 2023",
                )
                for text in texts
            ],
            user_message=message,
        )
    )


def _definite_parts(response: object) -> list[DefinitePart]:
    assert isinstance(response, Resolution), response
    assert all(isinstance(part, DefinitePart) for part in response.parts), response.parts
    return cast("list[DefinitePart]", response.parts)


def _ask_dac1_parts(
    monkeypatch: pytest.MonkeyPatch, texts: Sequence[str], *, message: str | None = None
) -> list[DefinitePart]:
    """The US parts `texts`, each asked over 2010 to 2023 with `message`, the bilateral,
    multilateral or total ODA a part names its only recall, over US series of all three."""
    basis._cover(monkeypatch, _DAC1_ALL_MEMBERS)
    response = offline_resolve(
        _dac1_lines_request(texts, message=message),
        graph=_dac1_lines_graph(texts),
        llm=_PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return _definite_parts(response)


def _aid_type(part: DefinitePart) -> str | list[str] | None:
    """The DAC1 aid type the part's identity binds: a value, the refs of a set, or None."""
    (binding,) = (
        s.binding for s in part.spec.definition.identity.slots if s.property == "dac1AidType"
    )
    if isinstance(binding, IdentityBindingSet):
        return sorted(binding.refs)
    return binding.ref if isinstance(binding, IdentityBindingValue) else None


_SHARE_MESSAGE = "What share of US ODA was bilateral each year from 2010 to 2023?"


@pytest.mark.parametrize("message", [None, _SHARE_MESSAGE], ids=["no-message", "share"])
@pytest.mark.parametrize(
    ("texts", "line", "option"),
    [
        pytest.param(
            ("bilateral ODA net disbursements", "total ODA net disbursements"),
            _DAC1_BILATERAL_ODA,
            "provider:bilateral",
            id="bilateral-net",
        ),
        pytest.param(
            ("bilateral ODA gross disbursements", "total ODA gross disbursements"),
            _DAC1_BILATERAL_ODA,
            "provider:bilateral",
            id="bilateral-gross",
        ),
        pytest.param(
            ("multilateral ODA net disbursements", "total ODA net disbursements"),
            _DAC1_MULTILATERAL_ODA,
            "provider:multilateral",
            id="multilateral-net",
        ),
    ],
)
def test_a_dac1_provider_line_beside_its_total_answers_apart_with_its_own_choice(
    monkeypatch, texts: tuple[str, str], line: str, option: str, message: str | None
):
    """A part on DAC1's bilateral or multilateral ODA shares its total's five-tuple, and the
    total's aid type holds the line's. The two parts answer apart, each its own Spec, the
    line's with the provider choice its words state."""
    line_part, total_part = _ask_dac1_parts(monkeypatch, texts, message=message)

    assert line_part.spec.spec_id != total_part.spec.spec_id
    assert (_aid_type(line_part), _aid_type(total_part)) == (line, _DAC1_TOTAL_ODA)
    assert (_provider(line_part.spec).active, _provider(line_part.spec).provenance) == (
        option,
        "explicit",
    )
    assert _provider(total_part.spec).active == "provider:contributions"
    for part in (line_part, total_part):
        assert _scope(part.spec).compiled.spec_id == part.spec.spec_id
        assert "binding_folded" not in {w.code for w in part.warnings}


@pytest.mark.parametrize("with_entries", [False, True], ids=["no-scope-entries", "scope-entries"])
def test_a_resubmit_of_a_dac1_line_and_its_total_answers_two_specs(monkeypatch, with_entries: bool):
    """A dataset_resubmit of the bilateral ODA and total ODA identities answers each its own
    Spec, with or without the scope entries the fresh answers applied: a posted Spec answers
    the figure its identity names, so total ODA, which holds bilateral ODA, absorbs nothing."""
    texts = ("bilateral ODA net disbursements", "total ODA net disbursements")
    fresh = _ask_dac1_parts(monkeypatch, texts)
    entries = [
        ResubmitIdentityEntry(
            variable_text=text,
            identity=part.spec.definition.identity,
            scope_entries=list(_scope(part.spec).entries) if with_entries else None,
        )
        for text, part in zip(texts, fresh, strict=True)
    ]

    resubmitted = _definite_parts(
        offline_resolve(
            ResolveRequest(input=DatasetResubmitInput(entries=entries)),
            graph=_dac1_lines_graph(()),
            llm=_PickingLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
    )

    assert [part.spec.spec_id for part in resubmitted] == [part.spec.spec_id for part in fresh]
    assert [_aid_type(part) for part in resubmitted] == [_DAC1_BILATERAL_ODA, _DAC1_TOTAL_ODA]
    assert not any("binding_folded" in {w.code for w in part.warnings} for part in resubmitted)


def test_bilateral_and_multilateral_dac1_parts_fold_into_their_set(monkeypatch):
    """A guard on the fold: DAC1's bilateral and multilateral ODA do not nest, so
    the two parts fold into one answer binding both aid types, which states no provider
    choice. The set serves each line a part's words state, so neither part reports its
    entry as not applied."""
    first, second = _ask_dac1_parts(
        monkeypatch, ("bilateral ODA net disbursements", "multilateral ODA net disbursements")
    )

    assert first.spec.spec_id == second.spec.spec_id
    assert _aid_type(first) == [_DAC1_BILATERAL_ODA, _DAC1_MULTILATERAL_ODA]
    assert "binding_folded" in {w.code for w in second.warnings}
    for part in (first, second):
        scope = part.spec.resolved.scope_choices
        assert scope is None or not any(c.axis == "provider" for c in scope.choices)
        assert scope is None or not any(d.entry.axis == "provider" for d in scope.dropped_entries)
        assert "stated_choice_not_applied" not in {w.code for w in part.warnings}


def test_a_scope_compiling_another_identity_is_refused_by_with_scope_choices(monkeypatch):
    """Attaching a scope whose compiled identity is not the Spec raises, naming both."""
    bilateral, total = _ask_dac1_parts(
        monkeypatch, ("bilateral ODA net disbursements", "total ODA net disbursements")
    )

    with pytest.raises(ScopeNotServedError) as raised:
        with_scope_choices(total.spec, _scope(bilateral.spec))

    assert (raised.value.spec_id, raised.value.compiled_spec_id) == (
        total.spec.spec_id,
        bilateral.spec.spec_id,
    )


@pytest.mark.parametrize("mismatched", [True, False], ids=["mismatched", "control"])
@pytest.mark.parametrize("door", ["fresh", "resubmit"])
def test_a_part_whose_scope_compiles_another_identity_fails_closed(
    monkeypatch, caplog, door: str, mismatched: bool
):
    """A definite answer whose scope compiles to an identity other than its Spec answers
    no_data `facet_not_available`, logs both spec_ids, reports a degraded leg and streams
    no event under its spec_id, its trailing tasks cancelled; a fresh search stores no
    response. Each door's producer refuses it: a fresh search's terminal and a resubmit's
    entry. The control states its own scope."""
    texts = ("total ODA net disbursements",)
    (bilateral,) = _ask_dac1_parts(monkeypatch, ("bilateral ODA net disbursements",))
    (total,) = _ask_dac1_parts(monkeypatch, texts)
    if mismatched and door == "fresh":
        stated = pipeline._with_scope_choices

        def other_scope(result: RegionResult) -> RegionResult:
            return dataclasses.replace(stated(result), scope_choices=_scope(bilateral.spec))

        monkeypatch.setattr(pipeline, "_with_scope_choices", other_scope)
    if mismatched and door == "resubmit":
        monkeypatch.setattr(
            dataset_resubmit,
            "_served_scope",
            lambda _served, _region, stated=None: _scope(bilateral.spec),
        )
    request = (
        _dac1_lines_request(texts)
        if door == "fresh"
        else ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text=texts[0],
                        identity=total.spec.definition.identity,
                        scope_entries=list(_scope(total.spec).entries),
                    )
                ]
            )
        )
    )
    cache = ResponseCache()

    with caplog.at_level(logging.ERROR, logger="search.engine.region.result"):
        events = offline_events(
            request,
            graph=_dac1_lines_graph(texts if door == "fresh" else ()),
            llm=_PickingLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            stream_slot_options=True,
            response_cache=cache,
        )

    (response,) = [e.response for e in events if isinstance(e, ResponseEvent)]
    (done,) = [e for e in events if isinstance(e, DoneEvent)]
    (part,) = response.parts
    carrying = [e.kind for e in events if total.spec.spec_id in e.model_dump_json()]
    logged = [
        (record.spec_id, record.compiled_spec_id)
        for record in caplog.records
        if hasattr(record, "compiled_spec_id")
    ]
    if mismatched:
        assert isinstance(part, NoDataPart), part
        assert part.no_data.reason == "facet_not_available"
        assert done.degraded_leg
        assert carrying == []
        assert logged == [(total.spec.spec_id, bilateral.spec.spec_id)]
    else:
        assert isinstance(part, DefinitePart) and part.spec.spec_id == total.spec.spec_id
        assert not done.degraded_leg
        assert len(carrying) > 1
        assert logged == []
    if door == "fresh":
        # The resubmit door stores no response, whatever its answer.
        assert (cache.stats().entries > 0) is not mismatched
    if door == "fresh" and mismatched:
        assert part.entity_refs == total.entity_refs
        assert [ref.refs for ref in part.entity_refs] == [[_USA]]


def _dac1_identity(
    aid_type: str,
    origin: Sequence[str],
    *,
    window: tuple[int, int] | None = (2019, 2019),
    headline: bool = False,
) -> BaseIdentity:
    """A DAC1 grant-equivalent total of `aid_type` from `origin` over `window`, by default
    2019, its latest year when `window` is None, or with `headline` its OECD headline
    composite: net flows to 2017 and grant equivalents from 2018."""
    netting = [{"property": "nettingBasis", "binding": {"state": "value", "ref": "Net"}}]
    return BaseIdentity.model_validate(
        {
            "identity_version": "spec1",
            "shape": {
                "kind": "statvar_schema",
                "population_type": "FinancialFlow",
                "measured_property": "amount" if headline else "grantEquivalent",
                "stat_type": "measuredValue",
                "measurement_qualifier": "Nominal",
            },
            "slots": [
                {"property": "dac1AidType", "binding": {"state": "value", "ref": aid_type}},
                {
                    "property": "financialFlowType",
                    "binding": {"state": "value", "ref": "Disbursement"},
                },
                *(netting if headline else ()),
            ],
            "entities": {"origin": list(origin)} if origin else {},
            "requested_window": (
                {"kind": "latest"}
                if window is None
                else {"kind": "range", "start_year": window[0], "end_year": window[1]}
            ),
            **(
                {"facets": {"provenance": {"state": "value", "ref": _HEADLINE}}} if headline else {}
            ),
        }
    )


_GROUP_OF_SEVEN = "GroupOfSeven"
_DAC_COUNTRIES = "DACCountriesTotal"
_DAC_EU_MEMBERS = "DACEUMembers"
_EU_INSTITUTIONS = "EuropeanUnionInstitutions"
_DEU = "country/DEU"
_DAC1_DONORS = (
    _USA,
    _DEU,
    _DAC_COUNTRIES,
    _GROUP_OF_SEVEN,
    _EU_INSTITUTIONS,
    _DAC_MULTILATERALS,
    _DAC_EU_MEMBERS,
)


def _dac1_facts(*codes: str, extra: Sequence[tuple] = ()) -> ScopeFacts:
    """The fixture code index and a coverage snapshot holding series of every member of
    DAC1's aid types `codes` from every donor the DAC1 tests name, in every year from 2005 to
    2024, and the DAC1 series `extra`, each a member, a donor and its years."""
    rows = [
        *(
            (dcid, "dac1", donor, ABSENT_ENTITY, list(_ALL_YEARS))
            for code in codes
            for dcid in _DAC1_MEMBERS_BY_CODE[code]
            for donor in _DAC1_DONORS
        ),
        *((dcid, "dac1", donor, ABSENT_ENTITY, list(years)) for dcid, donor, years in extra),
    ]
    members = tuple(m for code_members in _DAC1_MEMBERS_BY_CODE.values() for m in code_members)
    index = build_coverage_index(
        rows,
        role_names=dict.fromkeys(members, RoleNames(donor="financingProvider", recipient=None)),
        facet_metadata={"dac1": FacetMetadata(provenance_id=_DAC1, unit="USD")},
    )
    return ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=FakeCoverageService(index).snapshot()
    )


_EVERY_DAC1_SCOPE = ["bilateral", "contributions", "multilateral"]


@pytest.mark.parametrize(
    ("aid_type", "origin", "expected"),
    [
        pytest.param(
            _DAC1_TOTAL_ODA,
            (_USA,),
            ("contributions", "contribution_total", _EVERY_DAC1_SCOPE),
            id="total-oda",
        ),
        pytest.param(
            _DAC1_BILATERAL_ODA,
            (_USA,),
            ("bilateral", "bilateral_total", _EVERY_DAC1_SCOPE),
            id="bilateral-oda",
        ),
        pytest.param(
            _DAC1_MULTILATERAL_ODA,
            (_USA,),
            ("multilateral", "multilateral_total", _EVERY_DAC1_SCOPE),
            id="multilateral-oda",
        ),
        pytest.param(
            _DAC1_MULTILATERAL_ODA, (_DEU, _EU_INSTITUTIONS), None, id="multilateral-pool-with-eu"
        ),
        pytest.param(
            _DAC1_TOTAL_ODA,
            (_DAC_COUNTRIES,),
            ("contributions", "contribution_total", _EVERY_DAC1_SCOPE),
            id="group-of-countries",
        ),
        pytest.param(
            _DAC1_TOTAL_ODA,
            (_GROUP_OF_SEVEN,),
            ("contributions", "contribution_total", _EVERY_DAC1_SCOPE),
            id="g7",
        ),
        pytest.param(
            _DAC1_TOTAL_ODA,
            (_EU_INSTITUTIONS,),
            ("contributions", "contribution_total", _EVERY_DAC1_SCOPE),
            id="eu-institutions",
        ),
        # A pool of an EU member and the EU institutions counts the member's core
        # contributions to the institutions twice in total ODA, which a switch from
        # bilateral ODA would reach. A total of a group holding an EU member pools one.
        pytest.param(
            _DAC1_TOTAL_ODA, (_DEU, _EU_INSTITUTIONS), None, id="pool-with-eu-institutions"
        ),
        pytest.param(
            _DAC1_TOTAL_ODA,
            (_GROUP_OF_SEVEN, _EU_INSTITUTIONS),
            None,
            id="pool-of-a-group-with-an-eu-member-and-eu-institutions",
        ),
        # The EU institutions' aid holds no core contribution of a donor outside the EU.
        pytest.param(
            _DAC1_TOTAL_ODA,
            (_USA, _EU_INSTITUTIONS),
            ("contributions", "contribution_total", _EVERY_DAC1_SCOPE),
            id="pool-of-a-non-member-and-eu-institutions",
        ),
        pytest.param(
            _DAC1_BILATERAL_ODA,
            (_DEU, _EU_INSTITUTIONS),
            None,
            id="bilateral-pool-with-eu-institutions",
        ),
        pytest.param(_DAC1_TOTAL_ODA, (_DAC_MULTILATERALS,), None, id="multilaterals"),
        pytest.param(_DAC1_TOTAL_ODA, (_USA, _DAC_MULTILATERALS), None, id="pool-with-them"),
        pytest.param(_DAC1_TOTAL_ODA, (_DAC_EU_MEMBERS,), None, id="total-of-no-declared-group"),
        pytest.param(_DAC1_TOTAL_ODA, (), None, id="no-provider"),
    ],
)
def test_each_dac1_aid_type_holds_its_declared_provider_scope_for_donors(
    aid_type: str,
    origin: tuple[str, ...],
    expected: tuple[ProviderScope, str, list[ProviderScope]] | None,
):
    """Total ODA holds the contributions scope, bilateral ODA the bilateral one and
    multilateral ODA the multilateral one, each under its row's rule, for a part naming
    countries, the EU institutions or totals of a group of countries alone. A part naming the multilaterals' total, a total of no
    declared group, a pool of the EU institutions and a member, or no provider, has no
    provider record."""
    facts = _dac1_facts(*_DAC1_MEMBERS_BY_CODE)
    identity = _dac1_identity(aid_type, origin)

    table = provider_rule(identity, None, facts)
    record = settle_provider(identity, ScopeState(), facts)

    if expected is None:
        assert table is None and record is None
        return
    assert table is not None and record is not None
    scope, rule, available = expected
    assert (record.active, record.rule, table.rule) == (f"provider:{scope}", rule, rule)
    assert [o.option_id for o in table.options if o.availability.status == "available"] == [
        f"provider:{held}" for held in available
    ]
    assert (
        apply_binding(identity, ProviderBinding(scope=scope), [], identity_version="spec1")
        == identity
    )


def _members_on(code: str, prefix: str) -> tuple[str, ...]:
    """The fixture's members of DAC1 aid type `code` whose dcid starts with `prefix`."""
    return tuple(m for m in _DAC1_MEMBERS_BY_CODE[code] if m.startswith(prefix))


@pytest.mark.parametrize(("row", "sibling"), _DAC1_PAIRS)
@pytest.mark.parametrize(
    ("donor", "prefix", "years", "available"),
    [
        pytest.param(_USA, "GrantEquivalent_", (2019,), True, id="covered"),
        pytest.param(None, "", (), False, id="no-series"),
        pytest.param(_DEU, "GrantEquivalent_", (2019,), False, id="another-donor"),
        pytest.param(_USA, "Amount_", (2019,), False, id="another-basis"),
        pytest.param(_USA, "GrantEquivalent_", (2018, 2020), False, id="another-window"),
    ],
)
def test_a_dac1_total_offers_its_sibling_total_only_where_a_series_covers_the_part(
    row, sibling, donor: str | None, prefix: str, years: tuple[int, ...], available: bool
):
    """An option binding the other DAC1 aid type is available where that aid type holds a
    series from the part's donor, on its basis, in its window, and unavailable with
    `option_not_covered` otherwise. The part keeps the total it holds either way. The part
    is a 2019 grant-equivalent total from the United States."""
    extra = [] if donor is None else [(m, donor, years) for m in _members_on(sibling.code, prefix)]
    facts = _dac1_facts(row.code, extra=extra)
    identity = _dac1_identity(row.code, (_USA,))

    table = provider_rule(identity, None, facts)
    record = settle_provider(identity, ScopeState(), facts)

    assert table is not None and record is not None
    option = table.option(f"provider:{sibling.scope}")
    assert option is not None
    assert (option.availability.status, option.availability.code) == (
        ("available", None) if available else ("unavailable", "option_not_covered")
    )
    assert (record.active, record.rule) == (f"provider:{row.scope}", row.rule)


_GE = "GrantEquivalent_"
_SCOPE_LABELS = {
    "bilateral": OPTION_LABELS.provider_bilateral,
    "contributions": OPTION_LABELS.provider_contributions,
    "multilateral": OPTION_LABELS.provider_multilateral,
}
_NET = "Amount_FinancialFlow_Net_"
_GROSS = "Amount_FinancialFlow_Gross_"
_COVERED = ("available", None, None)
_NOT_COVERED = ("unavailable", "option_not_covered", None)


def _partial(*years: tuple[int, int]) -> tuple[str, str, list[tuple[int, int]]]:
    return ("partial", "option_not_covered", list(years))


@pytest.mark.parametrize(("row", "sibling"), _DAC1_PAIRS)
@pytest.mark.parametrize(
    ("origin", "covered", "expected"),
    [
        pytest.param((_USA,), {_USA: (2015, 2020)}, _COVERED, id="every-year"),
        pytest.param((_USA,), {_USA: (2018, 2020)}, _partial((2018, 2020)), id="later-years"),
        pytest.param(
            (_USA, _DEU),
            {_USA: (2015, 2020), _DEU: (2015, 2020)},
            _COVERED,
            id="pool-every-year",
        ),
        pytest.param(
            (_USA, _DEU),
            {_USA: (2015, 2020), _DEU: (2017, 2020)},
            _partial((2017, 2020)),
            id="pool-later-years",
        ),
        pytest.param((_USA, _DEU), {_USA: (2015, 2020)}, _NOT_COVERED, id="pool-one-donor"),
    ],
)
def test_a_dac1_sibling_option_serves_the_years_every_donor_holds(
    row, sibling, origin: tuple[str, ...], covered: dict[str, tuple[int, int]], expected
):
    """A 2015 to 2020 grant-equivalent total offers the other DAC1 aid type over the years
    each donor it names holds a series of it: available where they hold every year the
    total holds, partial over the years they hold where those are fewer, and unavailable
    where a donor of the pool holds none."""
    extra = [
        (member, donor, range(first, last + 1))
        for donor, (first, last) in covered.items()
        for member in _members_on(sibling.code, _GE)
    ]
    facts = _dac1_facts(row.code, extra=extra)

    table = provider_rule(_dac1_identity(row.code, origin, window=(2015, 2020)), None, facts)

    assert table is not None
    option = table.option(f"provider:{sibling.scope}")
    assert option is not None
    availability = option.availability
    assert (availability.status, availability.code, availability.years) == expected


@pytest.mark.parametrize(("row", "sibling"), _DAC1_PAIRS)
@pytest.mark.parametrize(
    ("origin", "sibling_years", "expected", "window"),
    [
        pytest.param((_USA,), {_USA: (2018, 2023)}, _COVERED, 2023, id="same-year"),
        pytest.param(
            (_USA, _DEU),
            {_USA: (2005, 2023), _DEU: (2005, 2023)},
            _COVERED,
            2023,
            id="pool-same-year",
        ),
        pytest.param(
            (_USA,), {_USA: (2018, 2020)}, _partial((2020, 2020)), 2020, id="earlier-year"
        ),
        # The pool's read of the other total elects 2023, which Germany does not hold, so
        # the option serves the newest year both hold.
        pytest.param(
            (_USA, _DEU),
            {_USA: (2005, 2023), _DEU: (2005, 2015)},
            _partial((2015, 2015)),
            2015,
            id="pool-one-donor-ends-earlier",
        ),
        pytest.param((_USA, _DEU), {_USA: (2018, 2023)}, _NOT_COVERED, None, id="pool-one-donor"),
        pytest.param(
            (_USA, _DEU),
            {_USA: (2015, 2016), _DEU: (2019, 2020)},
            _NOT_COVERED,
            None,
            id="pool-no-shared-year",
        ),
    ],
)
def test_a_dac1_sibling_option_on_a_latest_window_serves_the_year_its_pool_shares(
    row,
    sibling,
    origin: tuple[str, ...],
    sibling_years: dict[str, tuple[int, int]],
    expected,
    window: int | None,
):
    """A total each donor holds from 2005 to 2023, asking for the latest year, elects 2023.
    The other DAC1 aid type serves the newest year every donor holds it in, as its read
    elects among those years: available where that year is 2023, partial over that one
    year otherwise, stated in its label, and unavailable where the donors share no year. A
    switch reads that year."""
    extra = [
        *(
            (member, donor, range(2005, 2024))
            for donor in origin
            for member in _members_on(row.code, _GE)
        ),
        *(
            (member, donor, range(first, last + 1))
            for donor, (first, last) in sibling_years.items()
            for member in _members_on(sibling.code, _GE)
        ),
    ]
    facts = _dac1_facts(extra=extra)
    identity = _dac1_identity(row.code, origin, window=None)

    table = provider_rule(identity, None, facts)
    assert table is not None
    option = table.option(f"provider:{sibling.scope}")
    assert option is not None
    switched = build_part_scope(
        base=identity, entries=[switch(option.option_id)], records={}, facts=facts
    )

    availability = option.availability
    assert (availability.status, availability.code, availability.years) == expected
    label = _SCOPE_LABELS[sibling.scope]
    assert option.label == (label if availability.status != "partial" else f"{label}, {window}")
    if window is None:
        assert not isinstance(switched, PartScope)
        return
    assert isinstance(switched, PartScope)
    assert _slot_ref(switched.compiled.identity, "dac1AidType") == sibling.code
    assert switched.compiled.identity.requested_window == IdentityWindowRange(
        start_year=window, end_year=window
    )


@pytest.mark.parametrize(("row", "sibling"), _DAC1_PAIRS)
@pytest.mark.parametrize(
    ("prefixes", "expected"),
    [
        pytest.param((_NET, _GE), _COVERED, id="both-bases"),
        pytest.param((_NET,), _partial((2016, 2017)), id="net-only"),
        pytest.param((_GE,), _partial((2018, 2019)), id="grant-equivalent-only"),
    ],
)
def test_a_dac1_sibling_option_on_the_headline_reads_each_basis_it_splices(
    row, sibling, prefixes: tuple[str, ...], expected
):
    """On the OECD headline over 2016 to 2019, the other DAC1 aid type serves the years its
    net series hold before 2018 and its grant-equivalent series hold from 2018."""
    extra = [
        (member, _USA, _ALL_YEARS)
        for prefix in prefixes
        for member in _members_on(sibling.code, prefix)
    ]
    facts = _dac1_facts(row.code, extra=extra)
    identity = _dac1_identity(row.code, (_USA,), window=(2016, 2019), headline=True)

    table = provider_rule(identity, None, facts)

    assert table is not None
    option = table.option(f"provider:{sibling.scope}")
    assert option is not None
    availability = option.availability
    assert (availability.status, availability.code, availability.years) == expected


def test_a_switch_of_basis_and_provider_together_judges_the_sibling_on_the_switched_basis():
    """The United States' total ODA holds grant-equivalent and gross series and its bilateral
    ODA gross series alone, over 2015 to 2020. On the grant-equivalent total, bilateral ODA
    is not covered. Switching to gross and to bilateral flows in one resubmit judges
    bilateral ODA on gross, so it compiles to the identity and choices the two switches
    compile to one after the other."""
    extra = [
        *(
            (member, _USA, range(2015, 2021))
            for prefix in (_GE, _GROSS)
            for member in _members_on(_DAC1_TOTAL_ODA, prefix)
        ),
        *((member, _USA, range(2015, 2021)) for member in _members_on(_DAC1_BILATERAL_ODA, _GROSS)),
    ]
    facts = _dac1_facts(extra=extra)
    base = _dac1_identity(_DAC1_TOTAL_ODA, (_USA,), window=(2015, 2020))
    to_gross, to_bilateral = switch("measure_basis:gross"), switch("provider:bilateral")

    alone = build_part_scope(base=base, entries=[to_bilateral], records={}, facts=facts)
    gross = build_part_scope(base=base, entries=[to_gross], records={}, facts=facts)
    assert isinstance(gross, PartScope)
    in_turn = build_part_scope(
        base=gross.compiled.identity, entries=[to_bilateral], records={}, facts=facts
    )
    together = build_part_scope(
        base=base, entries=[to_gross, to_bilateral], records={}, facts=facts
    )

    assert alone == Refusal(
        code="requested_option_unavailable", entry=0, cause="option_not_covered"
    )
    assert isinstance(in_turn, PartScope) and isinstance(together, PartScope)
    assert _slot_ref(together.compiled.identity, "dac1AidType") == _DAC1_BILATERAL_ODA
    assert together.compiled.spec_id == in_turn.compiled.spec_id
    (provider_together,) = (c for c in together.choices if c.axis == "provider")
    (provider_in_turn,) = (c for c in in_turn.choices if c.axis == "provider")
    assert provider_together.active == provider_in_turn.active == "provider:bilateral"
    assert provider_together.options == provider_in_turn.options


def test_two_switches_whose_options_conflict_refuse_the_conflict_whatever_each_edits():
    """The imputed table holds gross disbursements alone, so a switch to the inclusive scope
    and one to net flows, each available on the gross part, refuse as conflicting, naming
    the switch to inclusive as the blocker, and neither is judged on the identity the other
    would produce."""
    net = tuple(
        _crs_member(
            code,
            measured_property="amount",
            netting="Net",
            flow=_ODA,
            modality="CRSCooperationModalityA01",
        )
        for code in ("CRSPurposeCode120", "CRSPurposeCode130")
    )
    rows, extra = _coverage_rows(_ALL_YEARS)
    rows += [(dcid, "crs", _USA, _KEN, list(_BILATERAL_YEARS)) for dcid in net]
    extra["role_names"] |= dict.fromkeys(net, _FLOW)
    index = build_coverage_index(rows, **extra)
    facts = ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=FakeCoverageService(index).snapshot()
    )
    entries = [switch("provider:inclusive"), switch("measure_basis:net")]

    compiled = build_part_scope(
        base=_bilateral_identity(), entries=entries, records={}, facts=facts
    )

    assert compiled == Refusal(
        code="conflicting_requested_options",
        entry=1,
        cause="imputed_gross_disbursements_only",
        blocker=0,
    )


@pytest.mark.parametrize(("row", "sibling"), _DAC1_PAIRS)
def test_a_partial_dac1_sibling_option_serves_the_years_the_part_holds_over_their_run(row, sibling):
    """A 2015 to 2020 total the United States holds from 2015 to 2017, whose other DAC1 aid
    type it holds from 2016 to 2020: the option serves 2016 and 2017, the years both hold,
    and a switch reads that run."""
    extra = [
        *((member, _USA, range(2015, 2018)) for member in _members_on(row.code, _GE)),
        *((member, _USA, range(2016, 2021)) for member in _members_on(sibling.code, _GE)),
    ]
    facts = _dac1_facts(extra=extra)
    identity = _dac1_identity(row.code, (_USA,), window=(2015, 2020))

    table = provider_rule(identity, None, facts)
    assert table is not None
    option = table.option(f"provider:{sibling.scope}")
    assert option is not None
    switched = build_part_scope(
        base=identity, entries=[switch(option.option_id)], records={}, facts=facts
    )

    availability = option.availability
    assert (availability.status, availability.code, availability.years) == _partial((2016, 2017))
    assert option.label == f"{_SCOPE_LABELS[sibling.scope]}, 2016 to 2017"
    assert isinstance(switched, PartScope)
    assert _slot_ref(switched.compiled.identity, "dac1AidType") == sibling.code
    assert switched.compiled.identity.requested_window == IdentityWindowRange(
        start_year=2016, end_year=2017
    )


@pytest.mark.parametrize(("row", "sibling"), _DAC1_PAIRS)
@pytest.mark.parametrize(
    ("own", "sibling_years", "expected"),
    [
        # A donor holding no year of the part's own total places no demand on the other.
        pytest.param(
            {_USA: (2015, 2020)},
            {_USA: (2015, 2020), _DEU: (2019, 2019)},
            _COVERED,
            id="a-donor-holding-no-year",
        ),
        # Each donor holds the other total over its own run of the part's years.
        pytest.param(
            {_USA: (2015, 2017), _DEU: (2018, 2020)},
            {_USA: (2015, 2017), _DEU: (2018, 2020)},
            _COVERED,
            id="different-runs-each-donor-holds-its-own",
        ),
        pytest.param(
            {_USA: (2015, 2020), _DEU: (2015, 2020)},
            {_USA: (2015, 2020), _DEU: (2018, 2020)},
            _partial((2018, 2020)),
            id="a-donor-holding-part-of-its-run",
        ),
        # With no year of the part's own total held, the other total is available only
        # where every donor holds it in the window.
        pytest.param(
            {},
            {_USA: (2015, 2020), _DEU: (2019, 2019)},
            _COVERED,
            id="no-own-year-every-donor-holds-the-other",
        ),
        pytest.param({}, {_USA: (2015, 2020)}, _NOT_COVERED, id="no-own-year-one-donor-holds"),
        pytest.param({}, {}, _NOT_COVERED, id="no-own-year-no-donor-holds"),
    ],
)
def test_a_dac1_sibling_option_is_measured_against_the_years_any_donor_of_the_pool_holds(
    row,
    sibling,
    own: dict[str, tuple[int, int]],
    sibling_years: dict[str, tuple[int, int]],
    expected,
):
    """A pool's answer holds the years any of its donors holds the part's own total in. A
    year is covered when every donor holding the part's total in it holds the other total
    in it, so a donor holding neither places no demand, and a donor holding the other total
    over part of its own run leaves the option partial over the years covered. A partial
    option states its years in its label."""
    extra = [
        *(
            (member, donor, range(first, last + 1))
            for donor, (first, last) in own.items()
            for member in _members_on(row.code, _GE)
        ),
        *(
            (member, donor, range(first, last + 1))
            for donor, (first, last) in sibling_years.items()
            for member in _members_on(sibling.code, _GE)
        ),
    ]
    facts = _dac1_facts(extra=extra)
    identity = _dac1_identity(row.code, (_USA, _DEU), window=(2015, 2020))

    table = provider_rule(identity, None, facts)

    assert table is not None
    option = table.option(f"provider:{sibling.scope}")
    assert option is not None
    availability = option.availability
    assert (availability.status, availability.code, availability.years) == expected
    label = _SCOPE_LABELS[sibling.scope]
    if availability.years is None:
        assert option.label == label
    else:
        (first, last) = availability.years[-1]
        years = str(first) if first == last else f"{first} to {last}"
        assert option.label == f"{label}, {years}"


@pytest.mark.parametrize(("row", "sibling"), _DAC1_PAIRS)
def test_a_latest_dac1_sibling_option_no_donor_demands_is_unavailable(monkeypatch, row, sibling):
    """Where the series count elects a year for the part's latest read and the donor scan
    finds no donor holding its own total in it, no donor demands the year, and the other
    DAC1 aid type is unavailable with `option_not_covered`."""
    facts = _dac1_facts(row.code, sibling.code)
    monkeypatch.setattr(provider_options, "donor_years", lambda table, *, facts: {})

    table = provider_rule(_dac1_identity(row.code, (_USA,), window=None), None, facts)

    assert table is not None
    option = table.option(f"provider:{sibling.scope}")
    assert option is not None
    availability = option.availability
    assert (availability.status, availability.code, availability.years) == _NOT_COVERED


_GBR = "country/GBR"


@pytest.mark.parametrize(
    ("window", "kept"),
    [
        pytest.param((2010, 2019), False, id="member-throughout"),
        pytest.param((2015, 2022), False, id="member-in-part"),
        pytest.param((2021, 2024), True, id="after-leaving"),
    ],
)
def test_a_pool_of_the_eu_institutions_reads_eu_membership_over_its_window(
    window: tuple[int, int], kept: bool
):
    """The United Kingdom funded the EU institutions until it left the EU in 2020, so a
    pool of the two counts its core contributions twice in total ODA over any window
    holding a year of its membership, and has no provider record there. A window after it
    left keeps the record."""
    extra = [
        (member, _GBR, _ALL_YEARS)
        for code in (_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA)
        for member in _DAC1_MEMBERS_BY_CODE[code]
    ]
    facts = _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA, extra=extra)
    identity = _dac1_identity(_DAC1_TOTAL_ODA, (_GBR, _EU_INSTITUTIONS), window=window)

    record = settle_provider(identity, ScopeState(), facts)

    assert (record is not None) == kept


def test_a_convention_the_pass_cannot_serve_leaves_the_part_on_the_option_it_holds():
    """Where a matched convention's option is not served, the record holds the part's own
    option before the bilateral one, so it names only a total the answer reads. DAC1's total
    ODA keeps the contributions scope though bilateral ODA is available."""
    facts = _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA)
    table = provider_rule(_dac1_identity(_DAC1_TOTAL_ODA, (_USA,)), None, facts)
    (convention,) = (row for row in PROVIDER_CONVENTIONS if row.scope == "inclusive")

    assert table is not None
    bilateral = table.option("provider:bilateral")
    assert bilateral is not None and bilateral.availability.status == "available"
    record = settled(table, ScopeState(), convention)

    assert (record.active, record.rule) == ("provider:contributions", "contribution_total")


def test_only_a_published_total_offers_a_provider_option_binding_another_code():
    """A provider option binding a slot reads another published total, so a table of a part
    the CRS serves refuses one, and a published total's table holds one only as published."""
    crs = provider_rule(_bilateral_identity(), None, _facts())
    dac1 = provider_rule(
        _dac1_identity(_DAC1_TOTAL_ODA, (_USA,)),
        None,
        _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA),
    )
    assert crs is not None and dac1 is not None
    slot_options = tuple(o for o in dac1.options if isinstance(o.binding, SlotBinding))
    assert slot_options

    with pytest.raises(ScopeTableError):
        dataclasses.replace(crs, options=(*crs.options, *slot_options))
    with pytest.raises(ScopeTableError):
        dataclasses.replace(dac1, published=False)


def test_a_stated_provider_scope_on_the_multilaterals_dac1_total_is_reported_not_offered(
    monkeypatch,
):
    """The multilaterals' DAC1 total is an aid part with no provider axis, so a typed
    "bilateral" on it is reported as not applied with `provider_not_offered`, and the part
    warns that it cannot count the scope."""
    members = (*_DAC1_TOTAL_MEMBERS, *_DAC1_BILATERAL_MEMBERS)
    patch_coverage(
        monkeypatch,
        [(dcid, "dac1", _DAC_MULTILATERALS, ABSENT_ENTITY, list(_ALL_YEARS)) for dcid in members],
        role_names=dict.fromkeys(members, RoleNames(donor="financingProvider", recipient=None)),
        facet_metadata={"dac1": FacetMetadata(provenance_id=_DAC1, unit="USD")},
    )
    graph = _graph("aid", _DAC1_TOTAL_MEMBERS)
    label = "multilaterals (DAC)"
    graph = FakeGraph(
        nodes={**graph._nodes, _DAC_MULTILATERALS: {"label": label, "type": "Organization"}},
        detect=graph._detect,
        resolve={label: _DAC_MULTILATERALS},
    )
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="aid",
                        entities=[ParsedEntity(text=label, role_text="from")],
                        time_text="2019",
                    )
                ],
                user_message="bilateral aid in 2019",
            )
        ),
        graph=graph,
        llm=_PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    identity = part.spec.definition.identity
    assert identity.entities["origin"] == [_DAC_MULTILATERALS]
    assert _slot_ref(identity, "dac1AidType") == _DAC1_TOTAL_ODA
    scope = _scope(part.spec)
    assert all(choice.axis != "provider" for choice in scope.choices)
    (dropped,) = (d for d in scope.dropped_entries if d.entry.axis == "provider")
    assert (dropped.entry.option_id, dropped.code, dropped.cause) == (
        "provider:bilateral",
        "stated_choice_not_applied",
        "provider_not_offered",
    )
    (warning,) = (w for w in part.warnings if w.code == "stated_choice_not_applied")
    assert warning.params == {
        "axis": "provider",
        "stated": "provider:bilateral",
        "cause": "provider_not_offered",
    }


@pytest.mark.parametrize(
    "origin",
    [pytest.param((), id="no-donor"), pytest.param((_DAC_MULTILATERALS,), id="multilaterals")],
)
def test_a_stated_provider_scope_on_a_dac1_total_with_no_provider_axis_is_not_offered(
    origin: tuple[str, ...],
):
    """A DAC1 total naming no donor, or the multilaterals' total, is an aid part with no
    provider axis, so the scope reports a stated "bilateral" read for it as not applied with
    `provider_not_offered`, which tells it from a part, as GNI, that counts no provider. A
    part with no choice keeps that scope where it compiles the answer's own Spec, so the
    warning it raises has its row, and attaches none, raising nothing, where it does not."""
    facts = _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA)
    identity = _dac1_identity(_DAC1_TOTAL_ODA, origin)
    entry = explicit("provider:bilateral")

    built = build_part_scope(
        base=identity, entries=[], records={}, facts=facts, read=(entry,), refuse=False
    )

    assert settle_provider(identity, ScopeState(entries=(entry,)), facts) is None
    assert isinstance(built, PartScope)
    assert all(choice.axis != "provider" for choice in built.choices)
    (dropped,) = built.dropped_entries
    assert (dropped.entry, dropped.code, dropped.cause) == (
        entry,
        "stated_choice_not_applied",
        "provider_not_offered",
    )
    # A record on an axis the part lacks attaches the entry; with no donor it settles no
    # choice, and the part still states a scope, so the warning has its row.
    sector = AxisRecord(axis="sector", rule="test", active="sector:120", provenance="default")
    selection = ScopeState(entries=(entry,), records={"sector": sector})
    answer = identity_spec_id(identity)
    decision = decide_scope(answer, identity, selection=selection, facts=facts)
    assert decision.scope is not None
    assert [d.cause for d in decision.scope.dropped_entries] == ["provider_not_offered"]
    assert [w.params["cause"] for w in _answer_warnings(decision)] == ["provider_not_offered"]
    if not origin:
        # With no donor the scope has no choice and compiles the answer's identity, so it
        # attaches as built: hashing its identities gives its ids, as the checks that a
        # scope states its answer's Spec read (`result.unserved_scope_refusal`,
        # `same_shape._collapse_group`).
        scope = decision.scope
        assert scope.choices == []
        assert scope.compiled.spec_id == identity_spec_id(scope.compiled.identity) == answer
        assert scope.id == scope.base.spec_id == identity_spec_id(scope.base.identity)
        # An answer whose Spec that scope does not compile attaches none, so it carries
        # neither the row nor the warning.
        other = decide_scope("spec_other", identity, selection=selection, facts=facts)
        assert other.scope is None
        assert _answer_warnings(other) == ()


@pytest.mark.parametrize(
    ("aid_type", "option"),
    [
        pytest.param(_DAC1_BILATERAL_ODA, "provider:bilateral", id="bilateral-oda"),
        pytest.param(_DAC1_MULTILATERAL_ODA, "provider:multilateral", id="multilateral-oda"),
    ],
)
@pytest.mark.parametrize("path", ["read", "posted"])
def test_a_stated_provider_scope_the_dac1_total_counts_is_served_with_no_provider_axis(
    aid_type: str, option: str, path: str
):
    """ "Bilateral ODA in 2022" names no donor, so DAC1's bilateral ODA has no provider axis,
    yet the answer is bilateral ODA: the stated entry is served, with no dropped row and no
    warning, whether the fresh scope reads it or a merge posts it and compile refuses it.
    So for "multilateral ODA in 2022" on DAC1's multilateral ODA."""
    facts = _dac1_facts(_DAC1_TOTAL_ODA, aid_type)
    identity = _dac1_identity(aid_type, ())
    entry = explicit(option)
    sector = AxisRecord(axis="sector", rule="test", active="sector:120", provenance="default")

    if path == "read":
        decision = decide_scope(
            "spec_served",
            identity,
            selection=ScopeState(entries=(entry,), records={"sector": sector}),
            facts=facts,
        )
        dropped = [] if decision.scope is None else decision.scope.dropped_entries
        assert _answer_warnings(decision) == ()
    else:
        built = build_part_scope(
            base=identity, entries=[entry], records={}, facts=facts, refuse=False
        )
        assert isinstance(built, PartScope)
        dropped = built.dropped_entries

    assert dropped == []


@pytest.mark.parametrize(
    ("make", "listed", "unlisted"),
    [
        pytest.param(explicit, "provider_not_offered", "provider_not_offered", id="stated"),
        pytest.param(switch, "option_unknown", "axis_absent", id="switched"),
        pytest.param(carried, "option_unknown", "axis_absent", id="carried"),
    ],
)
def test_only_a_stated_provider_entry_the_part_cannot_offer_is_provider_not_offered(
    make, listed: str, unlisted: str
):
    """A multilateral entry on a CRS part, whose table lists no such option, and a bilateral
    one on a DAC1 total naming no donor, which has no provider table, are
    `provider_not_offered` only where the request's words stated them. A carried or
    switched entry keeps `option_unknown` or `axis_absent`."""
    crs_facts, crs = _facts(), _bilateral_identity()
    multilateral = make("provider:multilateral")
    record = settle_provider(crs, ScopeState(entries=(multilateral,)), crs_facts)
    assert record is not None
    dac1_facts = _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA)
    bilateral = make("provider:bilateral")

    on_crs = build_part_scope(
        base=crs,
        entries=[],
        records={"provider": record},
        facts=crs_facts,
        read=(multilateral,),
        refuse=False,
    )
    on_dac1 = build_part_scope(
        base=_dac1_identity(_DAC1_TOTAL_ODA, ()),
        entries=[],
        records={},
        facts=dac1_facts,
        read=(bilateral,),
        refuse=False,
    )

    assert isinstance(on_crs, PartScope)
    assert isinstance(on_dac1, PartScope)
    assert [d.cause for d in on_crs.dropped_entries] == [listed]
    assert [d.cause for d in on_dac1.dropped_entries] == [unlisted]


def test_a_stated_provider_scope_on_an_eu_pool_over_the_headline_is_not_offered_and_warns():
    """A pool of a member state and the EU institutions has no provider record, and over a
    window spanning 2018 it reads the OECD headline, which splices DAC1's total. The part
    still counts a provider scope, so a stated "bilateral" is reported as
    `provider_not_offered` and warns, as it does over one grant-equivalent year."""
    facts = _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA)
    identity = _dac1_identity(
        _DAC1_TOTAL_ODA, (_DEU, _EU_INSTITUTIONS), window=(2015, 2020), headline=True
    )
    headline = AxisRecord(
        axis="measure_basis",
        rule=BASIS_RULE,
        active="measure_basis:oecd_headline",
        provenance="default",
    )
    selection = ScopeState(
        entries=(explicit("provider:bilateral"),), records={"measure_basis": headline}
    )

    decision = decide_scope("spec_pool", identity, selection=selection, facts=facts)

    assert decision.scope is not None
    assert [d.cause for d in decision.scope.dropped_entries] == ["provider_not_offered"]
    assert [(w.code, w.params) for w in _answer_warnings(decision)] == [
        (
            "stated_choice_not_applied",
            {
                "axis": "provider",
                "stated": "provider:bilateral",
                "cause": "provider_not_offered",
                "why": "pooled_providers",
            },
        )
    ]


@pytest.mark.parametrize(
    ("aid_type", "causes"),
    [
        pytest.param(_DAC1_TOTAL_ODA, ["provider_not_offered"], id="total-oda"),
        pytest.param(_DAC1_BILATERAL_ODA, [], id="bilateral-oda"),
    ],
)
@pytest.mark.parametrize("path", ["read", "posted"])
def test_a_stated_provider_entry_on_an_eu_pool_is_judged_alike_posted_or_read(
    aid_type: str, causes: list[str], path: str
):
    """A pool of a member state and the EU institutions has no provider record. A stated
    "bilateral" a same-shape merge posts from its members ("bilateral ODA from Germany" and
    "bilateral ODA from EU Institutions") compiles nowhere, and is reported as the same
    entry read by a fresh part asking for the pool: served on the pool's bilateral ODA, and
    `provider_not_offered` on its total ODA."""
    facts = _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA)
    identity = _dac1_identity(aid_type, (_DEU, _EU_INSTITUTIONS))
    entry = explicit("provider:bilateral")

    built = build_part_scope(
        base=identity,
        entries=[entry] if path == "posted" else [],
        records={},
        facts=facts,
        read=() if path == "posted" else (entry,),
        refuse=False,
    )

    assert isinstance(built, PartScope)
    assert [d.cause for d in built.dropped_entries] == causes


def test_a_merged_stated_entry_is_judged_after_compile_drops_the_posted_one():
    """A merge posts one member's stated "bilateral" and reads another member's stated
    "including multilateral" it left out. Compile drops the posted entry on the EU pool,
    which has no provider record, so the read entry is judged on a part no entry settles:
    both are `provider_not_offered`, and neither is lost to `entry_on_axis`."""
    facts = _dac1_facts(_DAC1_TOTAL_ODA, _DAC1_BILATERAL_ODA)
    identity = _dac1_identity(_DAC1_TOTAL_ODA, (_DEU, _EU_INSTITUTIONS))
    posted, read = explicit("provider:bilateral"), explicit("provider:inclusive")

    built = build_part_scope(
        base=identity, entries=[posted], records={}, facts=facts, read=(read,), refuse=False
    )

    assert isinstance(built, PartScope)
    assert [(d.entry.option_id, d.cause) for d in built.dropped_entries] == [
        ("provider:inclusive", "provider_not_offered"),
        ("provider:bilateral", "provider_not_offered"),
    ]


def test_a_carried_inclusive_scope_on_dac1_bilateral_oda_is_dropped_with_the_reason():
    """DAC1's bilateral ODA is a total of another table than the CRS, so a carried
    inclusive scope is not offered there. The part keeps bilateral ODA under its own rule and
    reports the entry with the reason."""
    facts = ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=empty_coverage_snapshot()
    )
    identity = _dac1_identity(_DAC1_BILATERAL_ODA, (_USA,))
    entry = carried("provider:inclusive")

    record = settle_provider(identity, ScopeState(entries=(entry,)), facts)
    assert record is not None
    built = build_part_scope(
        base=identity,
        entries=[],
        records={"provider": record},
        facts=facts,
        read=(entry,),
        refuse=False,
    )

    assert (record.active, record.provenance, record.rule) == (
        "provider:bilateral",
        "default",
        "bilateral_total",
    )
    assert isinstance(built, PartScope)
    assert built.compiled.spec_id == identity_spec_id(identity)
    (dropped,) = built.dropped_entries
    assert (dropped.entry, dropped.code, dropped.cause) == (
        entry,
        "carried_choice_not_applied",
        "provider_not_offered",
    )


def _scope_of(option_id: str) -> str:
    """The provider scope option `option_id` holds."""
    return option_id.removeprefix("provider:")


def _held_choice(identity: BaseIdentity, facts: ScopeFacts) -> str:
    """The provider option a resubmit of `identity` with no entries answers."""
    built = build_part_scope(base=identity, entries=[], records={}, facts=facts)
    assert isinstance(built, PartScope)
    (choice,) = (c for c in built.choices if c.axis == "provider")
    return choice.active


def _assert_holds_available(identity: BaseIdentity, facts: ScopeFacts) -> None:
    """A fresh search's record of `identity` and a resubmit of it each hold an option the
    table marks available, where the axis applies. Each record's rule, and the rule each
    option names by default, describes that option's own scope."""
    table = provider_rule(identity, None, facts)
    record = settle_provider(identity, ScopeState(), facts)
    total = settle_provider(identity, _total(), facts)

    assert (table is None) == (record is None) == (total is None)
    if table is None or record is None or total is None:
        return
    for active in (record.active, total.active, _held_choice(identity, facts)):
        option = table.option(active)
        assert option is not None and option.availability.status == "available", active
    for held in (record, total):
        assert _RULE_SCOPES[held.rule] == _scope_of(held.active), held
    for option in table.options:
        assert _RULE_SCOPES[table.rule_of(option.option_id)] == _scope_of(option.option_id)


def test_every_declared_provider_rule_names_one_scope():
    """Each provider rule a table or record can name belongs to one declared row, so the
    scope it describes is defined, and each scope has its own default rule."""
    rules = [
        *(row.rule for row in PROVIDER_SCOPE_RULES),
        *(row.rule for row in PROVIDER_CONVENTIONS),
        *(row.rule for row in PUBLISHED_PROVIDER_SCOPES),
    ]
    assert len(rules) == len(set(rules))
    scopes = [row.scope for row in PROVIDER_SCOPE_RULES]
    assert len(scopes) == len(set(scopes))


@pytest.mark.parametrize("row", _DAC1_ROWS, ids=lambda row: row.code)
@pytest.mark.parametrize("covered", [True, False], ids=["both-covered", "own-covered"])
@pytest.mark.parametrize(
    "origin",
    [
        (_USA,),
        (_DAC_COUNTRIES,),
        (_EU_INSTITUTIONS,),
        (_USA, _DEU),
        (_DEU, _EU_INSTITUTIONS),
        (_USA, _DAC_MULTILATERALS),
        (_DAC_EU_MEMBERS,),
    ],
    ids=lambda origin: "+".join(origin),
)
def test_a_dac1_record_never_holds_an_option_it_marks_unavailable(row, covered, origin):
    """For every declared DAC1 row and every kind of provider set, with the other aid type's
    series or without them, the record's active option, fresh or carried to a resubmit, is
    available on the table it reads."""
    codes = tuple(_DAC1_MEMBERS_BY_CODE) if covered else (row.code,)
    _assert_holds_available(_dac1_identity(row.code, origin), _dac1_facts(*codes))


@pytest.mark.parametrize(
    ("inclusive", "latest", "rows"),
    [
        pytest.param(False, False, None, id="bilateral-covered"),
        pytest.param(True, False, None, id="inclusive-covered"),
        pytest.param(True, True, None, id="inclusive-latest-covered"),
        # The tables cover no common year, so a latest read elects none.
        pytest.param(
            True,
            True,
            [
                *((dcid, "crs", _USA, _KEN, [2024]) for dcid in _CRS_MEMBERS),
                *((dcid, "imputed", _USA, _KEN, [2010]) for dcid in _IMPUTED_MEMBERS),
            ],
            id="inclusive-latest-no-common-year",
        ),
        pytest.param(
            True, False, _rows_for((_USA,), imputed=()), id="inclusive-provider-not-carried"
        ),
    ],
)
def test_a_crs_record_never_holds_an_option_it_marks_unavailable(inclusive, latest, rows):
    """On a part the CRS serves, bilateral or bound to the inclusive composite, the record's
    active option, fresh or carried to a resubmit, is available on the table it reads, even
    where the composite the part holds is not."""
    identity = _bilateral_identity(latest=latest)
    if inclusive:
        identity = apply_binding(
            identity,
            ProviderBinding(scope="inclusive", provenance=_INCLUSIVE_SOURCE),
            [],
            identity_version="spec1",
        )
    _assert_holds_available(identity, _facts(rows))


def test_a_crs_record_the_answer_cannot_serve_names_the_rule_of_the_option_it_holds():
    """A record holding the inclusive scope where its option is partial leaves the part on
    the bilateral scope it holds, under the bilateral scope's own rule."""
    facts = _facts(_coverage_rows(_FROM_2011)[0])
    identity = _bilateral_identity(origin=(_USA,)).model_copy(
        update={"requested_window": IdentityWindowRange(start_year=2005, end_year=2024)}
    )
    record = AxisRecord(
        axis="provider", rule="named_donor_total", active="provider:inclusive", provenance="default"
    )

    built = build_part_scope(base=identity, entries=[], records={"provider": record}, facts=facts)

    assert isinstance(built, PartScope)
    (choice,) = (c for c in built.choices if c.axis == "provider")
    assert (choice.active, choice.rule) == ("provider:bilateral", "bilateral_flows")
    assert (built.compiled.identity.facets or {}).get("provenance") is None


def test_a_record_of_the_bilateral_scope_strips_the_composite_the_part_holds():
    """A part bound to the inclusive composite over the latest year, whose tables hold no
    common year, is recorded on the bilateral scope, and its answer reads the bilateral
    flows alone over their own latest year."""
    rows = [
        *((dcid, "crs", _USA, _KEN, [2024]) for dcid in _CRS_MEMBERS),
        *((dcid, "imputed", _USA, _KEN, [2010]) for dcid in _IMPUTED_MEMBERS),
    ]
    facts = _facts(rows)
    bilateral = _bilateral_identity(latest=True)
    identity = apply_binding(
        bilateral,
        ProviderBinding(scope="inclusive", provenance=_INCLUSIVE_SOURCE),
        [],
        identity_version="spec1",
    )

    record = settle_provider(identity, ScopeState(), facts)
    assert record is not None
    built = build_part_scope(base=identity, entries=[], records={"provider": record}, facts=facts)

    assert (record.active, record.rule) == ("provider:bilateral", "bilateral_flows")
    assert isinstance(built, PartScope)
    (choice,) = (c for c in built.choices if c.axis == "provider")
    assert (choice.active, choice.rule) == ("provider:bilateral", "bilateral_flows")
    assert built.compiled.identity == bilateral
    assert built.base.identity == bilateral


# DAC2a's total ODA to a recipient counts a donor's bilateral flows, and stacks on DAC2a's own
# imputed multilateral ODA (aid type 106, published gross alone) for the inclusive scope, on
# gross and net flows. DAC2a reads a missing row as unknown, so the inclusive scope serves the
# years both lines hold for the part.
_DAC2A_INCLUSIVE = "provenance/ONEDAC2aBilateralAndImputedMultilateral"
_DAC2A_BILATERAL = "provenance/ONEDAC2aBilateral"
_EC = "EuropeanCommission"
(_DAC2A_SPLIT,) = BILATERAL_SOURCES
_SEN = "country/SEN"
_ALL_RECIPIENTS = "DACAllRecipients"
_DEVELOPING = "DACDevelopingCountries"
_DAC2A_ODA = {
    "Gross": "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal",
    "Net": "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal",
}
_DAC2A_IMPUTED = "AttributedAmount_FinancialFlow_Gross_Disbursement_DAC2aAidType106_Nominal"


def _dac2a_identity(
    netting: str,
    *,
    window: tuple[int, int] = (2015, 2020),
    donor: str | None = _USA,
    destination: str | None = _KEN,
) -> BaseIdentity:
    """DAC2a ODA from `donor`, every donor where it is None, to `destination`, an open
    destination where it is None, on the `netting` basis over `window`."""
    entities = {
        role: [dcid]
        for role, dcid in (("origin", donor), ("destination", destination))
        if dcid is not None
    }
    return BaseIdentity.model_validate(
        {
            **({"open_roles": ["destination"]} if destination is None else {}),
            "identity_version": "spec1",
            "shape": {
                "kind": "statvar_schema",
                "population_type": "FinancialFlow",
                "measured_property": "amount",
                "stat_type": "measuredValue",
                "measurement_qualifier": "Nominal",
            },
            "slots": [
                {
                    "property": "dac2aAidType",
                    "binding": {"state": "value", "ref": "DAC2aAidType206"},
                },
                {
                    "property": "financialFlowType",
                    "binding": {"state": "value", "ref": "Disbursement"},
                },
                {"property": "nettingBasis", "binding": {"state": "value", "ref": netting}},
            ],
            "entities": entities,
            "requested_window": {"kind": "range", "start_year": window[0], "end_year": window[1]},
        }
    )


def _dac2a_facts(
    imputed_years: Sequence[int], *, donor: str = _USA, destinations: Sequence[str] = (_KEN,)
) -> ScopeFacts:
    """The fixture code index and a coverage snapshot holding DAC2a's gross and net ODA from
    `donor` to each of `destinations` in every year from 2005 to 2024, and its imputed
    multilateral ODA in `imputed_years`."""
    members = (*_DAC2A_ODA.values(), _DAC2A_IMPUTED)
    rows = [
        *(
            (dcid, "dac2a", donor, destination, list(_ALL_YEARS))
            for dcid in _DAC2A_ODA.values()
            for destination in destinations
        ),
        *(
            (_DAC2A_IMPUTED, "dac2a", donor, destination, list(imputed_years))
            for destination in destinations
            if imputed_years
        ),
    ]
    index = build_coverage_index(
        rows,
        role_names=dict.fromkeys(members, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )
    return ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=FakeCoverageService(index).snapshot()
    )


@pytest.mark.parametrize(
    ("netting", "label"),
    [
        pytest.param("Gross", OPTION_LABELS.provider_inclusive, id="gross"),
        pytest.param("Net", OPTION_LABELS.provider_inclusive_net, id="net"),
    ],
)
def test_a_dac2a_total_offers_bilateral_plus_its_own_imputed_line_on_gross_and_net(
    netting: str, label: str
):
    """A donor's DAC2a ODA bound to no composite holds total ODA, the contributions scope,
    and offers the inclusive scope from DAC2a's own imputed line on gross and on net flows, a
    net part adding the gross imputed line as published under a label that says so. A switch
    binds the DAC2a composite and keeps the part's basis. A switch back to the bilateral
    scope reads the bilateral destinations, and one to total ODA compiles to the part's
    spec_id."""
    facts = _dac2a_facts(_ALL_YEARS)
    # An open destination: over Kenya alone total ODA reads the bilateral figures, so the
    # composite offers no switch to it (`test_a_dac2a_composite_over_bilateral_destinations_
    # offers_no_total_oda`).
    identity = _dac2a_identity(netting, destination=None)

    table = provider_rule(identity, None, facts)
    record = settle_provider(identity, _total(), facts)

    assert table is not None and record is not None
    assert (record.active, record.rule) == (
        "provider:contributions",
        "contribution_recipient_total",
    )
    inclusive = table.option("provider:inclusive")
    assert inclusive is not None
    assert inclusive.availability.status == "available"
    assert inclusive.label == label
    assert inclusive.binding == ProviderBinding(scope="inclusive", provenance=_DAC2A_INCLUSIVE)

    switched = build_part_scope(
        base=identity, entries=[switch("provider:inclusive")], records={}, facts=facts
    )
    assert isinstance(switched, PartScope)
    compiled = switched.compiled.identity
    assert (compiled.facets or {})["provenance"] == IdentityBindingValue(ref=_DAC2A_INCLUSIVE)
    assert _slot_ref(compiled, "nettingBasis") == netting
    held = build_part_scope(base=compiled, entries=[], records={}, facts=facts)
    bilateral = build_part_scope(
        base=compiled, entries=[switch("provider:bilateral")], records={}, facts=facts
    )
    back = build_part_scope(
        base=compiled, entries=[switch("provider:contributions")], records={}, facts=facts
    )
    assert isinstance(held, PartScope)
    assert isinstance(bilateral, PartScope) and isinstance(back, PartScope)
    (choice,) = (c for c in held.choices if c.axis == "provider")
    assert choice.active == "provider:inclusive"
    assert (bilateral.compiled.identity.facets or {})["provenance"] == IdentityBindingValue(
        ref=_DAC2A_BILATERAL
    )
    assert back.compiled.spec_id == identity_spec_id(identity)


def _pinned(identity: BaseIdentity, pin: dict) -> BaseIdentity:
    document = identity.model_dump(mode="json", exclude_none=True)
    return BaseIdentity.model_validate({**document, "facets": {"provenance": pin}})


def test_a_dac2a_part_pinned_to_its_own_table_still_offers_the_inclusive_scope():
    """A provenance pin to the table the composite's bilateral line reads (a question saying
    "from the OECD DAC2a") leaves the inclusive scope offered, and a switch to it replaces
    the pin with the composite."""
    facts = _dac2a_facts(_ALL_YEARS)
    identity = _pinned(_dac2a_identity("Gross"), {"state": "value", "ref": _DAC2A})

    table = provider_rule(identity, None, facts)

    assert table is not None
    inclusive = table.option("provider:inclusive")
    assert inclusive is not None
    assert inclusive.availability.status == "available"
    switched = build_part_scope(
        base=identity, entries=[switch("provider:inclusive")], records={}, facts=facts
    )
    assert isinstance(switched, PartScope)
    assert (switched.compiled.identity.facets or {})["provenance"] == IdentityBindingValue(
        ref=_DAC2A_INCLUSIVE
    )


@pytest.mark.parametrize(
    ("pin", "why"),
    [
        pytest.param({"state": "value", "ref": _DAC2A}, None, id="the-table"),
        pytest.param({"state": "set", "refs": [_DAC2A]}, None, id="set-of-the-table"),
        pytest.param({"state": "value", "ref": _CRS}, "provenance_pinned", id="other-table"),
        pytest.param(
            {"state": "set", "refs": [_DAC2A, _CRS]}, "provenance_pinned", id="set-with-other"
        ),
    ],
)
def test_a_provenance_pin_refuses_the_inclusive_scope_only_when_it_admits_another_table(pin, why):
    (source,) = (row for row in INCLUSIVE_SOURCES if row.composite == _DAC2A_INCLUSIVE)

    assert not_offered(_pinned(_dac2a_identity("Gross"), pin), source) == why


@pytest.mark.parametrize(
    ("imputed_years", "expected"),
    [
        pytest.param(range(2018, 2025), ("partial", [(2018, 2020)]), id="imputed-from-2018"),
        pytest.param((), ("unavailable", None), id="no-imputed-series"),
    ],
)
def test_a_dac2a_inclusive_option_serves_the_years_both_lines_hold(
    imputed_years: Sequence[int], expected: tuple[str, list[tuple[int, int]] | None]
):
    """DAC2a reads a missing row as unknown, so a 2015 to 2020 part whose imputed line starts
    in 2018 is offered the inclusive scope over 2018 to 2020 alone, and one with no imputed
    line is not offered it."""
    table = provider_rule(_dac2a_identity("Net"), None, _dac2a_facts(imputed_years))

    assert table is not None
    inclusive = table.option("provider:inclusive")
    assert inclusive is not None
    status, years = expected
    assert (inclusive.availability.status, inclusive.availability.years) == (status, years)
    assert inclusive.availability.code == (
        "imputed_coverage" if status == "partial" else "provider_not_offered"
    )


@pytest.mark.parametrize(
    ("donor", "offered"),
    [
        # The DAC countries, whose members the membership policy lists, hold no multilateral.
        pytest.param("DACCountriesTotal", True, id="dac-countries"),
        # DAC2a's official donors hold the multilaterals, whose outflows its total ODA counts
        # and its imputed line would add a second time.
        pytest.param("DACOfficialDonors", False, id="official-donors"),
    ],
)
def test_the_dac2a_inclusive_scope_serves_no_donor_total_holding_a_multilateral(
    donor: str, offered: bool
):
    """A DAC2a donor total whose population holds a multilateral already counts the
    multilaterals' outflows, so the part has no provider table and a stated or switched
    inclusive scope stacks no imputed line on it. A total of countries alone is offered the
    scope as a single donor is."""
    facts = _dac2a_facts(_ALL_YEARS, donor=donor)
    identity = _dac2a_identity("Gross", donor=donor)

    table = provider_rule(identity, None, facts)
    typed = settle_provider(
        identity, ScopeState(entries=(explicit("provider:inclusive"),), total=True), facts
    )
    switched = build_part_scope(
        base=identity, entries=[switch("provider:inclusive")], records={}, facts=facts
    )

    if offered:
        assert table is not None and typed is not None
        inclusive = table.option("provider:inclusive")
        assert inclusive is not None and inclusive.availability.status == "available"
        assert typed.active == "provider:inclusive"
        assert isinstance(switched, PartScope)
    else:
        assert (table, typed) == (None, None)
        assert switched == Refusal(
            code="requested_option_unavailable", entry=0, cause="axis_absent"
        )


_RULE_OF = {
    "provider:bilateral": "bilateral_destinations",
    "provider:inclusive": "bilateral_plus_imputed",
}


@pytest.mark.parametrize(
    ("message", "active", "source"),
    [
        pytest.param(None, "provider:bilateral", _DAC2A_BILATERAL, id="default"),
        pytest.param(
            "aid from the United States to Kenya in 2019 including imputed multilateral",
            "provider:inclusive",
            _DAC2A_INCLUSIVE,
            id="stated-inclusive",
        ),
    ],
)
def test_a_dac2a_recipient_answer_serves_its_own_inclusive_composite_when_asked(
    monkeypatch, message: str | None, active: str, source: str | None
):
    """A donor's aid to a recipient, which DAC2a serves on net flows, reads its bilateral
    destinations by default. Asked to include imputed multilateral aid, the fresh search
    answers DAC2a's own composite on the same net basis, not ONE's imputed table."""
    members = (*basis._DAC2A_MEMBERS, _DAC2A_IMPUTED)
    patch_coverage(
        monkeypatch,
        [(dcid, "dac2a", _USA, _KEN, list(_ALL_YEARS)) for dcid in members],
        role_names=dict.fromkeys(members, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )
    row = basis._CELLS["recipient-all-sectors"]

    spec = basis._ask(row.variable, time=row.time, recipient=row.recipient, message=message)

    choice = _provider(spec)
    assert (choice.active, choice.rule) == (active, _RULE_OF[active])
    assert _source(spec) == source
    assert _slot_ref(spec.definition.identity, "nettingBasis") == "Net"
    assert _provider_options(spec)["provider:inclusive"] == ("available", None, {})


_OFFICIAL_DONORS = "DACOfficialDonors"


def _dac2a_inclusive_answer(monkeypatch) -> Spec:
    """US aid to Kenya, asked to include imputed multilateral aid, over DAC2a series from the
    United States and from every official donor to Kenya: DAC2a's inclusive composite."""
    members = (*basis._DAC2A_MEMBERS, _DAC2A_IMPUTED)
    patch_coverage(
        monkeypatch,
        [
            (dcid, "dac2a", donor, _KEN, list(_ALL_YEARS))
            for dcid in members
            for donor in (_USA, _OFFICIAL_DONORS)
        ],
        role_names=dict.fromkeys(members, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )
    row = basis._CELLS["recipient-all-sectors"]
    spec = basis._ask(
        row.variable,
        time=row.time,
        recipient=row.recipient,
        message="aid from the United States to Kenya in 2019 including imputed multilateral",
    )
    assert _source(spec) == _DAC2A_INCLUSIVE
    return spec


def test_the_dac2a_inclusive_answer_states_its_components_sum_and_leaves_no_slot_open(
    monkeypatch,
):
    """DAC2a's inclusive answer binds every slot its members declare to one value with no
    expansion, so no slot carries the two aid-type lines apart. It serves its two members and
    states that a groupby sum adds them (`sums_components`)."""
    spec = _dac2a_inclusive_answer(monkeypatch)

    resolved = spec.resolved
    assert (resolved.stat_vars.served_count, resolved.stat_vars.sums_components) == (2, True)
    declared = [
        slot
        for slot in resolved.slots
        if slot.key.property is not None
        and slot.key.property.ref not in resolved.inapplicable_slots
    ]
    assert declared
    assert all(slot.binding.kind == "value" and slot.expansion is None for slot in declared), (
        declared
    )


@pytest.mark.parametrize(
    ("message", "sums"),
    [
        pytest.param("total health aid from the United States to Kenya", True, id="inclusive"),
        pytest.param("health aid from the United States to Kenya", False, id="bilateral"),
    ],
)
def test_a_crs_answer_states_its_components_sum_only_on_the_composite(
    monkeypatch, message: str, sums: bool
):
    _cover(monkeypatch, _ALL_YEARS)

    spec = _ask(f"{message}, 2015 to 2020", time="2015-2020")

    assert (_source(spec) == _INCLUSIVE_SOURCE) is sums
    assert spec.resolved.stat_vars.sums_components is sums


def _resubmitted(identity: BaseIdentity, scope_entries: list[Entry] | None) -> Spec:
    """`identity` posted on a dataset resubmit with `scope_entries`."""
    return _resubmitted_part(identity, scope_entries).spec


def _resubmitted_part(identity: BaseIdentity, scope_entries: list[Entry] | None) -> DefinitePart:
    """The part answering `identity` posted on a dataset resubmit with `scope_entries`."""
    row = basis._CELLS["recipient-all-sectors"]
    members = basis._ALL_MEMBERS
    graph = FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            _OFFICIAL_DONORS: {"label": "Official Donors, Total", "type": "Organization"},
            _ALL_RECIPIENTS: {"label": "All Recipients, Total", "type": "Organization"},
            _DEVELOPING: {"label": "Developing Countries, Total", "type": "Organization"},
            "DACAllMultilateralRecipients": {
                "label": "Multilateral Organisations, Total",
                "type": "Organization",
            },
            "DACOtherUnitedNations": {"label": "Other UN", "type": "Organization"},
            "EuropeanCommission": {"label": "European Commission", "type": "Organization"},
            **{dcid: basis._member_node(dcid) for dcid in members},
        },
        detect={row.variable: {"svs": list(members), "cosine_scores": [0.9] * len(members)}},
        resolve={"United States": _USA, "Kenya": _KEN},
    )
    response = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text=row.variable, identity=identity, scope_entries=scope_entries
                    )
                ]
            )
        ),
        graph=graph,
        llm=_PickingLLM(0),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _posted_dac2a(monkeypatch: pytest.MonkeyPatch, source: str, destination: str) -> DefinitePart:
    """The part answering DAC2a ODA from the United States to `destination`, bound to the
    composite `source` and posted on a dataset resubmit with no scope entries."""
    members = (*basis._DAC2A_MEMBERS, _DAC2A_IMPUTED)
    patch_coverage(
        monkeypatch,
        [
            (dcid, "dac2a", _USA, held, list(range(2015, 2021)))
            for dcid in members
            for held in (destination, _DEVELOPING)
        ],
        role_names=dict.fromkeys(members, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )
    identity = _pinned(
        _dac2a_identity("Gross", destination=destination), {"state": "value", "ref": source}
    )
    return _resubmitted_part(identity, None)


@pytest.mark.parametrize(
    ("origin", "entries"),
    [
        # A client posting the inclusive answer with its donor edited to the official donors'
        # total, which already counts the multilaterals' outflows.
        pytest.param([_OFFICIAL_DONORS], None, id="official-donors"),
        pytest.param([_OFFICIAL_DONORS], [], id="official-donors-no-entries"),
        # The harness's donor whole of the part: the base identity with origin dropped, the
        # part's provider scope as a carried entry and its basis as a switch.
        pytest.param(None, "harness", id="donor-whole"),
    ],
)
def test_an_inclusive_composite_over_providers_it_counts_twice_serves_the_bilateral_line(
    monkeypatch, origin: list[str] | None, entries: str | list[Entry] | None
):
    """DAC2a's inclusive composite adds the named donors' imputed share of multilateral
    spending. Posted over a total that holds the multilaterals, or over every donor, it would
    count their outflows twice, so the resubmit serves the bilateral line, DAC2a's bilateral
    destinations as a fresh search reads them, and reports the inclusive scope dropped as a
    carried entry the part cannot take."""
    spec = _dac2a_inclusive_answer(monkeypatch)
    base = _scope(spec).base.identity
    others = {role: refs for role, refs in base.entities.items() if role != "origin"}
    posted = base.model_copy(
        update={"entities": others if origin is None else {**others, "origin": origin}}
    )
    choice = _provider(spec)
    carried = Entry(
        axis="provider",
        option_id="provider:inclusive",
        provenance="carried",
        origin=ChoiceOrigin(choice_id=choice.id),
    )
    if entries == "harness":
        (basis_choice,) = (c for c in _scope(spec).choices if c.axis == "measure_basis")
        switch_basis = Entry(
            axis="measure_basis",
            option_id=basis_choice.active,
            provenance="explicit",
            origin=ChoiceOrigin(choice_id=basis_choice.id),
        )
        entries = [switch_basis, carried]
        expected = carried
    else:
        expected = carried.model_copy(
            update={"origin": ChoiceOrigin(choice_id=f"{identity_spec_id(posted)}:provider")}
        )

    served = _resubmitted(posted, entries)

    assert _source(served) == _DAC2A_BILATERAL
    assert served.definition.identity.entities.get("origin") == origin
    scope = served.resolved.scope_choices
    assert scope is not None
    assert [(d.entry, d.code, d.cause) for d in scope.dropped_entries] == [
        (expected, "carried_choice_not_applied", "axis_absent")
    ]


def test_an_inclusive_composite_over_a_donor_keeps_it_on_resubmit(monkeypatch):
    """The posted inclusive answer of a named donor answers the composite as it reads."""
    spec = _dac2a_inclusive_answer(monkeypatch)

    served = _resubmitted(spec.definition.identity, None)

    assert _source(served) == _DAC2A_INCLUSIVE
    assert served.spec_id == spec.spec_id
    assert served.resolved.stat_vars.sums_components is True


def test_a_switch_to_the_dac2a_inclusive_scope_states_its_components_sum(monkeypatch):
    """A plan switch posts the bilateral answer's scope base with the inclusive option as an
    explicit entry. The fresh answer reads DAC2a's bilateral destinations, a stacked
    composite of one line, which a groupby sum serves as that line. The resubmit answers
    DAC2a's inclusive composite and states that a groupby sum adds its two lines."""
    _dac2a_inclusive_answer(monkeypatch)
    row = basis._CELLS["recipient-all-sectors"]
    bilateral = basis._ask(row.variable, time=row.time, recipient=row.recipient)
    assert _source(bilateral) == _DAC2A_BILATERAL
    assert bilateral.resolved.stat_vars.sums_components is True
    assert _sums_one(bilateral)
    scope = _scope(bilateral)
    # The default bilateral scope holds no entry, so the switch adds the provider's.
    assert all(entry.axis != "provider" for entry in scope.entries)
    entries = [*scope.entries, _switch("provider:inclusive", _provider(bilateral))]

    served = _resubmitted(scope.base.identity, entries)

    assert _source(served) == _DAC2A_INCLUSIVE
    assert served.resolved.stat_vars.served_count == 2
    assert served.resolved.stat_vars.sums_components is True
    assert not _sums_one(served)


def _sums_one(spec: Spec) -> bool:
    """Whether a dump for `/v2` says that `spec` sums one component, which `/api`'s leaves out."""
    stat_vars = spec.resolved.stat_vars
    assert "sums_one_component" not in stat_vars.model_dump(mode="json")
    dumped = stat_vars.model_dump(mode="json", context=ROW_IDENTITY_CONTEXT)
    return dumped.get("sums_one_component", False)


# DAC2a's total ODA (aid type 206) counts a donor's bilateral flows to countries and regions and
# its core contributions to the multilateral agencies DAC2a lists as recipients. A fresh part
# reads the bilateral destinations alone (`provenance/ONEDAC2aBilateral`) where it names no
# destination or only bilateral ones; a part naming an agency or all recipients reads total ODA.


def _fresh_scope(identity: BaseIdentity, facts: ScopeFacts, *entries: Entry) -> PartScope | None:
    """The scope a fresh search states for an answer of `identity` whose request stated
    `entries` and asked for a total."""
    return decide_scope(
        identity_spec_id(identity),
        identity,
        selection=ScopeState(entries=entries, total=True),
        facts=facts,
    ).scope


def _provenance(identity: BaseIdentity) -> str | None:
    pin = (identity.facets or {}).get("provenance")
    return pin.ref if isinstance(pin, IdentityBindingValue) else None


def test_a_fresh_dac2a_part_switched_to_gross_from_its_base_keeps_its_bilateral_reading():
    """A fresh part of France's DAC2a ODA over every recipient settles on the bilateral
    destinations by default. A switch from net to gross posted over the scope's base with
    its entries still reads the composite, so the agencies stay out: the default is not an
    entry, so the base must carry the composite."""
    facts = _dac2a_facts(_ALL_YEARS, donor=_FRA)
    identity = _dac2a_identity("Net", donor=_FRA, destination=None)

    scope = _fresh_scope(identity, facts)
    assert scope is not None
    assert _provenance(scope.compiled.identity) == _DAC2A_BILATERAL
    entries = [e for e in scope.entries if e.axis != "measure_basis"]

    switched = build_part_scope(
        base=scope.base.identity,
        entries=[*entries, switch("measure_basis:gross")],
        records={},
        facts=facts,
    )

    assert isinstance(switched, PartScope)
    assert _provenance(switched.compiled.identity) == _DAC2A_BILATERAL
    assert _slot_ref(switched.compiled.identity, "nettingBasis") == "Gross"


def test_a_fresh_dac2a_part_at_a_country_offers_no_switch_to_total_oda():
    """Over a country DAC2a's total ODA holds no core contribution, so a fresh part settled
    on its bilateral destinations offers no switch to it."""
    facts = _dac2a_facts(_ALL_YEARS)
    identity = _dac2a_identity("Net")

    scope = _fresh_scope(identity, facts)

    assert scope is not None
    assert _provenance(scope.compiled.identity) == _DAC2A_BILATERAL
    (choice,) = (c for c in scope.choices if c.axis == "provider")
    total = next(o for o in choice.options if o.option_id == "provider:contributions")
    assert (total.availability.code, total.availability.detail) == (
        "provider_not_offered",
        {"why": "destination_bilateral"},
    )


@pytest.mark.parametrize("destination", [_KEN, None], ids=["kenya", "open"])
def test_bilateral_plus_multilateral_on_dac2a_reads_the_inclusive_composite(
    destination: str | None,
):
    """Words summing the bilateral and multilateral lines read DAC2a's inclusive composite,
    its bilateral destinations plus its imputed multilateral line, at a country and over
    every recipient alike. DAC2a's total ODA holds the contributions scope too, but its
    core contributions are recipients' rows, so the words do not name it, as they name
    DAC1's total ODA."""
    facts = _dac2a_facts(_ALL_YEARS)
    identity = _dac2a_identity("Net", destination=destination)

    scope = decide_scope(
        identity_spec_id(identity),
        identity,
        selection=ScopeState(
            entries=(explicit("provider:inclusive"),), total=True, sums_providers=True
        ),
        facts=facts,
    ).scope

    assert scope is not None
    assert _provenance(scope.compiled.identity) == _DAC2A_INCLUSIVE
    (choice,) = (c for c in scope.choices if c.axis == "provider")
    assert (choice.active, choice.provenance) == ("provider:inclusive", "explicit")
    assert scope.dropped_entries == []


@pytest.mark.parametrize(
    ("donor", "destination", "entries", "source", "choice"),
    [
        pytest.param(
            _USA,
            None,
            (),
            _DAC2A_BILATERAL,
            ("provider:bilateral", "bilateral_destinations"),
            id="top-recipients",
        ),
        pytest.param(
            _USA,
            _SEN,
            (),
            _DAC2A_BILATERAL,
            ("provider:bilateral", "bilateral_destinations"),
            id="senegal",
        ),
        pytest.param(None, None, (), _DAC2A_BILATERAL, None, id="all-donors"),
        # With no provider axis no table settles a stated entry, so the default serves it.
        pytest.param(
            None,
            None,
            (explicit("provider:contributions"),),
            None,
            None,
            id="all-donors-stated-contributions",
        ),
        pytest.param(
            None,
            None,
            (carried("provider:contributions"),),
            None,
            None,
            id="all-donors-carried-contributions",
        ),
        pytest.param(
            None,
            None,
            (explicit("provider:bilateral"),),
            _DAC2A_BILATERAL,
            None,
            id="all-donors-stated-bilateral",
        ),
        pytest.param(
            _USA,
            None,
            (explicit("provider:contributions"),),
            None,
            ("provider:contributions", "contribution_recipient_total"),
            id="stated-contributions",
        ),
        pytest.param(
            _USA,
            None,
            (explicit("provider:inclusive"),),
            _DAC2A_INCLUSIVE,
            ("provider:inclusive", "bilateral_plus_imputed"),
            id="stated-inclusive",
        ),
        pytest.param(
            _USA,
            _EC,
            (),
            None,
            ("provider:contributions", "contribution_recipient_total"),
            id="european-commission",
        ),
        pytest.param(
            _USA,
            _ALL_RECIPIENTS,
            (),
            None,
            ("provider:contributions", "contribution_recipient_total"),
            id="all-recipients",
        ),
    ],
)
def test_a_fresh_dac2a_total_reads_its_bilateral_destinations_unless_it_names_an_agency(
    donor: str | None,
    destination: str | None,
    entries: tuple[Entry, ...],
    source: str | None,
    choice: tuple[str, str] | None,
):
    """A fresh DAC2a ODA part naming no recipient, or a country, reads the composite that
    keeps the bilateral destinations alone, with or without a provider axis, as for a
    ranking over every donor; a stated inclusive scope still reads DAC2a's own imputed line.
    A part naming a multilateral agency, or all recipients, holds total ODA, and so does a
    part whose stated or carried entry asks for it. On a part with no provider axis such an
    entry, and a stated bilateral one the default serves, is not reported as dropped."""
    facts = _dac2a_facts(_ALL_YEARS, destinations=(destination or _KEN,))
    identity = _dac2a_identity("Net", donor=donor, destination=destination)
    # A binder settled the basis, so an explicit entry on an axis the part lacks is the
    # part's own, and is reported where it is not applied (`ScopeState.attached`).
    measure_basis = AxisRecord(
        axis="measure_basis",
        rule=BASIS_RULE,
        active="measure_basis:net",
        provenance="default",
    )

    scope = decide_scope(
        identity_spec_id(identity),
        identity,
        selection=ScopeState(entries=entries, records={"measure_basis": measure_basis}, total=True),
        facts=facts,
    ).scope

    # A part that reads total ODA with no axis to state a choice on states no scope.
    assert scope is not None or (source, choice) == (None, None)
    compiled = identity if scope is None else scope.compiled.identity
    assert _provenance(compiled) == source
    assert compiled.entities == identity.entities
    held = (
        [] if scope is None else [(c.active, c.rule) for c in scope.choices if c.axis == "provider"]
    )
    assert held == ([] if choice is None else [choice])
    assert scope is None or scope.dropped_entries == []


@pytest.mark.parametrize(
    ("donor", "destination"),
    [
        pytest.param(_USA, None, id="donor-to-every-recipient"),
        pytest.param(_GROUP_OF_SEVEN, "DACAfrica", id="g7-to-africa"),
    ],
)
def test_a_stated_inclusive_scope_is_served_at_converted_constant_prices(
    donor: str, destination: str | None
):
    """DAC2a ODA converted to constant 2024 dollars and stating "including imputed
    multilateral" compiles the inclusive composite, as at current prices: from one donor to
    every recipient, and from the G7's total to Africa's."""
    facts = _dac2a_facts(_ALL_YEARS, donor=donor, destinations=(destination or _KEN,))
    identity = _dac2a_identity("Net", donor=donor, destination=destination)
    document = identity.model_dump(mode="json", exclude_none=True)
    request = {"currency": "USD", "prices": "constant", "base_year": 2024}
    document["facets"] = {"unit": {"state": "value", "request": request}}

    decision = decide_scope(
        "spec_constant",
        BaseIdentity.model_validate(document),
        selection=ScopeState(entries=(explicit("provider:inclusive"),)),
        facts=facts,
    )

    assert decision.composite
    assert decision.scope is not None
    assert _provenance(decision.scope.compiled.identity) == _DAC2A_INCLUSIVE
    assert decision.scope.dropped_entries == []
    assert _answer_warnings(decision) == ()


def test_a_series_published_at_constant_prices_has_no_inclusive_scope():
    """No imputed line is published at constant prices, so a constant-price series refuses the
    inclusive scope, where the same series at current prices does not."""
    (source,) = [row for row in INCLUSIVE_SOURCES if row.composite == _DAC2A_INCLUSIVE]
    identity = _dac2a_identity("Net")
    published = identity.model_copy(
        update={"shape": identity.shape.model_copy(update={"measurement_qualifier": "RealValue"})}
    )

    assert not_offered(identity, source) is None
    assert not_offered(published, source) == "constant_prices"


@pytest.mark.parametrize(
    ("entries", "warned"),
    [
        pytest.param((explicit("provider:multilateral"),), True, id="stated-multilateral"),
        pytest.param((explicit("provider:contributions"),), False, id="served-by-default"),
    ],
)
def test_multilateral_words_on_a_dac2a_total_of_all_donors_are_reported_not_offered(
    entries: tuple[Entry, ...], warned: bool
):
    """DAC2a ODA from every donor has no provider axis and binds no multilateral party, so
    a stated "multilateral ODA" entry stays, applies nowhere, and is reported as
    `provider_not_offered` with a warning that names no served option. A stated total ODA
    entry the part's default serves is neither reported nor warned."""
    facts = _dac2a_facts(_ALL_YEARS)
    identity = _dac2a_identity("Net", donor=None, destination=None)
    measure_basis = AxisRecord(
        axis="measure_basis", rule=BASIS_RULE, active="measure_basis:net", provenance="default"
    )

    decision = decide_scope(
        identity_spec_id(identity),
        identity,
        selection=ScopeState(entries=entries, records={"measure_basis": measure_basis}),
        facts=facts,
    )

    dropped = [] if decision.scope is None else decision.scope.dropped_entries
    assert [(d.entry, d.cause) for d in dropped] == (
        [(entries[0], "provider_not_offered")] if warned else []
    )
    assert [w.params for w in _answer_warnings(decision)] == (
        [
            {
                "axis": "provider",
                "stated": "provider:multilateral",
                "cause": "provider_not_offered",
            }
        ]
        if warned
        else []
    )


@pytest.mark.parametrize(
    ("identity", "kept"),
    [
        pytest.param(
            _dac2a_identity("Net", donor=_DAC_MULTILATERALS, destination=_KEN),
            False,
            id="dac2a-to-a-country",
        ),
        pytest.param(
            _dac2a_identity("Net", donor=_DAC_MULTILATERALS, destination="DACAfrica"),
            True,
            id="dac2a-to-a-region-total",
        ),
        pytest.param(_dac1_identity(_DAC1_TOTAL_ODA, (_DAC_MULTILATERALS,)), True, id="dac1-total"),
    ],
)
def test_multilateral_words_leave_only_a_part_reading_the_declared_party_rows(
    identity: BaseIdentity, kept: bool
):
    """DAC2a declares that "multilateral" names `DACMultilaterals` on its amounts to a
    country. Stated "multilateral ODA" leaves a part binding that party only where it reads
    those rows: DAC2a's flows from the multilaterals to Kenya serve the words as the party,
    while their flows to Africa's total and DAC1's grant-equivalent total of the
    multilaterals do not, so the entry stays for the scope to report."""
    entry = explicit("provider:multilateral")
    state = ScopeState(entries=(entry,))

    left = without_unoffered_multilateral(identity, state, _dac2a_facts(_ALL_YEARS))

    assert (left is state) is kept
    assert left.entries == ((entry,) if kept else ())


def test_multilateral_words_stay_on_a_table_that_declares_no_party_for_them():
    """DAC2a declares "multilateral" for its amounts to a country, so a part of another
    table measuring `amount` and binding `DACMultilaterals` to Kenya keeps the stated entry
    for the scope to report, as the table the part reads declares no such party."""
    document = _dac1_identity(_DAC1_TOTAL_ODA, (_DAC_MULTILATERALS,)).model_dump(
        mode="json", exclude_none=True
    )
    document["shape"]["measured_property"] = "amount"
    document["entities"]["destination"] = [_KEN]
    identity = BaseIdentity.model_validate(document)
    entry = explicit("provider:multilateral")
    state = ScopeState(entries=(entry,))

    left = without_unoffered_multilateral(identity, state, _dac2a_facts(_ALL_YEARS))

    assert left is state


@pytest.mark.parametrize(
    ("destination", "excluded", "rows", "warned"),
    [
        pytest.param(
            None,
            frozenset(),
            ["provider_not_offered"],
            [("bilateral_reading_unavailable", {"why": "destination_unclassified"})],
            id="withheld",
        ),
        pytest.param(
            _KEN,
            frozenset({_DAC2A}),
            ["source_excluded"],
            [
                (
                    "stated_choice_not_applied",
                    {
                        "axis": "provider",
                        "stated": "provider:bilateral",
                        "cause": "source_excluded",
                    },
                )
            ],
            id="source-excluded",
        ),
    ],
)
def test_a_stated_bilateral_scope_the_default_cannot_serve_states_why_once(
    destination: str | None,
    excluded: frozenset[str],
    rows: list[str],
    warned: list[tuple[str, dict[str, str]]],
):
    """DAC2a ODA from every donor has no provider axis. Where its bilateral default is
    withheld, here for a destination on no side, the scope reports a stated "bilateral"
    entry with the reason its bilateral option states (`provider_not_offered`, why
    `destination_unclassified`), and the `bilateral_reading_unavailable` warning alone says
    why, so it raises no second warning. Where the part's source mentions exclude the
    table the default reads ("bilateral ODA to Kenya" leaving DAC2a out), the default is not
    withheld, and the entry is reported and warned as `source_excluded`."""
    base = _dac2a_facts(_ALL_YEARS, destinations=(_KEN, _UNCLASSIFIED))
    facts = dataclasses.replace(base, part=PartFacts(excluded=excluded))
    identity = _dac2a_identity("Net", donor=None, destination=destination)
    measure_basis = AxisRecord(
        axis="measure_basis", rule=BASIS_RULE, active="measure_basis:net", provenance="default"
    )

    decision = decide_scope(
        identity_spec_id(identity),
        identity,
        selection=ScopeState(
            entries=(explicit("provider:bilateral"),), records={"measure_basis": measure_basis}
        ),
        facts=facts,
    )

    dropped = [] if decision.scope is None else decision.scope.dropped_entries
    assert [d.cause for d in dropped] == rows
    assert [(w.code, w.params) for w in _answer_warnings(decision)] == warned


@pytest.mark.parametrize("netting", ["Gross", "Net"])
def test_a_dac2a_total_to_an_agency_offers_no_bilateral_reading_and_says_why(netting: str):
    """DAC2a ODA to the European Commission is the donor's core contribution to it: the
    part holds total ODA, and the bilateral and inclusive scopes are unavailable under a
    code naming the agency, so a stated bilateral scope settles on total ODA."""
    facts = _dac2a_facts(_ALL_YEARS, destinations=(_EC,))
    identity = _dac2a_identity(netting, destination=_EC)

    table = provider_rule(identity, None, facts)
    record = settle_provider(
        identity, ScopeState(entries=(explicit("provider:bilateral"),), total=True), facts
    )

    assert table is not None and record is not None
    assert table.held == "provider:contributions"
    assert record.active == "provider:contributions"
    for option_id in ("provider:bilateral", "provider:inclusive"):
        option = table.option(option_id)
        assert option is not None
        assert (
            option.availability.status,
            option.availability.code,
            option.availability.detail,
        ) == ("unavailable", "multilateral_destination", {"destination": _EC})


def test_a_dac2a_total_to_all_recipients_reads_developing_countries_when_cut():
    """DAC2a ODA to all recipients holds total ODA. Its bilateral and inclusive scopes read
    the DAC's total of developing countries in its place, the bilateral side of all
    recipients, as their labels say, and a switch back reads all recipients again."""
    facts = _dac2a_facts(_ALL_YEARS, destinations=(_ALL_RECIPIENTS, _DEVELOPING))
    identity = _dac2a_identity("Gross", destination=_ALL_RECIPIENTS)

    table = provider_rule(identity, None, facts)

    assert table is not None and table.held == "provider:contributions"
    for option_id, source, label in (
        ("provider:bilateral", _DAC2A_BILATERAL, _DAC2A_SPLIT.label),
        ("provider:inclusive", _DAC2A_INCLUSIVE, OPTION_LABELS.provider_inclusive),
    ):
        option = table.option(option_id)
        assert option is not None
        assert option.availability.status == "available"
        assert option.label == OPTION_LABELS.provider_rebound.format(
            label=label, rebound="developing countries", spanning="all recipients"
        )
        switched = build_part_scope(
            base=identity, entries=[switch(option_id)], records={}, facts=facts
        )
        assert isinstance(switched, PartScope)
        compiled = switched.compiled.identity
        assert (_provenance(compiled), compiled.entities["destination"]) == (source, [_DEVELOPING])
        back = build_part_scope(
            base=switched.base.identity,
            entries=[switch("provider:contributions")],
            records={},
            facts=facts,
        )
        assert isinstance(back, PartScope)
        assert back.compiled.spec_id == identity_spec_id(identity)


@pytest.mark.parametrize("destination", [None, _KEN])
def test_a_resubmitted_bare_dac2a_total_reads_as_total_oda(destination: str | None):
    """A stored DAC2a ODA identity binding no composite reads back as total ODA, the
    contributions scope, under its own spec_id, and offers the bilateral destinations and
    the inclusive scope as switches."""
    facts = _dac2a_facts(_ALL_YEARS)
    identity = _dac2a_identity("Net", destination=destination)

    built = build_part_scope(base=identity, entries=[], records={}, facts=facts)

    assert isinstance(built, PartScope)
    (choice,) = (c for c in built.choices if c.axis == "provider")
    assert (choice.active, choice.rule) == (
        "provider:contributions",
        "contribution_recipient_total",
    )
    assert built.compiled.spec_id == identity_spec_id(identity)
    bilateral = next(o for o in choice.options if o.option_id == "provider:bilateral")
    assert (bilateral.availability.status, bilateral.binding) == (
        "available",
        ProviderBinding(scope="bilateral", provenance=_DAC2A_BILATERAL),
    )


@pytest.mark.parametrize(
    ("destination", "recipient"),
    [
        pytest.param(_EC, "party", id="agency"),
        pytest.param("DACAllMultilateralRecipients", "total", id="total-of-agencies"),
        pytest.param("DACOtherUnitedNations", "residual", id="unnamed-agencies"),
    ],
)
def test_a_dac2a_answer_to_an_agency_says_its_figures_are_core_contributions(
    monkeypatch, destination: str, recipient: str
):
    """US aid to a multilateral recipient reads total ODA, and the answer says the figures are
    core contributions, worded by what the recipient is: an agency, the DAC's total over the
    agencies, or its line for the agencies it does not name."""
    patch_coverage(
        monkeypatch,
        [(dcid, "dac2a", _USA, destination, list(_ALL_YEARS)) for dcid in basis._DAC2A_MEMBERS],
        role_names=dict.fromkeys(basis._DAC2A_MEMBERS, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )

    part = _resubmitted_part(_dac2a_identity("Net", destination=destination), [])

    assert _source(part.spec) is None
    shown = get_index().parties[destination].label
    fact = DepartureFact(
        code="core_contribution_read", binding_ref="where:", shown=shown, recipient=recipient
    )
    assert [(d.code, d.shown, d.text) for d in part.departures] == [
        (
            "core_contribution_read",
            shown,
            departure_text(fact, family=None, shows_data=True),
        )
    ]


@pytest.mark.parametrize(
    ("destination", "recipient"),
    [
        pytest.param(_EC, "party", id="agency"),
        pytest.param("DACAllMultilateralRecipients", "total", id="total-of-agencies"),
    ],
)
def test_every_donor_s_dac2a_aid_to_an_agency_says_its_figures_are_core_contributions(
    monkeypatch, destination: str, recipient: str
):
    """DAC2a ODA from every donor to a multilateral recipient, as in "top donors to UNICEF",
    has no provider axis, since it names no donor, and still says its figures are core
    contributions: the departure reads the destination's side, not a provider option."""
    patch_coverage(
        monkeypatch,
        [(dcid, "dac2a", _USA, destination, list(_ALL_YEARS)) for dcid in basis._DAC2A_MEMBERS],
        role_names=dict.fromkeys(basis._DAC2A_MEMBERS, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )

    part = _resubmitted_part(_dac2a_identity("Net", donor=None, destination=destination), [])

    assert _source(part.spec) is None
    assert part.spec.resolved.scope_choices is None or not any(
        c.axis == "provider" for c in part.spec.resolved.scope_choices.choices
    )
    shown = get_index().parties[destination].label
    fact = DepartureFact(
        code="core_contribution_read", binding_ref="where:", shown=shown, recipient=recipient
    )
    assert [(d.code, d.shown, d.text) for d in part.departures] == [
        (
            "core_contribution_read",
            shown,
            departure_text(fact, family=None, shows_data=True),
        )
    ]


_SAU = "country/SAU"


@pytest.mark.parametrize(
    ("countries", "status", "active", "source"),
    [
        # Saudi Arabia reports its total ODA with no breakdown by recipient: its rows sit at
        # the DAC's totals alone, so its recipients cannot be ranked without the agencies.
        pytest.param((), "unavailable", "provider:contributions", None, id="no-breakdown"),
        pytest.param(
            (2015, 2016, 2017, 2018, 2019, 2020),
            "available",
            "provider:bilateral",
            _DAC2A_BILATERAL,
            id="breakdown-every-year",
        ),
    ],
)
def test_a_donor_with_no_breakdown_by_recipient_keeps_total_oda(
    countries: tuple[int, ...], status: str, active: str, source: str | None
):
    """A donor's top recipients read the bilateral destinations only in years where a
    country, region or unallocated line holds the donor's rows. A donor whose rows sit at the
    DAC's totals alone keeps total ODA, and the bilateral option is unavailable for want of
    coverage."""
    members = (*_DAC2A_ODA.values(), _DAC2A_IMPUTED)
    rows = [
        *(
            (dcid, "dac2a", _SAU, total, list(_ALL_YEARS))
            for dcid in _DAC2A_ODA.values()
            for total in (_DEVELOPING, _ALL_RECIPIENTS)
        ),
        *(
            (dcid, "dac2a", _SAU, _KEN, list(countries))
            for dcid in _DAC2A_ODA.values()
            if countries
        ),
    ]
    index = build_coverage_index(
        rows,
        role_names=dict.fromkeys(members, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )
    facts = ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=FakeCoverageService(index).snapshot()
    )
    identity = _dac2a_identity("Net", donor=_SAU, destination=None)

    scope = _fresh_scope(identity, facts)

    assert scope is not None
    assert _provenance(scope.compiled.identity) == source
    (choice,) = (c for c in scope.choices if c.axis == "provider")
    assert choice.active == active
    bilateral = next(o for o in choice.options if o.option_id == "provider:bilateral")
    assert bilateral.availability.status == status
    assert bilateral.availability.code == (None if status == "available" else "option_not_covered")


@pytest.mark.parametrize(
    ("country_years", "status", "year"),
    [
        # 2023 is held by the DAC's total of developing countries alone, which an open read of
        # the composite leaves out, so the composite's latest year is 2022.
        pytest.param(range(2015, 2023), "partial", 2022, id="totals-alone-newest"),
        pytest.param(range(2015, 2024), "available", 2023, id="country-newest"),
    ],
)
def test_the_latest_bilateral_reading_elects_the_year_its_composite_reads(
    country_years: range, status: str, year: int
):
    """The bilateral option of a part asking for the latest year elects its year over the
    rows the composite's population holds, as a `latest` read of the composite does
    (`provider.elect_latest_window`), so the two name one year. A year the DAC's totals
    alone hold is no year of the composite, so the option is partial over the year before."""
    members = (*_DAC2A_ODA.values(), _DAC2A_IMPUTED)
    rows = [
        *(
            (dcid, "dac2a", _USA, _DEVELOPING, list(range(2015, 2024)))
            for dcid in _DAC2A_ODA.values()
        ),
        *((dcid, "dac2a", _USA, _KEN, list(country_years)) for dcid in _DAC2A_ODA.values()),
    ]
    index = build_coverage_index(
        rows,
        role_names=dict.fromkeys(members, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )
    facts = ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=FakeCoverageService(index).snapshot()
    )
    document = _dac2a_identity("Net", destination=None).model_dump(mode="json", exclude_none=True)
    identity = BaseIdentity.model_validate({**document, "requested_window": {"kind": "latest"}})
    composite = _pinned(identity, {"state": "value", "ref": _DAC2A_BILATERAL})

    table = provider_rule(identity, None, facts)
    elected = elect_latest_window(composite, facts).requested_window

    assert table is not None
    option = table.option("provider:bilateral")
    assert option is not None
    assert elected == IdentityWindowRange(start_year=year, end_year=year)
    assert option.availability.status == status
    assert option.binding == ProviderBinding(
        scope="bilateral", provenance=_DAC2A_BILATERAL, window=(year, year)
    )
    # On `/v2` the pick keeps the latest year, which each build elects.
    for version, window in (("spec1", elected), (2, IdentityWindowLatest())):
        with admitting(version):
            picked = elect_latest_window(
                apply_binding(identity, option.binding, [], identity_version=version),
                dataclasses.replace(facts, identity_version=version),
            )
        assert picked.requested_window == window


_UNCLASSIFIED = "DACRecipientOnNoSide"
"""A DAC2a destination the code index holds no row for, so no side holds it."""


def test_a_dac2a_total_naming_a_destination_on_no_side_keeps_total_oda():
    """A donor's DAC2a rows at a destination `destination_side` cannot place leave the bilateral
    population unavailable (`dfo_data_tools.indexes.code_index.model.composites.population_check`): its members would
    leave the destination out without a word, and the mint refuses the composite. A fresh
    part keeps total ODA, and its bilateral option is not offered for that reason."""
    facts = _dac2a_facts(_ALL_YEARS, destinations=(_KEN, _UNCLASSIFIED))
    identity = _dac2a_identity("Net", destination=None)

    scope = _fresh_scope(identity, facts)

    assert scope is not None
    assert _provenance(scope.compiled.identity) is None
    (choice,) = (c for c in scope.choices if c.axis == "provider")
    assert choice.active == "provider:contributions"
    bilateral = next(o for o in choice.options if o.option_id == "provider:bilateral")
    assert (
        bilateral.availability.status,
        bilateral.availability.code,
        bilateral.availability.detail,
    ) == ("unavailable", "provider_not_offered", {"why": "destination_unclassified"})


# The shape of France's 2023 DAC2a answer: total ODA at two countries and an unallocated line
# (bilateral), at an agency and the DAC's unnamed multilateral recipient (multilateral), and
# at the DAC's totals of all recipients and of all multilateral recipients.
_FRANCE_SHAPED_DESTINATIONS = (
    _SEN,
    _KEN,
    "DACAfricaUnallocated",
    _EC,
    "DACOtherMultilateralRecipient",
    _ALL_RECIPIENTS,
    "DACAllMultilateralRecipients",
)


@pytest.mark.parametrize(
    ("source", "recipients", "words", "rows", "series"),
    [
        # Total ODA counts every destination but the two totals. The sentence names the
        # parties apart from the unallocated amounts.
        pytest.param(
            None, 5, "to 3 recipients and 2 unallocated amounts", 42, 7, id="contributions"
        ),
        # The bilateral destinations alone: the two countries and the unallocated line.
        pytest.param(
            _DAC2A_BILATERAL,
            3,
            "to 2 recipients and 1 unallocated amount",
            18,
            3,
            id="bilateral",
        ),
    ],
)
def test_a_dac2a_bilateral_answer_counts_the_recipients_its_file_holds(
    monkeypatch, source: str | None, recipients: int, words: str, rows: int, series: int
):
    """An open-destination DAC2a answer read to its bilateral destinations counts, in its
    sentence, its destination fact and its download estimate, the recipients and rows the
    mint keeps, leaving out the agencies and totals that total ODA still counts."""
    patch_coverage(
        monkeypatch,
        [
            (dcid, "dac2a", _USA, destination, list(range(2015, 2021)))
            for dcid in basis._DAC2A_MEMBERS
            for destination in _FRANCE_SHAPED_DESTINATIONS
        ],
        role_names=dict.fromkeys(basis._DAC2A_MEMBERS, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )
    identity = _dac2a_identity("Net", destination=None)
    if source is not None:
        document = identity.model_dump(mode="json", exclude_none=True)
        document["facets"] = {"provenance": {"state": "value", "ref": source}}
        identity = BaseIdentity.model_validate(document)

    # The deployed catalogue lists DAC2a as "OECD DAC2A"; a sentence names its declared label.
    with bound_catalogue(listing({_DAC2A: "OECD DAC2A"})):
        spec = _resubmitted(identity, [])
    resolved = spec.resolved

    assert _source(spec) == source
    assert [(f.role, f.member_count) for f in resolved.role_axis_facts or ()] == [
        ("destination", recipients)
    ]
    assert words in (resolved.rendered_sentence or "")
    assert resolved.download is not None
    assert (resolved.download.rows, resolved.download.series) == (rows, series)
    # The bilateral reading cites DAC2a as total ODA does, by its declared label.
    assert (resolved.rendered_sentence or "").endswith("OECD DAC2a.")


def test_each_table_names_its_provider_options_by_what_they_count():
    """The CRS and DAC1 name the bilateral and contributions scopes in their general words.
    DAC2a's bilateral option names the destinations it keeps and the core contributions it
    leaves out, and its own total reads as total ODA, since it counts every destination."""
    crs = provider_rule(_bilateral_identity(), None, _facts())
    dac1 = provider_rule(
        _dac1_identity(_DAC1_TOTAL_ODA, (_USA,)), None, _dac1_facts(*_DAC1_MEMBERS_BY_CODE)
    )
    dac2a = provider_rule(_dac2a_identity("Net", destination=None), None, _dac2a_facts(_ALL_YEARS))

    def labels(table: AxisTable | None) -> dict[str, str]:
        assert table is not None
        return {option.option_id: option.label for option in table.options}

    general = {
        "provider:bilateral": OPTION_LABELS.provider_bilateral,
        "provider:contributions": OPTION_LABELS.provider_contributions,
    }
    assert labels(crs)["provider:bilateral"] == general["provider:bilateral"]
    assert {k: v for k, v in labels(dac1).items() if k in general} == general
    assert {k: v for k, v in labels(dac2a).items() if k in general} == {
        "provider:bilateral": _DAC2A_SPLIT.label,
        "provider:contributions": _DAC2A_SPLIT.total_label,
    }
    assert _DAC2A_SPLIT.label != OPTION_LABELS.provider_bilateral


@pytest.mark.parametrize(
    ("destination", "held", "status"),
    [
        # Over Kenya alone total ODA holds no core contribution: it reads the bilateral
        # figures, so a composite reading offers no switch to it.
        pytest.param(_KEN, _DAC2A_BILATERAL, "unavailable", id="country-bilateral"),
        pytest.param(_KEN, _DAC2A_INCLUSIVE, "unavailable", id="country-inclusive"),
        # An open destination still holds the agencies' rows.
        pytest.param(None, _DAC2A_BILATERAL, "available", id="open"),
        pytest.param(None, _DAC2A_INCLUSIVE, "available", id="open-inclusive"),
        # A bare total holds the option itself.
        pytest.param(_KEN, None, "available", id="country-total-held"),
    ],
)
def test_a_dac2a_composite_over_bilateral_destinations_offers_no_total_oda(
    destination: str | None, held: str | None, status: str
):
    """The total ODA switch from a DAC2a composite is not offered where every destination the
    part names is on the bilateral side, since its figures equal the bilateral ones; a part
    holding total ODA keeps it, and an open destination offers it."""
    facts = _dac2a_facts(_ALL_YEARS)
    identity = _dac2a_identity("Net", destination=destination)
    if held is not None:
        identity = _pinned(identity, {"state": "value", "ref": held})

    table = provider_rule(identity, None, facts)

    assert table is not None
    option = table.option("provider:contributions")
    assert option is not None
    assert option.availability.status == status
    if status == "unavailable":
        assert (option.availability.code, option.availability.detail) == (
            "provider_not_offered",
            {"why": "destination_bilateral"},
        )


def test_a_dac2a_total_naming_a_destination_on_no_side_offers_neither_cut_reading():
    """The inclusive composite's bilateral line is cut as the bilateral composite is, so a
    destination on no side withholds both readings for the same reason."""
    facts = _dac2a_facts(_ALL_YEARS, destinations=(_KEN, _UNCLASSIFIED))

    table = provider_rule(_dac2a_identity("Gross", destination=None), None, facts)

    assert table is not None
    for option_id in ("provider:bilateral", "provider:inclusive"):
        option = table.option(option_id)
        assert option is not None
        assert (
            option.availability.status,
            option.availability.code,
            option.availability.detail,
        ) == ("unavailable", "provider_not_offered", {"why": "destination_unclassified"})


def test_a_bilateral_composite_that_refuses_its_part_is_not_offered_for_that_reason(
    monkeypatch: pytest.MonkeyPatch,
):
    """A bilateral composite whose components cannot serve what the part binds is not
    offered, naming the slot at fault, as the inclusive option names it; it does not read as
    a composite serving no year (`option_not_covered`). A stated bilateral scope warns with
    that reason, whose words name the slot and not the imputed multilateral line."""
    served_components = provider_options.served_components

    def refusing(document, *, facts):
        pin = document.get("facets", {}).get("provenance", {})
        if pin.get("ref") == _DAC2A_BILATERAL:
            raise CompositeNotServable("refused", ref=_DAC2A_BILATERAL, pointer="/slots/0")
        return served_components(document, facts=facts)

    monkeypatch.setattr(provider_options, "served_components", refusing)
    identity = _dac2a_identity("Net", destination=None)

    table = provider_rule(identity, None, _dac2a_facts(_ALL_YEARS))

    assert table is not None
    option = table.option("provider:bilateral")
    assert option is not None
    assert (
        option.availability.status,
        option.availability.code,
        option.availability.detail,
    ) == (
        "unavailable",
        "provider_not_offered",
        {"why": "slot_not_served", "slot": "dac2aAidType"},
    )
    decision = decide_scope(
        "spec_refused",
        identity,
        selection=ScopeState(entries=(explicit("provider:bilateral"),)),
        facts=_dac2a_facts(_ALL_YEARS),
    )
    (warning,) = (w for w in _answer_warnings(decision) if w.code == "stated_choice_not_applied")
    assert (warning.params["stated"], warning.params["why"]) == (
        "provider:bilateral",
        "slot_not_served",
    )
    assert "dac2aAidType" in warning.message
    assert "imputed" not in warning.message


@pytest.mark.parametrize("pointer", ["/entities/destination", "/facets/provenance", "/shape"])
@pytest.mark.parametrize("failing", ["bilateral", "inclusive"])
def test_a_composite_refusal_at_a_member_naming_no_slot_marks_only_its_option(
    monkeypatch: pytest.MonkeyPatch, failing: str, pointer: str
):
    """An option whose composite refuses the part at an entity, provenance or shape member is
    not offered (`composite_not_servable`, naming the pointer); the scope builds and the
    other option is read as before."""
    refused = _DAC2A_BILATERAL if failing == "bilateral" else _INCLUSIVE_SOURCE
    served_components, component_identities_ = (
        provider_options.served_components,
        component_identities,
    )

    def refuses(document) -> bool:
        return document.get("facets", {}).get("provenance", {}).get("ref") == refused

    def refusing_served(document, *, facts):
        if refuses(document):
            raise CompositeNotServable("refused", ref=refused, pointer=pointer)
        return served_components(document, facts=facts)

    def refusing_components(index, document):
        if refuses(document):
            raise CompositeNotServable("refused", ref=refused, pointer=pointer)
        return component_identities_(index, document)

    monkeypatch.setattr(provider_options, "served_components", refusing_served)
    monkeypatch.setattr(provider_options, "component_identities", refusing_components)
    if failing == "bilateral":
        identity, facts = _dac2a_identity("Net", destination=None), _dac2a_facts(_ALL_YEARS)
    else:
        identity, facts = _bilateral_identity(), _facts()

    table = provider_rule(identity, None, facts)

    assert table is not None
    option = table.option(f"provider:{failing}")
    assert option is not None
    assert (
        option.availability.status,
        option.availability.code,
        option.availability.detail,
    ) == (
        "unavailable",
        "provider_not_offered",
        {"why": "composite_not_servable", "pointer": pointer},
    )


def test_a_bilateral_option_with_no_registered_reason_is_withheld_as_scope_undecided(caplog):
    """`composite_not_servable` has no reason in the spec-kit registry: the warning states
    `scope_undecided` and logs the state instead of raising."""
    availability = provider_options.unavailable(
        "provider_not_offered", {"why": "composite_not_servable", "pointer": "/shape"}
    )

    withheld = provider.withheld(availability)

    assert withheld.params == {"why": "scope_undecided"}
    assert "/shape" in caplog.text


def test_a_fresh_dac2a_scope_reads_its_bilateral_option_once(monkeypatch: pytest.MonkeyPatch):
    """The default and the provider table of one fresh part read the same bilateral option
    and destination rule, once per scope build."""
    reads: list[str] = []
    read_option, read_rule = (
        provider_options.read_bilateral_option,
        provider_options.read_destination_rule,
    )

    def counted_option(*args):
        reads.append("option")
        return read_option(*args)

    def counted_rule(*args):
        reads.append("rule")
        return read_rule(*args)

    monkeypatch.setattr(provider_options, "read_bilateral_option", counted_option)
    monkeypatch.setattr(provider_options, "read_destination_rule", counted_rule)

    scope = _fresh_scope(_dac2a_identity("Net", destination=None), _dac2a_facts(_ALL_YEARS))

    assert scope is not None
    assert sorted(reads) == ["option", "rule"]


def test_a_dac2a_answer_whose_provenance_set_names_a_composite_states_no_core_contribution(
    monkeypatch,
):
    """A definition naming a composite in a provenance set cannot be read as a published
    total (`dfo_data_tools.indexes.code_index.model.composites.composite_ref` refuses it), so the core-contribution
    departure reads none rather than raising while the answer's departures are stated."""
    patch_coverage(
        monkeypatch,
        [(dcid, "dac2a", _USA, _EC, list(_ALL_YEARS)) for dcid in basis._DAC2A_MEMBERS],
        role_names=dict.fromkeys(basis._DAC2A_MEMBERS, _FLOW),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD")},
    )
    spec = _resubmitted_part(_dac2a_identity("Net", destination=_EC), []).spec
    pinned = spec.definition.identity.model_copy(
        update={"facets": {"provenance": IdentityBindingSet(refs=[_DAC2A, _DAC2A_BILATERAL])}}
    )
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"identity": pinned})}
    )

    assert departures.core_contribution_facts(spec) == []


def test_every_composite_table_member_fits_an_echoed_exclusion_list():
    """A part excluding every source echoes each member of every composite's component
    tables (`composite.composite_exclusions`), which `ResubmitIdentityEntry.excluded_sources`
    must hold."""
    index = get_index()
    every = frozenset(
        member
        for ref in DECLARED_COMPOSITES
        if (declaration := index.composite(ref)) is not None
        for recipe in declaration.components
        for member in index.provenances_of(recipe.dataset)
    ) | frozenset(index.datasets)

    echoed = composite_exclusions(every, index)

    assert _IMPUTED in echoed
    assert len(echoed) <= MAX_EXCLUDED_SOURCES


def test_every_declared_dataset_fits_an_asked_exclusion_list():
    """A part excluding every source records every declared dataset
    (`asked.excluded_datasets_of`), which `PartAsked.excluded_datasets` must hold."""
    index = get_index()
    every = frozenset(m for dataset in index.datasets for m in index.provenances_of(dataset))

    recorded = excluded_datasets_of(every)

    assert recorded == sorted(index.datasets)
    assert len(recorded) <= MAX_EXCLUDED_DATASETS


def test_every_measure_axis_fits_an_asked_measure_list():
    """An identity holds one value on each measure axis of the code index at most, which
    `PartAsked.measure` must hold."""
    assert len(get_measure_index().axes) <= MAX_MEASURE_AXES
