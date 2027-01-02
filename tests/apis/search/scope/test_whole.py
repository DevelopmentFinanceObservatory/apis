"""A part's whole: its identity with the sector slot unbound and every other choice held. Parts
resolve over `test_basis`'s and `test_provider`'s fixture graphs, where a whole that left the CRS
would elect DAC1.
"""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.models.request import (
    WholeRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    Resolution,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    DerivedWhole,
    Entry,
    Option,
    OptionAvailability,
    PartScope,
    SlotBinding,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityWindowRange,
)
from dfo_apis.search.retrieval.units.departures import served_datasets
from dfo_apis.search.scope.build import build_part_scope, part_tables
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.tables import AxisTable
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from search.engine.withheld_options import Content, Picks
from search.engine.withheld_previews import NO_ROWS, Rows
from search.scope.whole import WholeRefusal, derive_whole
from tests.apis.search.scope import _axes as axes
from tests.apis.search.scope import test_basis as basis_fixture
from tests.apis.search.scope import test_provider as provider_fixture
from tests.apis.search.support._described import describe_request, edited_scope
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.support._picks import named_rows
from tests.fixtures import FakeGraph

_FRA = "country/FRA"
_HEALTH = ["CRSPurposeCode120", "CRSPurposeCode130"]


def _sector_whole(scope: PartScope) -> PartScope | Refusal | WholeRefusal:
    (sector,) = (c for c in scope.choices if c.axis == "sector")
    bindings = {o.binding.slot for o in sector.options if isinstance(o.binding, SlotBinding)}
    (slot,) = bindings
    document = scope.base.identity.model_dump(mode="json", exclude_none=True)
    for item in document["slots"]:
        if item["property"] == slot:
            item["binding"] = {"state": "unbound"}
    held = [
        Entry(
            axis=choice.axis,
            option_id=choice.active,
            provenance="explicit",
            concept=next((e.concept for e in scope.entries if e.axis == choice.axis), None),
            origin=ChoiceOrigin(choice_id=choice.id),
        )
        for choice in scope.choices
        if choice.axis != "sector"
    ]
    return edited_scope(BaseIdentity.model_validate(document), held)


def _describe_whole(whole: PartScope | Refusal | WholeRefusal, *, graph, llm) -> Spec:
    assert isinstance(whole, PartScope), whole
    response = offline_resolve(
        describe_request(whole.compiled.identity),
        graph=graph,
        llm=llm,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part.spec


def _scope(spec: Spec) -> PartScope:
    scope = spec.resolved.scope_choices
    assert scope is not None
    return scope


def _actives(spec: Spec) -> dict[str, str]:
    return {choice.axis: choice.active for choice in _scope(spec).choices}


def _without_sector(identity: BaseIdentity) -> dict:
    document = identity.model_dump(mode="json", exclude_none=True)
    for item in document["slots"]:
        if item["property"] == "crsPurpose":
            item["binding"] = {"state": "unbound"}
    return document


def _bilateral_whole(monkeypatch: pytest.MonkeyPatch) -> tuple[Spec, Spec]:
    basis_fixture._cover(monkeypatch, basis_fixture._DAC1_MEMBERS)
    part = basis_fixture._ask("health aid", time="2023", recipient=False)
    whole = _describe_whole(
        _sector_whole(_scope(part)),
        graph=basis_fixture._graph("aid in every sector", basis_fixture._ALL_MEMBERS),
        llm=basis_fixture._PickingLLM(),
    )
    return part, whole


def assert_the_part_is_withdrawn_under_each_id_it_has(
    part: Spec, whole: Spec, scope: PartScope
) -> None:
    assert scope.derived is not None
    dated = scope.derived.model_copy(update={"years": [(2015, 2023)]})
    resolved = whole.resolved.model_copy(
        update={"scope_choices": scope.model_copy(update={"derived": dated})}
    )
    whole = whole.model_copy(update={"resolved": resolved})

    def stated(*withdrawn: str, rows: Rows = NO_ROWS) -> DerivedWhole | None:
        return _scope(Picks().shown(whole, frozenset(withdrawn), rows)).derived

    assert stated("spec_" + "f" * 32) == dated
    names = Content.of(part).names()
    assert part.spec_id in names
    assert len(names) > 1
    for name in names:
        assert stated(name) == dated.model_copy(update={"years": None, "members": None})
    identity = part.definition.identity
    (provider, *_), (recipient, *_) = (
        identity.entities.get(role) or ["country/KEN"] for role in ("origin", "destination")
    )
    measure = identity.shape.measured_property
    for node, kept in ((provider, False), ("country/ZZZ", True)):
        rows = named_rows(node, recipient, measure=measure)
        assert (stated(rows=rows) == dated) == kept, node


def test_a_bilateral_crs_sector_parts_whole_is_the_crs_bilateral_total(monkeypatch):
    part, whole = _bilateral_whole(monkeypatch)

    purpose = next(s for s in part.definition.identity.slots if s.property == "crsPurpose")
    assert isinstance(purpose.binding, IdentityBindingSet) and purpose.binding.refs == _HEALTH
    assert _actives(part) == {
        "sector": "sector:120+130",
        "measure_basis": "measure_basis:gross",
        "provider": "provider:bilateral",
    }
    assert whole.definition.identity.model_dump(mode="json", exclude_none=True) == (
        _without_sector(part.definition.identity)
    )
    assert served_datasets(whole) == served_datasets(part) == {basis_fixture._CRS}
    assert _actives(whole) == {
        "measure_basis": "measure_basis:gross",
        "provider": "provider:bilateral",
    }
    scope = _scope(whole)
    assert whole.spec_id == scope.compiled.spec_id != part.spec_id


def test_a_whole_edited_with_its_own_entries_compiles_to_itself(monkeypatch):
    _, whole = _bilateral_whole(monkeypatch)
    scope = _scope(whole)

    again = edited_scope(scope.base.identity, scope.entries)

    assert isinstance(again, PartScope), again
    assert again.compiled.spec_id == whole.spec_id


def _inclusive_part(monkeypatch: pytest.MonkeyPatch) -> Spec:
    provider_fixture._cover(monkeypatch, provider_fixture._ALL_YEARS)
    return provider_fixture._ask(
        "total health aid from the United States to Kenya, 2015 to 2020", time="2015-2020"
    )


def _describe_inclusive_whole(scope: PartScope) -> Spec:
    return _describe_whole(
        _sector_whole(scope),
        graph=provider_fixture._graph("aid in every sector", provider_fixture._CRS_MEMBERS),
        llm=basis_fixture._PickingLLM(),
    )


def test_an_inclusive_parts_whole_is_the_inclusive_total_over_every_sector(monkeypatch):
    part = _inclusive_part(monkeypatch)
    assert _actives(part)["provider"] == "provider:inclusive"

    whole = _describe_inclusive_whole(_scope(part))

    assert whole.definition.identity.model_dump(mode="json", exclude_none=True) == (
        _without_sector(part.definition.identity)
    )
    assert provider_fixture._source(whole) == provider_fixture._INCLUSIVE_SOURCE
    assert _actives(whole) == {
        "measure_basis": "measure_basis:gross",
        "provider": "provider:inclusive",
    }
    assert [(c.role, c.provenance, c.periods) for c in _scope(whole).compiled.components] == [
        ("bilateral", provider_fixture._CRS, [(2015, 2020)]),
        ("imputed", provider_fixture._IMPUTED, [(2015, 2020)]),
    ]


def test_an_inclusive_whole_the_imputed_table_cannot_serve_refuses(monkeypatch):
    part = _inclusive_part(monkeypatch)
    rows, extra = provider_fixture._coverage_rows(provider_fixture._ALL_YEARS)
    imputed = set(provider_fixture._IMPUTED_MEMBERS)
    patch_coverage(
        monkeypatch,
        [
            (dcid, facet, _FRA if dcid in imputed else donor, recipient, years)
            for dcid, facet, donor, recipient, years in rows
        ],
        **extra,
    )

    refused = _sector_whole(_scope(part))

    assert isinstance(refused, Refusal)
    assert refused.code == "requested_option_unavailable"
    assert refused.entry == 1


def test_a_part_binding_no_sector_states_no_sector_choice(monkeypatch):
    basis_fixture._cover(monkeypatch, basis_fixture._DAC1_MEMBERS)

    part = basis_fixture._ask("aid", time="2019", recipient=False)

    assert served_datasets(part) == {basis_fixture._DAC1}
    assert "sector" not in _actives(part)


def _donor_whole(part: Spec) -> PartScope:
    scope = _scope(part)
    whole = edited_scope(scope.base.identity, scope.entries, whole=WholeRequest(axis="donor"))
    assert isinstance(whole, PartScope), whole
    return whole


def _over_window(scope: PartScope, start: int, end: int) -> PartScope:
    identity = scope.base.identity.model_copy(
        update={"requested_window": IdentityWindowRange(start_year=start, end_year=end)}
    )
    again = edited_scope(identity, scope.entries)
    assert isinstance(again, PartScope), again
    return again


def _open_roles(spec: Spec) -> set[str]:
    return {fact.role for fact in spec.resolved.role_axis_facts or ()}


def _bound(spec: Spec, role: str) -> list[str]:
    return [entity.ref for entity in spec.resolved.entities if entity.role == role]


def test_a_summed_donor_whole_states_its_open_donors_over_any_window(monkeypatch):
    basis_fixture._cover(monkeypatch, basis_fixture._DAC1_MEMBERS)
    part = basis_fixture._ask("health aid", time="2023", recipient=False)
    graph = basis_fixture._graph("aid", basis_fixture._ALL_MEMBERS)
    llm = basis_fixture._PickingLLM()

    scope = _donor_whole(part)
    windowed = _over_window(scope, 2015, 2018)
    whole = _describe_whole(scope, graph=graph, llm=llm)
    again = _describe_whole(windowed, graph=graph, llm=llm)

    derived = scope.derived
    assert derived is not None and derived.kind == "sum_of_members"
    assert windowed.derived is None
    assert_the_part_is_withdrawn_under_each_id_it_has(part, whole, scope)
    for answer in (whole, again):
        assert "origin" in _open_roles(answer)
        assert _bound(answer, "origin") == []


def test_a_published_donor_whole_binds_its_total_over_any_window(monkeypatch):
    donor_only = RoleNames(donor="financingProvider", recipient=None)
    patch_coverage(
        monkeypatch,
        [
            (dcid, "dac1", donor, ABSENT_ENTITY, basis_fixture._YEARS)
            for dcid in basis_fixture._DAC1_MEMBERS
            for donor in (basis_fixture._USA, provider_fixture._DAC_COUNTRIES)
        ],
        role_names=dict.fromkeys(basis_fixture._DAC1_MEMBERS, donor_only),
        facet_metadata={"dac1": FacetMetadata(provenance_id=basis_fixture._DAC1, unit="USD")},
    )
    row = basis_fixture._CELLS["donor-only-2019"]
    part = basis_fixture._ask(row.variable, time=row.time, recipient=row.recipient)
    graph = FakeGraph(
        nodes={
            basis_fixture._USA: {"label": "United States", "type": "Country"},
            provider_fixture._DAC_COUNTRIES: {"label": "DAC countries", "type": "Place"},
            **{dcid: basis_fixture._member_node(dcid) for dcid in basis_fixture._ALL_MEMBERS},
        },
        detect={
            row.variable: {
                "svs": list(basis_fixture._ALL_MEMBERS),
                "cosine_scores": [0.9] * len(basis_fixture._ALL_MEMBERS),
            }
        },
        resolve={"United States": basis_fixture._USA},
    )
    llm = basis_fixture._PickingLLM()

    scope = _donor_whole(part)
    windowed = _over_window(scope, 2015, 2018)
    whole = _describe_whole(scope, graph=graph, llm=llm)
    again = _describe_whole(windowed, graph=graph, llm=llm)

    derived = scope.derived
    assert derived is not None and derived.kind == "published_total"
    assert windowed.derived is None
    assert_the_part_is_withdrawn_under_each_id_it_has(part, whole, scope)
    for answer in (whole, again):
        assert _bound(answer, "origin") == [provider_fixture._DAC_COUNTRIES]
        assert "origin" not in _open_roles(answer)


_FLOW = "flowCode"


def _sector_off_default(base: BaseIdentity, record, facts) -> AxisTable:
    table = next(t for t in axes.tables() if t.axis == "sector")
    (codes,) = (s.binding for s in base.slots if s.property == "crsPurpose")
    held = axes.SECTOR_SET if isinstance(codes, IdentityBindingSet) else axes.SECTOR_ONE
    return dataclasses.replace(
        table, preference=(axes.SECTOR_ONE, axes.SECTOR_SET), held=held, rules={held: "test"}
    )


def _flows(base: BaseIdentity, record, facts) -> AxisTable:
    (flow,) = (s.binding.ref for s in base.slots if s.property == _FLOW)
    options = {"provider:bilateral": "Bilateral", "provider:contributions": "Total"}
    held = next(option_id for option_id, code in options.items() if code == flow)
    return AxisTable(
        axis="provider",
        options=tuple(
            Option(
                option_id=option_id,
                label=option_id,
                binding=SlotBinding(slot=_FLOW, state="value", refs=[code]),
                availability=OptionAvailability(status="available"),
            )
            for option_id, code in options.items()
        ),
        preference=tuple(options),
        held=held,
        rules={held: "test"},
        published=True,
        whole="provider:contributions",
    )


def test_the_whole_of_a_stored_base_held_off_its_defaults_keeps_its_held_options():
    rules = {"sector": _sector_off_default, "provider": _flows}
    base = axes.BASE.model_copy(
        update={
            "slots": [
                *axes.BASE.slots,
                {"property": _FLOW, "binding": {"state": "value", "ref": "Bilateral"}},
            ]
        }
    )
    base = BaseIdentity.model_validate(base.model_dump(mode="json", exclude_none=True))
    facts = provider_fixture._facts()
    prepared = part_tables(base=base, records={}, facts=facts, rules=rules)
    part = build_part_scope(
        base=base,
        entries=(),
        records={},
        facts=facts,
        rules=rules,
        conflicts=(),
        held=prepared.held,
        prepared=prepared,
    )
    assert isinstance(part, PartScope)
    assert {c.axis: c.active for c in part.choices}["sector"] == axes.SECTOR_SET

    whole = derive_whole(
        part,
        WholeRequest(axis="provider"),
        records={},
        facts=facts,
        rules=rules,
        conflicts=(),
        held=prepared.held,
    )

    assert isinstance(whole, PartScope), whole
    slots = {s.property: s.binding for s in whole.compiled.identity.slots}
    assert slots["crsPurpose"] == IdentityBindingSet(refs=_HEALTH)
    assert slots[_FLOW].ref == "Total"
