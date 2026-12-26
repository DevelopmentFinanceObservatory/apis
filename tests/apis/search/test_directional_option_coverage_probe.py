"""Role-bearing slot options omit coverage because flat probes lose donor-recipient pairs,
while their facet options come from the coverage index's role pairs.

Subject-place queries retain coverage."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.reading.words.dates import DateRequest
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV_GRANT = "TESTFIXTURE/A2a/Flow_Grant"
_SV_LOAN = "TESTFIXTURE/A2a/Flow_Loan"
_KEN = "country/KEN"
_NOR = "country/NOR"
_USA = "country/USA"
_ROLE_NAMES = RoleNames(donor="creditor", recipient="debtor")
_SOURCE = "dc/base/TestSource"


def _coverage(monkeypatch):
    """Mirrors the SDMX fixture's Norway- and USA-donor rows at Kenya and their provenance."""
    rows = [
        (sv, facet_id, donor, _KEN, [2020])
        for sv in (_SV_GRANT, _SV_LOAN)
        for facet_id, donor in ((f"{sv}-nor", _NOR), (f"{sv}-usa", _USA))
    ]
    index = patch_coverage(
        monkeypatch,
        rows,
        role_names=dict.fromkeys((_SV_GRANT, _SV_LOAN), _ROLE_NAMES),
        facet_metadata={row[1]: FacetMetadata(provenance_id=_SOURCE) for row in rows},
    )
    return FakeCoverageService(index).snapshot()


def _facet(*, obs_count: int = 3, facet_id: str = "f1") -> Facet:
    return Facet(
        earliest_date="2015",
        latest_date="2020",
        obs_count=obs_count,
        dates=["2020"],
        values=[0.0],
        facet_id=facet_id,
        provenance_id="dc/base/TestSource",
    )


def _flow_arcs(*, modality: str) -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {"nodes": [{"dcid": "creditor"}, {"dcid": "debtor"}]},
        "constraintProperties": {"nodes": [{"dcid": "modality"}]},
        "modality": {"nodes": [{"dcid": modality}]},
    }


class _FixedBindLLM:
    """Leaves modality open so both members appear as slot options."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, bindings=[]), None


def test_directional_single_place_gets_no_slot_options_coverage(monkeypatch):
    """A recipient-only query leaves Grant and Loan coverage unset.

    Role-bearing shapes skip slot coverage probes. Facet options list the provenance of
    every creditor's rows at Kenya, the open axis."""
    role_query = "aid to Kenya"
    entities = ["Kenya"]
    resolve = {"Kenya": _KEN, "Norway": _NOR, "USA": _USA}
    graph = FakeGraph(
        nodes={
            **{dcid: {"label": name, "type": "Country"} for name, dcid in resolve.items()},
            _SV_GRANT: {"label": "Grant flow", "arcs": _flow_arcs(modality="Grant")},
            _SV_LOAN: {"label": "Loan flow", "arcs": _flow_arcs(modality="Loan")},
            "Grant": {"label": "Grant"},
            "Loan": {"label": "Loan"},
            "modality": {"label": "modality"},
        },
        detect={role_query: {"svs": [_SV_GRANT, _SV_LOAN], "cosine_scores": [0.9, 0.85]}},
        resolve=resolve,
        obs={
            f"{_SV_GRANT}|{_KEN}": [
                {
                    "earliestDate": "2015",
                    "latestDate": "2020",
                    "obsCount": 4,
                    "provenanceId": "dc/base/TestSource",
                }
            ],
            f"{_SV_LOAN}|{_KEN}": [
                {
                    "earliestDate": "2015",
                    "latestDate": "2020",
                    "obsCount": 2,
                    "provenanceId": "dc/base/TestSource",
                }
            ],
        },
    )
    sdmx = FakeSdmxClient(
        observations={
            _SV_GRANT: {
                (("creditor", _NOR), ("debtor", _KEN)): [_facet()],
                (("creditor", _USA), ("debtor", _KEN)): [_facet()],
            },
            _SV_LOAN: {
                (("creditor", _NOR), ("debtor", _KEN)): [_facet()],
                (("creditor", _USA), ("debtor", _KEN)): [_facet()],
            },
        }
    )
    materialise_graph = FakeGraphReader(
        facets={
            (_SV_GRANT, _KEN): [
                MaterialiseFacet(
                    facet_id="f1",
                    provenance_id="dc/base/TestSource",
                    measurement_method=None,
                    unit=None,
                    obs_count=4,
                    earliest_date="2015",
                    latest_date="2020",
                )
            ],
            (_SV_LOAN, _KEN): [
                MaterialiseFacet(
                    facet_id="f2",
                    provenance_id="dc/base/TestSource",
                    measurement_method=None,
                    unit=None,
                    obs_count=2,
                    earliest_date="2015",
                    latest_date="2020",
                )
            ],
        }
    )
    result = asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=entities,
            date_request=None,
            detect_query=role_query,
            role_query=role_query,
            entity_roles=door_roles_for_test_query(role_query, entities),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=sdmx,
            base_timing={},
            coverage=_coverage(monkeypatch),
            options=EngineOptions(
                include_option_coverage=True, materialise_graph=materialise_graph
            ),
        )
    )
    assert result.status == "definite", result
    spec = result.specs[0]
    modality_opts = next(
        so
        for so in spec.resolved.slot_options
        if so.key.property and so.key.property.ref == "modality"
    )
    assert all(o.coverage is None for o in modality_opts.options)
    assert [
        (fo.axis, [o.value.ref.ref for o in fo.options if o.value.ref is not None], fo.truncated)
        for fo in spec.resolved.facet_options
    ] == [("provenance", [_SOURCE], False)]


class _TwoReadingsLLM:
    """Rates the second shape beside the first and leaves modality open."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, bindings=[], also_plausible=[1]), None


def _part_and_total(measure: str) -> dict[str, dict]:
    """The nodes of a total of `measure` and its grant part."""
    part = {**_flow_arcs(modality="Grant"), "measuredProperty": {"nodes": [{"dcid": measure}]}}
    total = {p: arc for p, arc in part.items() if p not in ("constraintProperties", "modality")}
    return {
        f"TESTFIXTURE/{measure}/Total": {"label": f"{measure} total", "arcs": total},
        f"TESTFIXTURE/{measure}/Grant": {"label": f"{measure} grants", "arcs": part},
    }


def _aid_from_norway_to_kenya(monkeypatch, members, held, *, llm, date_request=None):
    """The first answer to aid from Norway to Kenya over `members`, each with rows for Kenya
    from the donor and in the years `held` gives it."""
    query = "aid from Norway to Kenya"
    names = {"Kenya": _KEN, "Norway": _NOR}
    graph = FakeGraph(
        nodes={
            **{dcid: {"label": name, "type": "Country"} for name, dcid in names.items()},
            **members,
            "Grant": {"label": "Grant"},
            "modality": {"label": "modality"},
        },
        detect={
            query: {
                "svs": list(members),
                "cosine_scores": [0.9 - 0.01 * at for at in range(len(members))],
            }
        },
        resolve=names,
    )
    index = patch_coverage(
        monkeypatch,
        [(sv, sv, donor, _KEN, list(years)) for sv, (donor, years) in held.items()],
        role_names=dict.fromkeys(members, _ROLE_NAMES),
        facet_metadata={sv: FacetMetadata(provenance_id=_SOURCE) for sv in members},
    )
    return asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=list(names),
            date_request=date_request,
            detect_query=query,
            role_query=query,
            entity_roles=door_roles_for_test_query(query, list(names)),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm,
            sdmx=FakeSdmxClient(
                observations={
                    sv: {(("creditor", donor), ("debtor", _KEN)): [_facet(facet_id=sv)]}
                    for sv, (donor, _years) in held.items()
                }
            ),
            base_timing={},
            coverage=FakeCoverageService(index).snapshot(),
            options=EngineOptions(
                include_option_coverage=True, materialise_graph=FakeGraphReader()
            ),
        )
    )


@pytest.mark.parametrize(
    ("measures", "llm", "status"),
    [
        pytest.param(["amount"], _FixedBindLLM(), "definite", id="one-answer"),
        pytest.param(["amount", "loanAmount"], _TwoReadingsLLM(), "candidates", id="two-readings"),
    ],
)
def test_an_answer_loses_a_menu_whose_every_option_has_no_data(monkeypatch, measures, llm, status):
    """Norway's aid to Kenya is served by the total alone. The members recalled with it hold
    a grant part, which only the USA reports, so the modality menu offers nothing and goes,
    though the grant variable is among the members the answer was elected from. Each reading
    of an ambiguous question loses it alike."""
    members = {sv: node for measure in measures for sv, node in _part_and_total(measure).items()}
    held = {sv: (_USA if sv.endswith("Grant") else _NOR, (2020,)) for sv in members}
    result = _aid_from_norway_to_kenya(monkeypatch, members, held, llm=llm)
    assert result.status == status, result
    assert len(result.specs) == len(measures)
    for spec in result.specs:
        assert spec.resolved.stat_vars.member_count == 1
        slots = [slot.key.property for slot in spec.resolved.slots]
        assert "modality" in {prop.ref for prop in slots if prop is not None}
        assert spec.resolved.slot_options == []


def test_a_first_answer_under_latest_keeps_a_part_that_ends_before_the_total(monkeypatch):
    """The total runs to 2021, so the answer serves 2021. The grant part ends in 2020, and a
    pick of it is a `latest` read of the part alone, which serves 2020."""
    members = _part_and_total("amount")
    total, grant = members
    held = {total: (_NOR, (2020, 2021)), grant: (_NOR, (2020,))}

    result = _aid_from_norway_to_kenya(
        monkeypatch,
        members,
        held,
        llm=_FixedBindLLM(),
        date_request=DateRequest(window=None, latest=True),
    )

    assert result.status == "definite", result
    [menu] = result.specs[0].resolved.slot_options
    assert [(o.value.ref.ref, o.served_rows) for o in menu.options] == [("Grant", 1)]
