from __future__ import annotations

import asyncio
import dataclasses
import sys

import pytest

from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.spec.coverage import CoverageBreadth
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.statvar import DateRange
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.plan import render_sentence
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.platform.vocabulary.roles import axis_for_role
from search.engine.conjoin import assemble_region
from search.engine.region import materialise_step as materialise_step_module
from search.engine.region import observations as _observations_pkg  # noqa: F401
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import every_member_phrases
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import (
    CoverageRow,
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    door_roles_for_test_query,
    make_request,
    offline_resolve,
    walk_options,
)
from tests.apis.search.support._reading import entity, target
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


SV_DCID = "TESTFIXTURE/RoleScopePipelineE2E/Flow"
_ORIGIN_ONLY_SV_DCID = "TESTFIXTURE/RoleScopePipelineE2E/OriginOnlyFlow"
_KEN = "country/KEN"
_NOR = "country/NOR"
_FRA = "country/FRA"
_DEU = "country/DEU"
_CAN = "country/CAN"
_JPN = "country/JPN"
_UGA = "country/UGA"


def facet(*, obs_count: int = 3, facet_id: str = "f1", latest_date: str = "2020") -> Facet:
    return Facet(
        earliest_date="2015",
        latest_date=latest_date,
        obs_count=obs_count,
        dates=[latest_date],
        values=[0.0],
        facet_id=facet_id,
    )


def declaring_arcs(*, observation_properties: list[str]) -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {"nodes": [{"dcid": p} for p in observation_properties]},
    }


UNBOUND_DONOR = "TESTFIXTURE/RoleScopePipelineE2E/UnboundDonor"
_UNBOUND_RECIPIENT = "TESTFIXTURE/RoleScopePipelineE2E/UnboundRecipient"


def coverage_seed_for(
    role_name: str,
    members: list[str],
    svs: list[str],
    *,
    filters: dict[str, list[str]] | None = None,
    time_period: list[str] | None = None,
    facet_id: str = "f1",
) -> tuple[list[CoverageRow], dict[str, RoleNames]]:
    """Unbound axes use a placeholder dcid; years default to 2020."""
    discover_axis = axis_for_role(role_name)
    assert discover_axis is not None, f"{role_name!r} has no flow axis"
    opposite_role_name, opposite_dcids = next(iter(filters.items())) if filters else (None, None)
    opposite_dcids = opposite_dcids or [
        UNBOUND_DONOR if discover_axis == "destination" else _UNBOUND_RECIPIENT
    ]
    years = [int(y) for y in time_period] if time_period else [2020]
    rows: list[CoverageRow] = [
        (sv, facet_id, *((opp, member) if discover_axis == "destination" else (member, opp)), years)
        for sv in svs
        for member in members
        for opp in opposite_dcids
    ]
    role_names = {
        sv: (
            RoleNames(donor=opposite_role_name or "creditor", recipient=role_name)
            if discover_axis == "destination"
            else RoleNames(donor=role_name, recipient=opposite_role_name or "debtor")
        )
        for sv in svs
    }
    return rows, role_names


class FixedBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


def graph_for(
    *,
    sv_dcid: str,
    sv_arcs: dict,
    resolve: dict[str, str],
    role_query: str,
    sv_score: float,
    provenance_labels: dict[str, str] | None = None,
    place_graph_labels: dict[str, str] | None = None,
) -> FakeGraph:
    return FakeGraph(
        nodes={
            **{
                dcid: {
                    "label": (place_graph_labels or {}).get(dcid, name),
                    "type": "Country",
                }
                for name, dcid in resolve.items()
            },
            sv_dcid: {"label": "Test flow", "arcs": sv_arcs},
            **{dcid: {"label": label} for dcid, label in (provenance_labels or {}).items()},
        },
        detect={role_query: {"svs": [sv_dcid], "cosine_scores": [sv_score]}},
        resolve=resolve,
        obs={},
    )


def run(
    *,
    entities: list[str],
    sv_dcid: str,
    sv_arcs: dict,
    resolve: dict[str, str],
    sv_score: float,
    role_query: str,
    sdmx: FakeSdmxClient,
    variable: str = "aid",
    date_request: DateRequest | None = None,
    include_observations: bool = False,
    unit_text: str | None = None,
    provenance_labels: dict[str, str] | None = None,
    place_graph_labels: dict[str, str] | None = None,
    monkeypatch: pytest.MonkeyPatch | None = None,
    coverage_rows: list[CoverageRow] | None = None,
    coverage_role_names: dict[str, RoleNames] | None = None,
    coverage_facet_metadata: dict[str, FacetMetadata] | None = None,
    dropped_qualifier_phrases: list[str] | None = None,
):
    coverage_snapshot = empty_coverage_snapshot()
    if coverage_rows is not None:
        assert monkeypatch is not None, "coverage_rows needs monkeypatch to seed it"
        _coverage_index = patch_coverage(
            monkeypatch,
            coverage_rows,
            role_names=coverage_role_names or {},
            facet_metadata=coverage_facet_metadata,
        )
        coverage_snapshot = FakeCoverageService(_coverage_index).snapshot()
    graph = graph_for(
        sv_dcid=sv_dcid,
        sv_arcs=sv_arcs,
        resolve=resolve,
        role_query=role_query,
        sv_score=sv_score,
        provenance_labels=provenance_labels,
        place_graph_labels=place_graph_labels,
    )
    return asyncio.run(
        resolve_variable(
            variable,
            identity_version="spec1",
            entities=entities,
            date_request=date_request,
            detect_query=role_query,
            role_query=role_query,
            entity_roles=door_roles_for_test_query(role_query, entities),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=FixedBindLLM(),
            sdmx=sdmx,
            base_timing={},
            unit_text=unit_text,
            dropped_qualifier_phrases=dropped_qualifier_phrases,
            coverage=coverage_snapshot,
            options=EngineOptions(include_observations=include_observations),
        )
    )


def test_no_entity_named_discovers_the_recipient_scope(monkeypatch):
    rows, role_names = coverage_seed_for("debtor", [_KEN, _NOR], [SV_DCID])
    observations = {
        SV_DCID: {
            (("debtor", _KEN),): [facet()],
            (("debtor", _NOR),): [facet()],
        }
    }
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Kenya": _KEN, "Norway": _NOR},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=sdmx,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert spec.resolved.scope is not None
    assert spec.resolved.scope.axis == "destination"
    assert sorted(m.ref for m in spec.resolved.scope.members) == [_KEN, _NOR]
    assert spec.resolved.entities == []
    assert spec.definition.identity.entities == {}
    assert isinstance(spec.resolved.coverage, CoverageBreadth)
    dims = {d.label: d.count for d in spec.resolved.coverage.dimensions}
    assert dims["recipients"] == 2
    # The unbound origin also gets a default warning (#577).
    role_scope_warnings = [w for w in result.warnings if w.code == "role_scope_defaulted"]
    assert len(role_scope_warnings) == 2
    messages = {w.message for w in role_scope_warnings}
    assert "No debtor was named, so the answer covers both debtors with data." in messages
    assert "No creditor was named, so the answer covers every creditor with data." in (messages)
    assert spec.resolved.members[0].data_date_range == DateRange(start="2020", end="2020")


def test_origin_bound_and_recipient_open_discovers_the_recipient_scope(monkeypatch):
    filters = {"creditor": [_FRA]}
    rows, role_names = coverage_seed_for("debtor", [_KEN], [SV_DCID], filters=filters)
    observations = {SV_DCID: {(("creditor", _FRA), ("debtor", _KEN)): [facet()]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = run(
        entities=["France"],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"France": _FRA},
        sv_score=0.9,
        role_query="aid from France",
        sdmx=sdmx,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert [e.ref for e in spec.resolved.entities] == [_FRA]
    assert spec.definition.identity.entities.get("origin") == [_FRA]
    assert spec.resolved.scope is not None
    assert spec.resolved.scope.axis == "destination"
    assert [m.ref for m in spec.resolved.scope.members] == [_KEN]
    assert spec.resolved.role_axis_facts is not None
    assert [fact.model_dump(mode="json") for fact in spec.resolved.role_axis_facts] == [
        {"role": "destination", "member_count": 1, "members_available": True}
    ]
    # No `entity_ref` key means the recipient axis is open; `role` names the `identity.entities` key
    # a picked recipient fills on resubmit.
    entity_options = spec.model_dump(mode="json", exclude_none=True)["resolved"]["entity_options"]
    assert entity_options == [
        {"role": "destination", "options": [], "truncated": True, "source": "observed"}
    ]
    role_scope_warnings = [w for w in result.warnings if w.code == "role_scope_defaulted"]
    assert len(role_scope_warnings) == 1
    assert (
        "No debtor was named, so the answer covers the one debtor with data "
        "from France." in role_scope_warnings[0].message
    )


def test_resubmit_selected_open_destination_uses_destination_identity_role(monkeypatch):
    """A picked recipient must be promoted under `identity.entities.destination`, not
    `observationAbout`, or clients hit a role-incompatible failure.
    """
    filters = {"creditor": [_FRA]}
    rows, role_names = coverage_seed_for("debtor", [_KEN], [SV_DCID], filters=filters)
    observations = {SV_DCID: {(("creditor", _FRA), ("debtor", _KEN)): [facet()]}}
    fresh = run(
        entities=["France"],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"France": _FRA},
        sv_score=0.9,
        role_query="aid from France",
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )
    assert fresh.status == "definite", fresh
    spec = fresh.specs[0]

    edited_identity_payload = spec.definition.identity.model_dump(mode="json")
    edited_identity_payload["entities"]["destination"] = [_KEN]
    edited_identity = type(spec.definition.identity).model_validate(edited_identity_payload)
    graph = graph_for(
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"France": _FRA, "Kenya": _KEN},
        role_query="unused",
        sv_score=0.9,
    )
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", _FRA, _KEN, [2015, 2020])],
        role_names={SV_DCID: RoleNames(donor="creditor", recipient="debtor")},
    )
    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=edited_identity,
        ),
        graph=graph,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        options=walk_options(graph),
    )

    assert region.status == "definite", region
    assert region.specs[0].definition.identity.entities == {
        "origin": [_FRA],
        "destination": [_KEN],
    }


def test_discovered_scope_warning_preserves_the_accepted_origin_name(monkeypatch):
    filters = {"creditor": [_FRA]}
    rows, role_names = coverage_seed_for("debtor", [_KEN], [SV_DCID], filters=filters)
    observations = {SV_DCID: {(("creditor", _FRA), ("debtor", _KEN)): [facet()]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = run(
        entities=["French Republic"],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"French Republic": _FRA},
        sv_score=0.9,
        role_query="aid from French Republic",
        sdmx=sdmx,
        place_graph_labels={_FRA: "France"},
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    role_scope_warnings = [w for w in result.warnings if w.code == "role_scope_defaulted"]
    assert len(role_scope_warnings) == 1
    assert "from French Republic." in role_scope_warnings[0].message


# Both doors name origins sorted by dcid, the order the identity stores, whatever the query order.
_MULTI_ORIGIN_CASES = [
    pytest.param([("France", _FRA), ("Germany", _DEU)], "Germany or France", id="two-origins"),
    pytest.param(
        [("France", _FRA), ("Germany", _DEU), ("Canada", _CAN)],
        "Canada, Germany, or France",
        id="three-origins",
    ),
    pytest.param(
        [("France", _FRA), ("Germany", _DEU), ("Canada", _CAN), ("Japan", _JPN)],
        "any of the 4 creditors",
        id="four-origins",
    ),
]


def _multi_origin_fixture(origins: list[tuple[str, str]]):
    """Discovery finds the one recipient, Kenya, with data from the whole origin union."""
    origin_dcids = [dcid for _, dcid in origins]
    resolve = {**dict(origins), "Kenya": _KEN}
    role_query = f"aid from {', '.join(name for name, _ in origins)}"
    rows, role_names = coverage_seed_for(
        "debtor", [_KEN], [SV_DCID], filters={"creditor": origin_dcids}
    )
    observations = {
        SV_DCID: {(("creditor", dcid), ("debtor", _KEN)): [facet()] for dcid in origin_dcids}
    }
    return role_query, resolve, rows, role_names, observations


@pytest.mark.parametrize("reverse", [False, True], ids=["as-named", "reversed"])
@pytest.mark.parametrize(("origins", "expected_named"), _MULTI_ORIGIN_CASES)
def test_several_bound_origins_are_all_named_in_the_role_scope_warning(
    origins: list[tuple[str, str]], expected_named: str, reverse: bool, monkeypatch
):
    """Four or more names collapse to a count."""
    if reverse:
        origins = origins[::-1]
    role_query, resolve, rows, role_names, observations = _multi_origin_fixture(origins)

    result = run(
        entities=[name for name, _ in origins],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve=resolve,
        sv_score=0.9,
        role_query=role_query,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert result.status == "definite", result
    assert [e.ref for e in result.specs[0].resolved.entities] == sorted(dcid for _, dcid in origins)
    role_scope_warnings = [w for w in result.warnings if w.code == "role_scope_defaulted"]
    assert [w.message for w in role_scope_warnings] == [
        f"No debtor was named, so the answer covers the one debtor with data from {expected_named}."
    ]


@pytest.mark.parametrize(("origins", "expected_named"), _MULTI_ORIGIN_CASES)
def test_resubmit_names_every_bound_origin_in_the_role_scope_warning(
    origins: list[tuple[str, str]], expected_named: str, monkeypatch
):
    role_query, resolve, rows, role_names, observations = _multi_origin_fixture(origins)
    sv_arcs = declaring_arcs(observation_properties=["creditor", "debtor"])
    fresh = run(
        entities=[name for name, _ in origins],
        sv_dcid=SV_DCID,
        sv_arcs=sv_arcs,
        resolve=resolve,
        sv_score=0.9,
        role_query=role_query,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )
    assert fresh.status == "definite", fresh
    spec = fresh.specs[0]
    assert spec.definition.identity.entities == {"origin": sorted(dcid for _, dcid in origins)}

    # `resolve_definition` takes a `CoverageSnapshot` rather than reading the patched service.
    coverage_snapshot = FakeCoverageService(
        patch_coverage(monkeypatch, rows, role_names=role_names)
    ).snapshot()
    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=spec.definition.identity,
        ),
        graph=graph_for(
            sv_dcid=SV_DCID,
            sv_arcs=sv_arcs,
            resolve=resolve,
            role_query="unused",
            sv_score=0.9,
        ),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=coverage_snapshot,
        options=walk_options(
            graph_for(
                sv_dcid=SV_DCID,
                sv_arcs=sv_arcs,
                resolve=resolve,
                role_query="unused",
                sv_score=0.9,
            )
        ),
    )

    assert region.status == "definite", region
    role_scope_warnings = [w for w in region.warnings if w.code == "role_scope_defaulted"]
    assert [w.message for w in role_scope_warnings] == [
        f"No debtor was named, so the answer covers the one debtor with data from {expected_named}."
    ]


def _record_footnote_label_lookups(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The graph is read for origin labels on other steps too, so the footnote's lookup is observed
    at its `label_of`.
    """
    lookups: list[list[str]] = []

    def spying(build):
        def wrapper(mat, *, boundary_roles, label_of, **kwargs):
            def recording(dcids):
                lookups.append(list(dcids))
                return label_of(dcids)

            return build(mat, boundary_roles=boundary_roles, label_of=recording, **kwargs)

        return wrapper

    # Both doors reach this name through `interpret_materialised`, so one patch covers them.
    monkeypatch.setattr(
        materialise_step_module,
        "role_scope_defaulted_warnings",
        spying(materialise_step_module.role_scope_defaulted_warnings),
    )
    return lookups


@pytest.mark.parametrize(
    ("origins", "expects_lookup"),
    [
        pytest.param(
            [("France", _FRA), ("Germany", _DEU), ("Canada", _CAN)], True, id="three-origins"
        ),
        pytest.param(
            [("France", _FRA), ("Germany", _DEU), ("Canada", _CAN), ("Japan", _JPN)],
            False,
            id="four-origins",
        ),
    ],
)
def test_role_scope_footnote_looks_up_labels_only_for_the_named_origins(
    monkeypatch: pytest.MonkeyPatch, origins: list[tuple[str, str]], expects_lookup: bool
):
    role_query, resolve, rows, role_names, observations = _multi_origin_fixture(origins)
    sv_arcs = declaring_arcs(observation_properties=["creditor", "debtor"])
    lookups = _record_footnote_label_lookups(monkeypatch)

    fresh = run(
        entities=[name for name, _ in origins],
        sv_dcid=SV_DCID,
        sv_arcs=sv_arcs,
        resolve=resolve,
        sv_score=0.9,
        role_query=role_query,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )
    assert fresh.status == "definite", fresh
    assert lookups == ([sorted(dcid for _, dcid in origins)] if expects_lookup else [])

    lookups.clear()
    spec = fresh.specs[0]
    coverage_snapshot = FakeCoverageService(
        patch_coverage(monkeypatch, rows, role_names=role_names)
    ).snapshot()
    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=spec.definition.identity,
        ),
        graph=graph_for(
            sv_dcid=SV_DCID,
            sv_arcs=sv_arcs,
            resolve=resolve,
            role_query="unused",
            sv_score=0.9,
        ),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=coverage_snapshot,
        options=walk_options(
            graph_for(
                sv_dcid=SV_DCID,
                sv_arcs=sv_arcs,
                resolve=resolve,
                role_query="unused",
                sv_score=0.9,
            )
        ),
    )
    assert region.status == "definite", region
    assert lookups == ([sorted(dcid for _, dcid in origins)] if expects_lookup else [])


def test_origin_only_signature_discovers_the_provider_scope(monkeypatch):
    shape_arcs = declaring_arcs(observation_properties=["creditor"])
    rows, role_names = coverage_seed_for("creditor", [_DEU, _FRA], [_ORIGIN_ONLY_SV_DCID])
    observations = {
        _ORIGIN_ONLY_SV_DCID: {
            (("creditor", _FRA),): [facet()],
            (("creditor", _DEU),): [facet()],
        }
    }
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = run(
        entities=[],
        sv_dcid=_ORIGIN_ONLY_SV_DCID,
        sv_arcs=shape_arcs,
        resolve={"France": _FRA, "Germany": _DEU},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=sdmx,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert spec.resolved.scope is not None
    assert spec.resolved.scope.axis == "origin"
    assert sorted(m.ref for m in spec.resolved.scope.members) == [_DEU, _FRA]


@pytest.mark.parametrize(
    ("role_query", "phrase", "observation_properties", "admitted", "assumed"),
    [
        pytest.param(
            "aid from France to all recipients",
            "to all recipients",
            ["creditor", "debtor"],
            True,
            False,
            id="open-axis-the-answer-serves-member-by-member",
        ),
        pytest.param(
            "aid from France to all recipients",
            "to all recipients",
            ["creditor"],
            True,
            False,
            id="axis-the-answer-totals-over",
        ),
        pytest.param(
            "aid from France to every recipient",
            "to every recipient",
            ["creditor", "debtor"],
            True,
            False,
            id="breakdown-over-an-axis-the-answer-declares",
        ),
        pytest.param(
            "aid from France to each recipient",
            "to each recipient",
            ["creditor"],
            False,
            False,
            id="breakdown-over-an-axis-the-answer-totals-over",
        ),
        pytest.param(
            "aid from France and all donors",
            "all donors",
            ["creditor", "debtor"],
            False,
            True,
            id="axis-a-named-place-binds",
        ),
        pytest.param(
            "aid from France in all sectors",
            "in all sectors",
            ["creditor", "debtor"],
            False,
            True,
            id="all-names-no-role",
        ),
    ],
)
def test_a_dropped_phrase_asking_for_every_member_of_a_role_is_met_by_an_answer_leaving_it_unbound(
    monkeypatch, role_query, phrase, observation_properties, admitted, assumed
):
    """An admitted phrase asks for its axis, so no open role is assumed there. Recipients the scope
    default fills are assumed while no phrase asks for them.
    """
    sv_dcid = SV_DCID if "debtor" in observation_properties else _ORIGIN_ONLY_SV_DCID
    if "debtor" in observation_properties:
        rows, role_names = coverage_seed_for(
            "debtor", [_KEN], [sv_dcid], filters={"creditor": [_FRA]}
        )
        observations = {sv_dcid: {(("creditor", _FRA), ("debtor", _KEN)): [facet()]}}
    else:
        rows, role_names = coverage_seed_for("creditor", [_FRA], [sv_dcid])
        observations = {sv_dcid: {(("creditor", _FRA),): [facet()]}}

    result = run(
        entities=["France"],
        sv_dcid=sv_dcid,
        sv_arcs=declaring_arcs(observation_properties=observation_properties),
        resolve={"France": _FRA},
        sv_score=0.9,
        role_query=role_query,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
        dropped_qualifier_phrases=[phrase],
    )

    assert result.status == "definite", result
    assert result.specs[0].definition.identity.entities.get("origin") == [_FRA]
    assert (phrase in result.admitted_qualifier_phrases) is admitted
    (part,) = assemble_region(
        result, extra_warnings=[], start_ms=0, engine_build="test", max_candidates=5
    ).parts
    open_roles = [item.binding_ref for item in part.assumptions if item.kind == "open_role"]
    assert open_roles == (["where:"] if assumed else [])


@pytest.mark.parametrize(
    ("rival_roles", "admitted"),
    [
        pytest.param(("creditor", "debtor"), True, id="every-candidate-declares-the-axis"),
        pytest.param(("creditor",), False, id="a-candidate-totals-over-the-axis"),
        pytest.param(("observationAbout",), False, id="a-candidate-is-subject-only"),
    ],
)
def test_a_candidate_set_meets_an_every_member_phrase_only_when_every_candidate_does(
    monkeypatch, rival_roles, admitted
):
    rows, role_names = coverage_seed_for("debtor", [_KEN], [SV_DCID], filters={"creditor": [_FRA]})
    role_query = "aid from France to every recipient"
    result = run(
        entities=["France"],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"France": _FRA},
        sv_score=0.9,
        role_query=role_query,
        sdmx=FakeSdmxClient(
            observations={SV_DCID: {(("creditor", _FRA), ("debtor", _KEN)): [facet()]}},
            availability={},
        ),
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )
    assert result.status == "definite", result
    assert result.answered_roles is not None
    candidates = dataclasses.replace(
        result, candidate_answered_roles=(result.answered_roles, rival_roles)
    )

    met = every_member_phrases(candidates, ["to every recipient"], query=role_query)

    assert ("to every recipient" in met) is admitted


_TWO_PART_GDP_SV = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"


class _TwoPartExtractLLM:
    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            return Target.model_validate(
                target(
                    measures=[
                        {"measure": m, "qualifiers": ["from all donors"]} for m in ["aid", "GDP"]
                    ],
                    entities=[entity("Kenya")],
                )
            ), None
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


def test_an_every_member_phrase_one_part_meets_still_departs_on_a_subject_only_sibling(
    monkeypatch,
):
    """The request-wide warning clears on any part's admission, but each part's
    `breakdown_not_applied` reads its own.
    """
    rows, role_names = coverage_seed_for("debtor", [_KEN], [SV_DCID])
    patch_coverage(monkeypatch, rows, role_names=role_names)
    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            SV_DCID: {
                "label": "Test flow",
                "arcs": declaring_arcs(observation_properties=["creditor", "debtor"]),
            },
            _TWO_PART_GDP_SV: {
                "label": "Gross domestic product",
                "type": "StatisticalVariable",
                "arcs": {
                    "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
                    "measuredProperty": {"nodes": [{"dcid": "amount"}]},
                    "statType": {"nodes": [{"dcid": "measuredValue"}]},
                    "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
                    "constraintProperties": {"nodes": [{"dcid": "economicActivityType"}]},
                    "economicActivityType": {"nodes": [{"dcid": "GrossDomesticProduction"}]},
                },
            },
        },
        detect={
            "aid": {"svs": [SV_DCID], "cosine_scores": [0.9]},
            "GDP": {"svs": [_TWO_PART_GDP_SV], "cosine_scores": [0.9]},
        },
        resolve={"Kenya": _KEN},
        obs={
            f"{_TWO_PART_GDP_SV}|{_KEN}": [
                {"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}
            ]
        },
    )

    response = offline_resolve(
        make_request("aid to Kenya and GDP of Kenya from all donors"),
        graph=graph,
        llm=_TwoPartExtractLLM(),
        sdmx=FakeSdmxClient(
            observations={SV_DCID: {(("debtor", _KEN),): [facet()]}}, availability={}
        ),
    )

    assert [(p.variable_text, p.status) for p in response.parts] == [
        ("aid", "definite"),
        ("GDP", "definite"),
    ]
    assert [
        [
            (d.code, d.asked)
            for d in part.departures
            if d.code in ("measure_not_applied", "breakdown_not_applied")
        ]
        for part in response.parts
    ] == [[], [("breakdown_not_applied", "donors")]]


def test_windowed_request_narrows_availability_and_reuses_the_facet_index(
    monkeypatch, search_settings
):
    """A pair cap of 1 forces the bulk branch."""
    search_settings(obs_preview_max_pairs=1)
    time_period = ["2018", "2019", "2020"]
    rows, role_names = coverage_seed_for("debtor", [_KEN, _NOR], [SV_DCID], time_period=time_period)
    observations = {
        SV_DCID: {
            (("creditor", UNBOUND_DONOR), ("debtor", _KEN)): [
                facet(),
                facet(facet_id="post-window", latest_date="2023"),
            ],
            (("creditor", UNBOUND_DONOR), ("debtor", _NOR)): [
                facet(),
                facet(facet_id="post-window", latest_date="2023"),
            ],
        }
    }
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Kenya": _KEN, "Norway": _NOR},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=sdmx,
        date_request=DateRequest(window=TimeWindow(start_year=2018, end_year=2020), latest=False),
        include_observations=True,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert len(sdmx.series_calls) == 1
    assert sdmx.series_calls[0]["time_period"] == time_period
    assert spec.resolved.coverage.window == TimeWindow(start_year=2018, end_year=2020)
    assert spec.resolved.observations is not None
    assert len(spec.resolved.observations.series) == 2
    for series in spec.resolved.observations.series:
        assert [p.date for p in series.points] == ["2020"]


def test_dateless_request_narrows_the_preview_to_full_history(monkeypatch, search_settings):
    search_settings(obs_preview_max_pairs=1)
    rows, role_names = coverage_seed_for("debtor", [_KEN, _NOR], [SV_DCID])
    observations = {
        SV_DCID: {
            (("creditor", UNBOUND_DONOR), ("debtor", _KEN)): [facet()],
            (("creditor", UNBOUND_DONOR), ("debtor", _NOR)): [facet()],
        }
    }
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Kenya": _KEN, "Norway": _NOR},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=sdmx,
        include_observations=True,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert len(sdmx.series_calls) == 1
    assert sdmx.series_calls[0]["time_period"] is None
    assert spec.resolved.observations is not None
    assert len(spec.resolved.observations.series) == 2
    for series in spec.resolved.observations.series:
        assert [p.date for p in series.points] == ["2020"]


def _run_kenya_2020_norway_2021_latest(monkeypatch, *, sdmx):
    rows: list[CoverageRow] = [
        (SV_DCID, "f1", UNBOUND_DONOR, _KEN, [2020]),
        (SV_DCID, "f1", UNBOUND_DONOR, _NOR, [2021]),
    ]
    role_names = {SV_DCID: RoleNames(donor="creditor", recipient="debtor")}
    return run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Kenya": _KEN, "Norway": _NOR},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=sdmx,
        date_request=DateRequest(window=None, latest=True),
        include_observations=True,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )


_KENYA_2020_NORWAY_2021 = {
    SV_DCID: {
        (("creditor", UNBOUND_DONOR), ("debtor", _KEN)): [facet(latest_date="2020")],
        (("creditor", UNBOUND_DONOR), ("debtor", _NOR)): [facet(latest_date="2021")],
    }
}


def _served_points(spec) -> list[tuple[str, list[str]]]:
    assert spec.resolved.observations is not None
    return [
        (
            next(e.ref for e in series.entities if e.role == "destination"),
            [point.date for point in series.points],
        )
        for series in spec.resolved.observations.series
    ]


def test_bulk_latest_request_serves_only_the_facets_latest_year(monkeypatch, search_settings):
    """The variable elects Norway's 2021, so Kenya's 2020 point is left out."""
    search_settings(obs_preview_max_pairs=1)
    sdmx = FakeSdmxClient(observations=_KENYA_2020_NORWAY_2021, availability={})

    result = _run_kenya_2020_norway_2021_latest(monkeypatch, sdmx=sdmx)

    assert result.status == "definite", result
    spec = result.specs[0]
    served_year = TimeWindow(start_year=2021, end_year=2021)
    assert spec.resolved.coverage.window == served_year
    when_slot = next(slot for slot in spec.resolved.slots if slot.key.axis == "when")
    assert when_slot.binding.value.time_window == served_year
    assert [call["time_period"] for call in sdmx.series_calls] == ["LATEST"]
    assert _served_points(spec) == [(_NOR, ["2021"])]


def test_latest_request_reads_the_recorded_facets_year_past_a_projection_facet(
    monkeypatch, search_settings
):
    """Equal pair counts leave the observation count to elect `f-rec`, so the `Estimated` projection
    years are not served.
    """
    search_settings(obs_preview_max_pairs=1)
    recorded = list(range(2010, 2025))
    projected = list(range(2025, 2033))
    rows: list[CoverageRow] = [
        (SV_DCID, facet_id, UNBOUND_DONOR, recipient, years)
        for facet_id, years in (("f-rec", recorded), ("f-est", projected))
        for recipient in (_KEN, _NOR)
    ]
    role_names = {SV_DCID: RoleNames(donor="creditor", recipient="debtor")}

    def _series(facet_id: str, years: list[int]) -> Facet:
        return Facet(
            earliest_date=str(years[0]),
            latest_date=str(years[-1]),
            obs_count=len(years),
            dates=[str(y) for y in years],
            values=[float(y) for y in years],
            facet_id=facet_id,
        )

    observations = {
        SV_DCID: {
            (("creditor", UNBOUND_DONOR), ("debtor", recipient)): [
                _series("f-rec", recorded),
                _series("f-est", projected),
            ]
            for recipient in (_KEN, _NOR)
        }
    }
    sdmx = FakeSdmxClient(observations=observations, availability={})

    result = run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Kenya": _KEN, "Norway": _NOR},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=sdmx,
        date_request=DateRequest(window=None, latest=True),
        include_observations=True,
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
        coverage_facet_metadata={
            "f-rec": FacetMetadata(),
            "f-est": FacetMetadata(measurement_method="Estimated"),
        },
    )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert [(call["facet_ids"], call["time_period"]) for call in sdmx.series_calls] == [
        ({"f-rec"}, "LATEST")
    ]
    assert spec.resolved.observations is not None
    assert [
        [(point.date, point.value) for point in series.points]
        for series in spec.resolved.observations.series
    ] == [[("2024", 2024.0)], [("2024", 2024.0)]]
    served_year = TimeWindow(start_year=2024, end_year=2024)
    assert spec.resolved.coverage.window == served_year
    when_slot = next(slot for slot in spec.resolved.slots if slot.key.axis == "when")
    assert when_slot.binding.value.time_window == served_year
    assert spec.resolved.headline is not None
    assert spec.resolved.headline.year == 2024


def test_window_too_long_refuses_scope_too_broad(search_settings):
    search_settings(scope_max_window_years=5)
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=sdmx,
        date_request=DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False),
    )

    assert result.status == "unsupported", result
    assert result.unsupported is not None
    assert result.unsupported.code == "scope_too_broad"
    assert result.unsupported.pointer == "/definition/identity/entities/destination"
    assert sdmx.availability_calls == []


def test_a_named_destination_refuses_a_window_too_long_alike(search_settings):
    """`read_plan.role_years` applies one window cap on every role route."""
    search_settings(scope_max_window_years=5)
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = run(
        entities=["Kenya"],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Kenya": "country/KEN"},
        sv_score=0.9,
        role_query="aid disbursed to Kenya",
        sdmx=sdmx,
        date_request=DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False),
    )

    assert result.status == "unsupported", result
    assert result.unsupported is not None
    assert result.unsupported.code == "scope_too_broad"
    assert sdmx.availability_calls == []


def test_empty_discovery_reports_no_observations_naming_the_recipient_axis():
    sdmx = FakeSdmxClient(observations={}, availability={})

    result = run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=sdmx,
    )

    assert result.status == "no_data", result
    assert result.no_data_reason == "no_observations"
    assert result.no_data_role_axis == "destination"


class _StrayBindLLM:
    """`gender` is a property the shape has no slot for."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        stray = SlotBindingDraft(
            axis="how", property_dcid="gender", kind="value", value_dcids=["Female"]
        )
        return elected_reply(0, bindings=[stray]), None


def test_empty_discovery_with_a_stray_value_refuses_naming_it(monkeypatch):
    """`no_observations` refuses before any answer is judged, but `qualifier_not_bound` on the unmet
    Female ranks first (`settle_unjudged_refusal`).
    """
    monkeypatch.setattr(sys.modules[__name__], "FixedBindLLM", _StrayBindLLM)

    result = run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=FakeSdmxClient(observations={}, availability={}),
        variable="female aid",
    )

    assert (result.status, result.no_data_reason) == ("no_data", "qualifier_not_bound")
    assert [q.text for q in result.unbound_qualifiers] == ["Female"]
    (flagged,) = result.flagged_match or ()
    assert [m.ref.ref for m in flagged.resolved.members] == [SV_DCID]
    assert list(flagged.resolved.trace.query_qualifiers) == list(result.unbound_qualifiers)
    assert result.no_data_role_axis == "destination"
    assert result.departure_facts == {}


def test_resubmit_of_a_discovered_scope_definite_rediscovers_with_the_same_spec_id(monkeypatch):
    rows, role_names = coverage_seed_for("debtor", [_KEN, _NOR], [SV_DCID])
    observations = {
        SV_DCID: {
            (("debtor", _KEN),): [facet()],
            (("debtor", _NOR),): [facet()],
        }
    }

    fresh = run(
        entities=[],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Kenya": _KEN, "Norway": _NOR},
        sv_score=0.9,
        role_query="aid disbursed",
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )
    assert fresh.status == "definite", fresh
    spec = fresh.specs[0]
    assert spec.resolved.members[0].data_date_range == DateRange(start="2020", end="2020")

    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _NOR: {"label": "Norway", "type": "Country"},
            SV_DCID: {
                "label": "Test flow",
                "arcs": declaring_arcs(observation_properties=["creditor", "debtor"]),
            },
        },
        detect={},
        resolve={},
        obs={},
    )
    coverage_snapshot = FakeCoverageService(
        patch_coverage(monkeypatch, rows, role_names=role_names)
    ).snapshot()
    echo = DefinitionPayload(
        identity=spec.definition.identity,
    )
    region = resolve_definition(
        identity_version="spec1",
        inp=echo,
        graph=graph,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=coverage_snapshot,
        options=walk_options(graph),
    )

    assert region.status == "definite", region.no_data_reason
    assert region.specs[0].spec_id == spec.spec_id
    assert region.specs[0].resolved.scope is not None
    assert region.specs[0].resolved.scope.axis == "destination"
    assert region.specs[0].resolved.members[0].data_date_range == DateRange(
        start="2020", end="2020"
    )


_ALT_STD_SV = "TESTFIXTURE/RoleScopePipelineE2E/AltStandard"


def _alt_std_arcs() -> dict:
    """No `observationProperties`, so not role-bearing."""
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": "Alt standard"}]},
        "populationType": {"nodes": [{"dcid": "Person"}]},
        "measuredProperty": {"nodes": [{"dcid": "count"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }


class _RoleBearingCandidateBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=[1]), None


def test_candidates_path_buffered_discovered_scope_single_survivor_reuses_the_index(
    monkeypatch, search_settings
):
    """Without the reuse, a windowed bulk fetch emits `OBSERVATIONS_PROBE_FAILED`."""
    search_settings(obs_preview_max_pairs=1)
    time_period = ["2018", "2019", "2020"]
    rows, role_names = coverage_seed_for("debtor", [_KEN, _NOR], [SV_DCID], time_period=time_period)
    _auto_coverage_index_1 = patch_coverage(monkeypatch, rows, role_names=role_names)
    observations = {
        SV_DCID: {
            (("creditor", UNBOUND_DONOR), ("debtor", _KEN)): [facet()],
            (("creditor", UNBOUND_DONOR), ("debtor", _NOR)): [facet()],
        }
    }
    sdmx = FakeSdmxClient(observations=observations, availability={})
    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _NOR: {"label": "Norway", "type": "Country"},
            SV_DCID: {
                "label": "Test flow",
                "arcs": declaring_arcs(observation_properties=["creditor", "debtor"]),
            },
            _ALT_STD_SV: {"label": "Alt standard", "arcs": _alt_std_arcs()},
        },
        detect={
            "aid disbursed": {
                "svs": [SV_DCID, _ALT_STD_SV],
                # The alt score must clear `SEARCH_UNKNOWN_SCORE_THRESHOLD` (0.65), or the shape is
                # pruned before `also_plausible` can name it.
                "cosine_scores": [0.9, 0.75],
            }
        },
        resolve={"Kenya": _KEN, "Norway": _NOR},
        obs={},
    )

    result = asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=[],
            date_request=DateRequest(
                window=TimeWindow(start_year=2018, end_year=2020), latest=False
            ),
            detect_query="aid disbursed",
            role_query="aid disbursed",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_RoleBearingCandidateBindLLM(),
            sdmx=sdmx,
            base_timing={},
            coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
            options=EngineOptions(include_observations=True),
        )
    )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert len(sdmx.series_calls) == 1
    assert sdmx.series_calls[0]["time_period"] == time_period
    assert spec.resolved.observations is not None
    assert len(spec.resolved.observations.series) == 2
    for series in spec.resolved.observations.series:
        assert [p.date for p in series.points] == ["2020"]


def test_a_discovered_recipient_scope_counts_its_parties_alike_everywhere(monkeypatch):
    """DAC Africa is a group total, so counts say two recipients while the scope lists all three."""
    filters = {"creditor": [_FRA]}
    rows, role_names = coverage_seed_for(
        "debtor", [_KEN, _UGA, "DACAfrica"], [SV_DCID], filters=filters
    )
    observations = {
        SV_DCID: {
            (("creditor", _FRA), ("debtor", member)): [facet()]
            for member in (_KEN, _UGA, "DACAfrica")
        }
    }

    result = run(
        entities=["France"],
        sv_dcid=SV_DCID,
        sv_arcs=declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"France": _FRA},
        sv_score=0.9,
        role_query="aid from France",
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        monkeypatch=monkeypatch,
        coverage_rows=rows,
        coverage_role_names=role_names,
    )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert spec.resolved.scope is not None
    assert [m.ref for m in spec.resolved.scope.members] == ["DACAfrica", _KEN, _UGA]
    assert isinstance(spec.resolved.coverage, CoverageBreadth)
    dims = {d.label: d.count for d in spec.resolved.coverage.dimensions}
    assert spec.resolved.role_axis_facts is not None
    (warning,) = [w for w in result.warnings if w.code == "role_scope_defaulted"]
    assert (
        render_sentence(spec),
        dims["recipients"],
        [fact.member_count for fact in spec.resolved.role_axis_facts],
        warning.message,
    ) == (
        "France's test flow to 2 recipients in 2020.",
        2,
        [2],
        "No debtor was named, so the answer covers both debtors with data from France.",
    )
