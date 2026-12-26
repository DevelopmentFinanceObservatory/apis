"""Pins origin-role placement and resubmission for directional shapes.

Fictional flow IDs isolate role handling; the standard-shape case uses the recorded GDP StatVar.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from dfo_apis.search.families.identity_edit import refuse_over_place_bound
from dfo_apis.search.models.parts.warning_codes import NO_MEMBER_HAS_DATA_AT_PLACE
from dfo_apis.search.models.request import (
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueAbsent,
    IdentityWindowRange,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from search.engine.region.pipeline import resolve_variable
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.state import EngineOptions
from tests.apis.search.support._base_identity import (
    GDP_SHAPE,
    make_base,
    origin_entity,
    subject_entity,
)
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._builders import value_slot
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


SV_DCID = "TESTFIXTURE/ResubmitDonorRoleE2E/Flow"
_RECIPIENT_ONLY_SV_DCID = "TESTFIXTURE/ResubmitDonorRoleE2E/RecipientOnlyFlow"
FRA = "country/FRA"
KEN = "country/KEN"
_GDP_SV_DCID = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
# The bilateral flow shape declares creditor/debtor observationProperties
# (_bilateral_arcs), placing creditor on the origin axis and debtor on the
# destination axis (dfo_data_tools.platform.vocabulary.declared_roles._ROLE_AXES).
FLOW_ROLE_NAMES = RoleNames(donor="creditor", recipient="debtor")


def facet(*, facet_id: str = "f1") -> Facet:
    return Facet(
        earliest_date="2015",
        latest_date="2020",
        obs_count=1,
        dates=["2020"],
        values=[0.0],
        facet_id=facet_id,
    )


def bilateral_arcs() -> dict:
    """A creditor/debtor flow shape -- a donor lands on the creditor
    (origin) role, discovery runs on the debtor (destination) role when no
    recipient is posted."""
    return {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {"nodes": [{"dcid": p} for p in ("creditor", "debtor")]},
    }


def _debt_service_arcs() -> dict:
    """`_bilateral_arcs` as World Bank IDS debt service, a `FinancialFlow` whose
    `financialFlowType` is `ServicingPayment` (`dfo_data_tools.indexes.code_index.views.flow_family`)."""
    return {
        **bilateral_arcs(),
        "populationType": {"nodes": [{"dcid": "FinancialFlow"}]},
        "constraintProperties": {"nodes": [{"dcid": "financialFlowType"}]},
        "financialFlowType": {"nodes": [{"dcid": "ServicingPayment"}]},
    }


def _recipient_only_arcs() -> dict:
    """A debtor-only flow shape: no origin-facing role name exists on this
    shape at all, so a posted origin list has nowhere to bind."""
    return {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {"nodes": [{"dcid": "debtor"}]},
    }


_UNBOUND_DONOR = "TESTFIXTURE/ResubmitDonorRoleE2E/UnboundDonor"


def coverage_rows_for(
    members: list[str], svs: list[str], *, origin_dcids: list[str] | None = None
) -> list[tuple[str, str, str, str, list[int]]]:
    """Builds destination rows for each member and origin; an open origin uses a placeholder."""
    origins = origin_dcids or [_UNBOUND_DONOR]
    return [
        (sv, f"f-{origin.rsplit('/', 1)[-1]}-{member.rsplit('/', 1)[-1]}", origin, member, [2020])
        for sv in svs
        for member in members
        for origin in origins
    ]


class _FixedBindLLM:
    """Elects shape index 0 unconditionally, with no constraint bindings."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


def nodes(*, resolve: dict[str, str], label_dcids: list[str], sv_dcid: str, sv_arcs: dict) -> dict:
    return {
        **{dcid: {"label": name, "type": "Country"} for name, dcid in resolve.items()},
        sv_dcid: {"label": "Test flow", "arcs": sv_arcs},
        **{dcid: {"label": dcid.rsplit("/", 1)[-1]} for dcid in label_dcids},
    }


def fresh_discover(
    *,
    sv_dcid: str,
    sv_arcs: dict,
    resolve: dict[str, str],
    sdmx: FakeSdmxClient,
    coverage: CoverageSnapshot | None = None,
):
    """Creates a place-less spec so a posted origin is a new resubmit constraint."""
    graph = FakeGraph(
        nodes=nodes(resolve=resolve, label_dcids=["source/A"], sv_dcid=sv_dcid, sv_arcs=sv_arcs),
        detect={"aid disbursed": {"svs": [sv_dcid], "cosine_scores": [0.9]}},
        resolve=resolve,
        obs={},
    )
    return asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=[],
            date_request=None,
            detect_query="aid disbursed",
            role_query="aid disbursed",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=sdmx,
            base_timing={},
            coverage=coverage if coverage is not None else empty_coverage_snapshot(),
        )
    )


def _resubmit(
    *,
    fresh_spec,
    resolve: dict[str, str],
    sv_dcid: str,
    sv_arcs: dict,
    sdmx: FakeSdmxClient,
    origin_dcids: list[str] | None = None,
    recipient_dcid: str | None = None,
    recipient_dcids: list[str] | None = None,
    include_option_coverage: bool = False,
    coverage: CoverageSnapshot | None = None,
    extra_nodes: dict | None = None,
):
    graph = FakeGraph(
        nodes=nodes(resolve=resolve, label_dcids=["source/A"], sv_dcid=sv_dcid, sv_arcs=sv_arcs)
        | (extra_nodes or {}),
        detect={},
        resolve={},
        obs={},
    )
    destination_dcids = recipient_dcids or ([recipient_dcid] if recipient_dcid else None)
    identity_entities = dict(fresh_spec.definition.identity.entities)
    if origin_dcids is not None:
        identity_entities["origin"] = origin_dcids
    if destination_dcids is not None:
        identity_entities["destination"] = destination_dcids
    inp = ResubmitIdentityPayload(
        identity=fresh_spec.definition.identity.model_copy(update={"entities": identity_entities}),
    )
    return resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=sdmx,
        coverage=coverage if coverage is not None else empty_coverage_snapshot(),
        options=walk_options(graph, EngineOptions(include_option_coverage=include_option_coverage)),
    )


# ---------------------------------------------------------------------------
# (a) one origin: lands on the origin role, discovers the recipient axis
# ---------------------------------------------------------------------------


def test_one_origin_lands_on_origin_role_and_discovers_recipient_scope(monkeypatch):
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {
        SV_DCID: {
            (("debtor", KEN),): [facet()],
            (("creditor", FRA), ("debtor", KEN)): [facet()],
        }
    }
    # One donor-recipient row serves both open- and bound-origin lookups.
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        coverage_rows_for([KEN], [SV_DCID], origin_dcids=[FRA]),
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh_sdmx = FakeSdmxClient(observations=observations, availability={})
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=fresh_sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    resubmit_sdmx = FakeSdmxClient(observations=observations, availability={})
    region = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=resubmit_sdmx,
        origin_dcids=[FRA],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]
    assert [e.ref for e in spec.resolved.entities] == [FRA]
    assert [e.role for e in spec.resolved.entities] == ["origin"]
    assert spec.definition.identity.entities.get("origin") == [FRA]
    assert spec.resolved.scope is not None
    assert spec.resolved.scope.axis == "destination"
    assert [m.ref for m in spec.resolved.scope.members] == [KEN]
    # Destination discovery reads coverage, not SDMX availability.
    assert resubmit_sdmx.availability_calls == []


def test_resubmit_promote_discovered_scope_populates_entity_options(monkeypatch):
    """Standard-promote fills open-axis facts and entity options on resubmit."""
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {
        SV_DCID: {
            (("debtor", KEN),): [facet()],
            (("creditor", FRA), ("debtor", KEN)): [facet()],
        }
    }
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        coverage_rows_for([KEN], [SV_DCID], origin_dcids=[FRA]),
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh_sdmx = FakeSdmxClient(observations=observations, availability={})
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=fresh_sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    resubmit_sdmx = FakeSdmxClient(observations=observations, availability={})
    region = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=resubmit_sdmx,
        origin_dcids=[FRA],
        include_option_coverage=True,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]
    assert spec.resolved.scope is not None
    assert spec.resolved.scope.axis == "destination"
    facts = {f.role: f for f in spec.resolved.role_axis_facts or []}
    assert "destination" in facts
    assert facts["destination"].member_count == 1
    entity_options_by_role = {eo.role: eo for eo in spec.resolved.entity_options}
    assert "destination" in entity_options_by_role
    eo = entity_options_by_role["destination"]
    assert {o.value.ref.ref for o in eo.options if o.value.ref} == {KEN}
    assert "options" in region.timing_by_step


# ---------------------------------------------------------------------------
# (b) origin_dcids + a posted recipient: both bound, no discovery
# ---------------------------------------------------------------------------


def test_origin_dcids_and_posted_recipient_both_bind_with_no_discovery(monkeypatch):
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {
        SV_DCID: {
            (("debtor", KEN),): [facet()],
            (("creditor", FRA), ("debtor", KEN)): [facet()],
        }
    }
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", FRA, KEN, [2020])],
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh_sdmx = FakeSdmxClient(observations=observations, availability={})
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=fresh_sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    resubmit_sdmx = FakeSdmxClient(observations=observations, availability={})
    region = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=resubmit_sdmx,
        origin_dcids=[FRA],
        recipient_dcid=KEN,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]
    assert spec.resolved.scope is None
    roles_by_dcid = {e.ref: e.role for e in spec.resolved.entities}
    assert roles_by_dcid == {FRA: "origin", KEN: "destination"}
    assert spec.definition.identity.entities.get("origin") == [FRA]
    assert spec.definition.identity.entities.get("destination") == [KEN]
    # Both bound axes use the named-pair coverage lookup.
    assert resubmit_sdmx.availability_calls == []


# ---------------------------------------------------------------------------
# (c) a recipient-only shape: origin_dcids has no origin role to bind under
# ---------------------------------------------------------------------------


def test_origin_dcids_against_a_recipient_only_shape_is_role_incompatible(monkeypatch):
    resolve = {"France": FRA, "Kenya": KEN}
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        coverage_rows_for([KEN], [_RECIPIENT_ONLY_SV_DCID]),
        role_names={_RECIPIENT_ONLY_SV_DCID: RoleNames(donor="creditor", recipient="debtor")},
    )
    observations = {_RECIPIENT_ONLY_SV_DCID: {(("debtor", KEN),): [facet()]}}
    sdmx = FakeSdmxClient(observations=observations, availability={})
    fresh = fresh_discover(
        sv_dcid=_RECIPIENT_ONLY_SV_DCID,
        sv_arcs=_recipient_only_arcs(),
        resolve=resolve,
        sdmx=sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    region = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=_RECIPIENT_ONLY_SV_DCID,
        sv_arcs=_recipient_only_arcs(),
        sdmx=sdmx,
        origin_dcids=[FRA],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )

    assert region.status == "no_data"
    assert region.no_data_reason == "role_incompatible"
    # The refusal comes after the bind phase, ahead of materialisation.
    assert "bind" in region.timing_by_step
    assert "materialise" not in region.timing_by_step


# ---------------------------------------------------------------------------
# (d) a standard shape: origin_dcids refuses role_incompatible (422)
# ---------------------------------------------------------------------------


def _standard_shape_with_origin_inp() -> ResubmitIdentityPayload:
    """A GDP resubmit posting an origin ref, which a standard shape has no role for."""
    entities = [subject_entity("country/IND")]
    activity_source_slot = value_slot(
        "how",
        "activitySource",
        "activity source",
        "GrossDomesticProduction",
        "Gross Domestic Production",
    )
    return ResubmitIdentityPayload(
        identity=make_base(
            GDP_SHAPE,
            slots=[activity_source_slot],
            entities=[*entities, origin_entity(FRA)],
        )[1],
    )


def test_origin_dcids_against_a_standard_shape_raises_role_incompatible():
    with pytest.raises(EngineInputError) as exc_info:
        resolve_spec_resubmit(
            identity_version="spec1",
            inp=_standard_shape_with_origin_inp(),
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(),
            coverage=empty_coverage_snapshot(),
            options=walk_options(FakeGraph()),
        )
    assert exc_info.value.code == "role_incompatible"
    assert exc_info.value.status == 422
    assert exc_info.value.pointer == "/input/identity/entities/origin"
    assert "economicactivity_amount_measuredvalue_nominal" in str(exc_info.value)


def test_a_reversed_requested_window_refuses_before_the_role_check():
    """A reversed requested window answers `request_invalid` at identity
    validation, ahead of the origin ref's `role_incompatible`. The payload model
    rejects a reversed range, so the test builds one without validation."""
    inp = _standard_shape_with_origin_inp()
    reversed_window = IdentityWindowRange.model_construct(start_year=2018, end_year=2015)
    inp = inp.model_copy(
        update={"identity": inp.identity.model_copy(update={"requested_window": reversed_window})}
    )
    with pytest.raises(EngineInputError) as exc_info:
        resolve_spec_resubmit(
            identity_version="spec1",
            inp=inp,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(),
            coverage=empty_coverage_snapshot(),
            options=walk_options(FakeGraph()),
        )
    assert exc_info.value.code == "request_invalid"
    assert exc_info.value.pointer == "/input/identity"


# ---------------------------------------------------------------------------
# (e) resubmitting a donor-bound discovered answer yields the same spec id
# ---------------------------------------------------------------------------


def test_resubmit_with_the_same_origin_dcids_yields_the_same_spec_id(monkeypatch):
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {
        SV_DCID: {
            (("debtor", KEN),): [facet()],
            (("creditor", FRA), ("debtor", KEN)): [facet()],
        }
    }
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        coverage_rows_for([KEN], [SV_DCID], origin_dcids=[FRA]),
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh_sdmx = FakeSdmxClient(observations=observations, availability={})
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=fresh_sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    region_a = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert region_a.status == "definite", region_a.no_data_reason

    region_e = _resubmit(
        fresh_spec=region_a.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )

    assert region_e.status == "definite", region_e.no_data_reason
    assert region_e.specs[0].spec_id == region_a.specs[0].spec_id


# ---------------------------------------------------------------------------
# (f) resubmitting a spec with both a bound donor and a bound recipient stays
#     definite: the where-slot's own entity re-sends the base's "recipient"
#     role, never "observationAbout"
# ---------------------------------------------------------------------------


def test_resubmit_of_a_bound_donor_and_recipient_spec_stays_definite(monkeypatch):
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {
        SV_DCID: {
            (("debtor", KEN),): [facet()],
            (("creditor", FRA), ("debtor", KEN)): [facet()],
        }
    }
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", FRA, KEN, [2020])],
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh_sdmx = FakeSdmxClient(observations=observations, availability={})
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=fresh_sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    region_a = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        recipient_dcid=KEN,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert region_a.status == "definite", region_a.no_data_reason
    roles_by_dcid = {e.ref: e.role for e in region_a.specs[0].resolved.entities}
    assert roles_by_dcid == {FRA: "origin", KEN: "destination"}

    # Repost the emitted definition verbatim. The base's bound recipient
    # must be re-accounted through its where slot, not treated as absent.
    region_b = _resubmit(
        fresh_spec=region_a.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )

    assert region_b.status == "definite", region_b.no_data_reason
    roles_by_dcid = {e.ref: e.role for e in region_b.specs[0].resolved.entities}
    assert roles_by_dcid == {FRA: "origin", KEN: "destination"}


def test_resubmit_preserves_every_posted_destination_ref_on_an_untouched_echo(monkeypatch):
    """A role-bearing where BindingSet is the complete destination contract."""
    resolve = {"France": FRA, "Kenya": KEN, "United States": "country/USA"}
    usa = resolve["United States"]
    observations = {
        SV_DCID: {
            (("creditor", FRA), ("debtor", KEN)): [facet()],
            (("creditor", FRA), ("debtor", usa)): [facet(facet_id="f2")],
        }
    }
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [
            (SV_DCID, "f1", FRA, KEN, [2020]),
            (SV_DCID, "f2", FRA, usa, [2020]),
        ],
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    resolved = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        recipient_dcids=[KEN, usa],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert resolved.status == "definite", resolved.no_data_reason
    assert {(entity.ref, entity.role) for entity in resolved.specs[0].resolved.entities} == {
        (FRA, "origin"),
        (KEN, "destination"),
        (usa, "destination"),
    }

    echoed = _resubmit(
        fresh_spec=resolved.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert echoed.status == "definite", echoed.no_data_reason
    assert echoed.specs[0].spec_id == resolved.specs[0].spec_id


def test_self_flow_keeps_both_role_identities_and_round_trips(monkeypatch):
    """One DCID can bind both ends of a directional flow."""
    resolve = {"France": FRA}
    observations = {SV_DCID: {(("creditor", FRA), ("debtor", FRA)): [facet()]}}
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", FRA, FRA, [2020])],
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    resolved = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        recipient_dcid=FRA,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert resolved.status == "definite", resolved.no_data_reason
    spec = resolved.specs[0]
    assert {(entity.ref, entity.role) for entity in spec.resolved.entities} == {
        (FRA, "origin"),
        (FRA, "destination"),
    }
    assert spec.definition.identity.entities == {"origin": [FRA], "destination": [FRA]}

    echoed = _resubmit(
        fresh_spec=spec,
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert echoed.status == "definite", echoed.no_data_reason
    assert echoed.specs[0].spec_id == spec.spec_id


@pytest.mark.parametrize(
    ("recipient_dcids", "expected_recipients"),
    [([KEN], {KEN}), ([KEN, "country/SEN"], {KEN, "country/SEN"})],
)
def test_plural_donors_round_trip_with_every_destination(
    monkeypatch, recipient_dcids: list[str], expected_recipients: set[str]
):
    """An emitted role-bearing spec preserves every provider and recipient."""
    usa = "country/USA"
    senegal = "country/SEN"
    resolve = {"France": FRA, "United States": usa, "Kenya": KEN, "Senegal": senegal}
    observations = {
        SV_DCID: {
            (provider, recipient): [facet(facet_id=f"{provider[1]}-{recipient[1]}")]
            for provider in (("creditor", FRA), ("creditor", usa))
            for recipient in (("debtor", dcid) for dcid in recipient_dcids)
        }
    }
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [
            (SV_DCID, f"{provider}-{recipient}", provider, recipient, [2020])
            for provider in (FRA, usa)
            for recipient in recipient_dcids
        ],
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    resolved = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA, usa],
        recipient_dcids=recipient_dcids,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert resolved.status == "definite", resolved.no_data_reason
    spec = resolved.specs[0]
    assert {(entity.ref, entity.role) for entity in spec.resolved.entities} == {
        (FRA, "origin"),
        (usa, "origin"),
        *{(dcid, "destination") for dcid in expected_recipients},
    }
    assert spec.definition.identity.entities == {
        "origin": [FRA, usa],
        "destination": sorted(expected_recipients),
    }

    echoed = _resubmit(
        fresh_spec=spec,
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=spec.definition.identity.entities["origin"],
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert echoed.status == "definite", echoed.no_data_reason
    assert echoed.specs[0].spec_id == spec.spec_id


def test_missing_origin_refs_refuse_at_the_role_confirmation_boundary(monkeypatch):
    """Origin input identifies its invalid wire field."""
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {SV_DCID: {(("creditor", FRA), ("debtor", KEN)): [facet()]}}
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        coverage_rows_for([KEN], [SV_DCID]),
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    for kwargs in (
        {"origin_dcids": ["country/MISSING"]},
        {"origin_dcids": [FRA, "country/MISSING"]},
    ):
        with pytest.raises(EngineInputError) as exc_info:
            _resubmit(
                fresh_spec=fresh.specs[0],
                resolve=resolve,
                sv_dcid=SV_DCID,
                sv_arcs=bilateral_arcs(),
                sdmx=FakeSdmxClient(observations=observations, availability={}),
                recipient_dcid=KEN,
                **kwargs,
            )
        assert exc_info.value.code == "invalid_role_ref"
        assert exc_info.value.status == 422
        assert exc_info.value.pointer == "/input/identity/entities/origin"


@pytest.mark.parametrize(
    ("dcid", "node", "kind"),
    [
        pytest.param(
            "Count_Person",
            {"label": "Total population", "type": "StatisticalVariable"},
            "a statistical variable",
            id="variable",
        ),
        pytest.param(
            "geoId/06",
            {"label": "California", "type": "State"},
            "a place other than a country or region",
            id="state",
        ),
    ],
)
@pytest.mark.parametrize(
    ("sv_arcs", "noun"),
    [
        pytest.param(bilateral_arcs(), "provider", id="no-family"),
        pytest.param(_debt_service_arcs(), "creditor", id="debt-service"),
    ],
)
def test_an_origin_of_a_kind_the_role_does_not_take_refuses_naming_its_kind(
    monkeypatch, dcid: str, node: dict, kind: str, sv_arcs: dict, noun: str
):
    """A graph node bound as the origin refuses when its kind is none the code index's
    providers take (`dfo_apis.search.models.terms.role_kinds`), naming the node's kind and the role in the
    series' flow-family wording: a creditor for debt service, the generic provider for a
    series in no family."""
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {SV_DCID: {(("creditor", FRA), ("debtor", KEN)): [facet()]}}
    coverage_index = patch_coverage(
        monkeypatch,
        coverage_rows_for([KEN], [SV_DCID]),
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=sv_arcs,
        resolve=resolve,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(coverage_index).snapshot(),
    )
    assert fresh.status == "definite", fresh

    with pytest.raises(EngineInputError) as exc_info:
        _resubmit(
            fresh_spec=fresh.specs[0],
            resolve=resolve,
            sv_dcid=SV_DCID,
            sv_arcs=sv_arcs,
            sdmx=FakeSdmxClient(observations=observations, availability={}),
            origin_dcids=[FRA, dcid],
            recipient_dcid=KEN,
            extra_nodes={dcid: node},
        )
    assert exc_info.value.code == "invalid_role_ref"
    assert exc_info.value.status == 422
    assert exc_info.value.pointer == "/input/identity/entities/origin"
    assert str(exc_info.value).startswith(f"{dcid} is {kind}; a {noun} is a country")


def test_origin_role_is_carried_by_the_nested_identity_entities_map():
    inp = ResubmitIdentityPayload(identity=make_base(GDP_SHAPE, entities=[origin_entity(FRA)])[1])
    assert inp.identity.entities == {"origin": [FRA]}


@pytest.mark.parametrize(
    ("counts", "pointer", "named"),
    [
        pytest.param({"origin": 300}, "/input/identity/entities/origin", {300, 256}, id="one-role"),
        pytest.param(
            {"observationAbout": 300},
            "/input/identity/entities/observationAbout",
            {300, 256},
            id="subject-role",
        ),
        pytest.param(
            {"destination": 200, "origin": 100},
            "/input/identity/entities",
            {300, 2, 256},
            id="sum-of-two-roles",
        ),
        pytest.param(
            {"destination": 200, "origin": 200},
            "/input/identity/entities",
            {400, 2, 256},
            id="same-refs-on-two-roles",
        ),
    ],
)
def test_place_bound_counts_distinct_refs_per_role_before_graph_work(counts, pointer, named):
    """An identity binding more places than a Spec holds is rejected before graph access,
    at the role's path when one role exceeds alone, at the entity map when only the sum
    does. The message names the count and the bound."""

    class _NoGraph:
        def __getattr__(self, name):
            raise AssertionError(f"graph must not be read for the place bound: {name}")

    assert settings().max_child_places == 256
    inp = ResubmitIdentityPayload(
        identity=BaseIdentity.model_validate(
            {
                "shape": GDP_SHAPE,
                "slots": [],
                "entities": {
                    role: [f"country/P{i}" for i in range(count)] for role, count in counts.items()
                },
                "requested_window": {"kind": "all"},
            }
        ),
    )
    with pytest.raises(EngineInputError) as exc_info:
        resolve_spec_resubmit(
            identity_version="spec1",
            inp=inp,
            graph=_NoGraph(),
            sdmx=FakeSdmxClient(),
            coverage=empty_coverage_snapshot(),
            options=walk_options(_NoGraph()),
        )
    assert exc_info.value.code == "request_invalid"
    assert exc_info.value.status == 400
    assert exc_info.value.pointer == pointer
    assert {int(number) for number in re.findall(r"\d+", str(exc_info.value))} == named


def test_place_bound_counts_a_repeated_ref_once():
    """Direct validation preserves duplicate refs from an incoming payload, and the bound
    counts each once."""
    duplicate_heavy = ResubmitIdentityPayload(
        identity=BaseIdentity.model_validate(
            {
                "shape": GDP_SHAPE,
                "slots": [],
                "entities": {"origin": ["country/FRA"] * 300},
                "requested_window": {"kind": "all"},
            }
        ),
    )
    assert duplicate_heavy.identity.entities["origin"] == ["country/FRA"] * 300
    refuse_over_place_bound(duplicate_heavy.identity.entities)


def test_origin_role_is_nested_in_the_public_request_schema():
    properties = ResubmitIdentityPayload.model_json_schema()["properties"]
    assert "origin_dcids" not in properties
    assert properties["identity"]["$ref"] == "#/$defs/BaseIdentity"
    entities_schema = ResubmitIdentityPayload.model_json_schema()["$defs"]["BaseIdentity"][
        "properties"
    ]["entities"]
    assert entities_schema["additionalProperties"]["items"]["type"] == "string"


# ---------------------------------------------------------------------------
# (f) a bound origin and recipient with no observation: the resubmit promote
# path returns an editable flagged_match
# ---------------------------------------------------------------------------


def test_zero_observation_bilateral_resubmit_carries_a_flagged_match(monkeypatch):
    """A confirmed bilateral identity with no pair observations returns a flagged match.

    The fresh request has data; resubmit uses an empty role-keyed observation store.
    """
    resolve = {"France": FRA, "Kenya": KEN}
    role_tuple = (("creditor", FRA), ("debtor", KEN))
    # Coverage supports discovery; the resubmit confirms the bound pair against an empty store.
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        coverage_rows_for([KEN], [SV_DCID]),
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=FakeSdmxClient(observations={SV_DCID: {role_tuple: [facet()]}}, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh.no_data_reason

    region = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        origin_dcids=[FRA],
        recipient_dcid=KEN,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )

    assert region.status == "no_data", region
    assert region.no_data_reason == "no_observations"
    assert region.gate == NO_MEMBER_HAS_DATA_AT_PLACE
    assert region.flagged_match is not None
    assert len(region.flagged_match) == 1
    assert region.flagged_match[0].resolved.available_at_place is False
    assert [sv.ref.ref for sv in region.flagged_match[0].resolved.members] == [SV_DCID]


def test_bound_recipient_open_donor_resubmit_warns_about_the_open_origin_axis(monkeypatch):
    """An open donor axis emits a warning; posting both ends suppresses it."""
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {SV_DCID: {(("creditor", FRA), ("debtor", KEN)): [facet()]}}
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", FRA, KEN, [2020])],
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh.no_data_reason

    control = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        recipient_dcid=KEN,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert control.status == "definite", control.no_data_reason
    assert [w for w in control.warnings if w.code == "role_scope_defaulted"] == []

    region = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        recipient_dcid=KEN,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )

    assert region.status == "definite", region.no_data_reason
    defaulted = [w for w in region.warnings if w.code == "role_scope_defaulted"]
    assert [w.message for w in defaulted] == [
        "No creditor was named, so the answer covers every creditor with data."
    ]
    facts = region.specs[0].resolved.role_axis_facts
    assert facts is not None
    assert [f.model_dump(mode="json") for f in facts] == [
        {
            "role": "origin",
            "member_count": 1,
            "members_available": True,
            "holds_multilaterals": False,
        }
    ]


def _pinned_resubmit(monkeypatch, axis: str, binding: IdentityFacetBinding):
    """Resolve France to Kenya over facet `f1` (Recorded, US dollars), then resubmit that
    definition with `binding` on `axis`."""
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {
        SV_DCID: {
            (("debtor", KEN),): [facet()],
            (("creditor", FRA), ("debtor", KEN)): [facet()],
        }
    }
    index = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", FRA, KEN, [2020])],
        role_names={SV_DCID: FLOW_ROLE_NAMES},
        facet_metadata={
            "f1": FacetMetadata(
                provenance_id="source/A", measurement_method="Recorded", unit="CurrencyUSD"
            )
        },
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(index).snapshot(),
    )
    named = _resubmit(
        fresh_spec=fresh.specs[0],
        resolve=resolve,
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        origin_dcids=[FRA],
        recipient_dcid=KEN,
        coverage=FakeCoverageService(index).snapshot(),
    )
    assert named.status == "definite", named.no_data_reason
    spec = named.specs[0]
    identity = spec.definition.identity
    inp = ResubmitIdentityPayload(
        identity=identity.model_copy(update={"facets": {**(identity.facets or {}), axis: binding}}),
    )
    return resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=FakeGraph(
            nodes=nodes(
                resolve=resolve,
                label_dcids=["source/A"],
                sv_dcid=SV_DCID,
                sv_arcs=bilateral_arcs(),
            ),
            detect={},
            resolve={},
            obs={},
        ),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(index).snapshot(),
        options=walk_options(
            FakeGraph(
                nodes=nodes(
                    resolve=resolve,
                    label_dcids=["source/A"],
                    sv_dcid=SV_DCID,
                    sv_arcs=bilateral_arcs(),
                ),
                detect={},
                resolve={},
                obs={},
            ),
            EngineOptions(),
        ),
    )


@pytest.mark.parametrize(
    ("axis", "binding"),
    [
        ("measurementMethod", IdentityBindingValue(ref="Estimated")),
        ("unit", IdentityBindingValue(ref="CurrencyEUR")),
        ("measurementMethod", IdentityFacetValueAbsent(ref=None)),
    ],
    ids=["method", "unit", "null_method"],
)
def test_a_named_role_resubmit_pinning_a_value_no_series_carries_refuses(
    monkeypatch, axis: str, binding: IdentityFacetBinding
):
    """France to Kenya serves only `f1`, Recorded, in US dollars. A pin no series carries is
    refused before any read, by the same check a facet option is judged by."""
    with pytest.raises(EngineInputError) as excinfo:
        _pinned_resubmit(monkeypatch, axis, binding)
    assert excinfo.value.code == "facet_not_available"


def test_a_named_role_resubmit_pinning_the_carried_value_stays_definite(monkeypatch):
    region = _pinned_resubmit(
        monkeypatch, "measurementMethod", IdentityBindingValue(ref="Recorded")
    )
    assert region.status == "definite", region.no_data_reason


@pytest.mark.parametrize("recipient", [KEN, None], ids=["named", "discovered"])
def test_a_role_resubmit_whose_years_hold_no_point_names_the_span(monkeypatch, recipient) -> None:
    """France funds Kenya from 2015 to 2020. A resubmit asking for 2023 to 2025, with Kenya
    named or discovered, answers for the window and names the span the series runs."""
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {
        SV_DCID: {
            (("debtor", KEN),): [facet()],
            (("creditor", FRA), ("debtor", KEN)): [facet()],
        }
    }
    index = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", FRA, KEN, list(range(2015, 2021)))],
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(index).snapshot(),
    )
    spec = fresh.specs[0]
    windowed = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(
                update={
                    "identity": spec.definition.identity.model_copy(
                        update={
                            "requested_window": IdentityWindowRange(start_year=2023, end_year=2025)
                        }
                    )
                }
            )
        }
    )
    identity = windowed.definition.identity
    entities = {**dict(identity.entities), "origin": [FRA]}
    if recipient is not None:
        entities["destination"] = [recipient]
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(
            identity=identity.model_copy(update={"entities": entities}),
        ),
        graph=FakeGraph(
            nodes=nodes(
                resolve=resolve,
                label_dcids=["source/A"],
                sv_dcid=SV_DCID,
                sv_arcs=bilateral_arcs(),
            ),
            detect={},
            resolve={},
            obs={},
        ),
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(index).snapshot(),
        options=walk_options(
            FakeGraph(
                nodes=nodes(
                    resolve=resolve,
                    label_dcids=["source/A"],
                    sv_dcid=SV_DCID,
                    sv_arcs=bilateral_arcs(),
                ),
                detect={},
                resolve={},
                obs={},
            ),
            EngineOptions(),
        ),
    )

    assert region.no_data_reason == "no_observations"
    assert region.gate is None
    assert region.window_gap_fact is not None
    assert (region.window_gap_fact.asked, region.window_gap_fact.data_years) == (
        "2023 to 2025",
        (2015, 2020),
    )
