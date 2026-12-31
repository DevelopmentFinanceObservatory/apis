"""Check the coverage that native Search actually promises."""

from dataclasses import replace

import pytest

from dfo_apis.stores.specs.definition import public_definition
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.composites import component_identities
from dfo_data_tools.indexes.code_index.model.declarations import CRS_INCLUSIVE
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.run.composite import family_variables
from search.eval.checks import CHECKS, Verdict
from search.eval.checks.base import MembersRefused
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.indexes.code_index.aid_identity import education_aid_identity
from tests.eval.checks.conftest import make_case
from tests.eval.checks.test_materialisation import (
    _DAC1,
    _DAC2A,
    _DAC2A_GROSS_ODA,
    _DAC2A_ROWS,
    _HEADLINE_ROWS,
    _IDS,
    _IDS_SV,
    Coverage,
    _facet,
    _ids_coverage,
    bilateral_definition,
    headline_definition,
)
from tests.eval.checks.test_v2_core import context
from tests.eval.conftest import StubGraphClient


def _check(
    *,
    count=3,
    exact=True,
    served=1,
    release=None,
    kind="exact",
    axes=None,
    roles=None,
    coverage_stamp=None,
    snapshot=None,
    overrides=None,
    membership=None,
    departures=None,
    held_back=None,
):
    facet = _facet("annual", [2018, 2019, 2020, 2021], provenance=None)
    graph = StubGraphClient(facets={("sv", "country/KEN"): [facet]})
    definition = {
        "identity_version": 2,
        "roles": {"place": ["country/KEN"]} if roles is None else roles,
    }
    if coverage_stamp:
        definition["facets"] = {"provenance": _IDS}
    definition.update(overrides or {})
    if snapshot is None and coverage_stamp:
        snapshot = _ids_coverage(stamp=coverage_stamp)
    ctx = replace(
        context(),
        graph=graph,
        coverage=Coverage(lambda: snapshot) if snapshot is not None else None,
        datasets=lambda key: {"id": key, "kind": "base", "definition": definition},
        members=membership or (lambda key, definition: [_IDS_SV if coverage_stamp else "sv"]),
    )
    part = {
        "status": "definite",
        "dataset": {"id": "test"},
        "members": {"served": served},
        "coverage": {
            "kind": kind,
            "from": 2019,
            "to": 2021,
            "rows": count,
            "rows_exact": exact,
            "series": 1,
            "held_back_runs": held_back or [],
        },
        "entity_axes": axes or [],
        "departures": departures or [],
    }
    answer = {
        "release": release or current_release().release_id,
        "status": "definite",
        "parts": [part],
    }
    return CHECKS["materialisation"](make_case({"definite": {}}), answer, ctx)


def test_native_count_checks_the_served_periods():
    assert _check().verdict == Verdict.PASS
    assert _check(count=7).verdict == Verdict.FAIL


@pytest.mark.parametrize(
    "changes",
    [
        {"exact": None},
        {"exact": 1},
        {"exact": False, "kind": "breadth"},
        {"exact": False, "overrides": {"unit": "converted"}},
        {"count": None},
        {"release": "other"},
        {"roles": {}},
        {"kind": "breadth", "axes": [{"role": "place", "members": None}]},
    ],
)
def test_native_missing_count_evidence_stays_visible(changes):
    assert _check(**changes).verdict == Verdict.UNVERIFIABLE


@pytest.mark.parametrize("flow", [False, True])
def test_an_upper_bound_covers_all_reachable_rows_and_a_loose_one_proves_nothing(flow):
    settings = {}
    if flow:
        settings = {
            "roles": {"provider": ["country/CHN"], "recipient": ["country/KEN"]},
            "coverage_stamp": current_release().release_id,
        }
    assert _check(exact=False, count=3, **settings).verdict == Verdict.PASS
    loose = _check(exact=False, count=10, **settings)
    assert loose.verdict == Verdict.UNVERIFIABLE
    assert "maximum=3" in loose.detail and "upper bound=10" in loose.detail
    assert _check(exact=False, count=2, **settings).verdict == Verdict.FAIL


def test_native_breadth_requires_nonempty_dimensions_and_consistent_members():
    assert _check(kind="breadth", axes=[{"role": "place", "members": 3}]).verdict == Verdict.PASS
    assert _check(kind="breadth", axes=[{"role": "place", "members": 0}]).verdict == Verdict.FAIL
    assert _check(served=2).verdict == Verdict.FAIL


def test_native_flow_uses_the_answer_release_and_bound_parties():
    roles = {"provider": ["country/CHN"], "recipient": ["country/KEN"]}
    release = current_release().release_id
    assert _check(roles=roles, coverage_stamp=release).verdict == Verdict.PASS
    assert _check(roles=roles, coverage_stamp=release, count=6).verdict == Verdict.FAIL
    assert _check(roles=roles, coverage_stamp="stale").verdict == Verdict.UNVERIFIABLE


@pytest.mark.parametrize(
    "overrides",
    [
        {"facets": {"provenance": {"set": ["source-a", "source-b"]}}},
        {"facets": []},
        {"roles": ["place"]},
        {"window": "latest"},
        {"window": {"kind": "unknown"}},
        {"roles": {"place": ["country/KEN", "country/KEN"]}},
        {"roles": {"place": ["country/KEN", "country/UGA"]}},
    ],
)
def test_unconfirmed_bindings_or_missing_series_cannot_pass(overrides):
    assert _check(overrides=overrides).verdict == Verdict.UNVERIFIABLE


def test_no_count_without_evidence_for_members_or_periods():
    def refusing(code):
        def refuse(key, definition):
            raise MembersRefused(code=code, detail="unknown")

        return refuse

    derived = refusing("derived_membership_requires_version")
    assert _check(membership=derived).verdict == Verdict.UNVERIFIABLE
    assert _check(membership=refusing("member_not_resolvable")).verdict == Verdict.FAIL
    assert _check(departures=[{"code": "member_unavailable"}]).verdict == Verdict.UNVERIFIABLE
    assert (
        _check(overrides={"window": {"kind": "latest"}}, held_back=[{"served": False}]).verdict
        == Verdict.UNVERIFIABLE
    )


def test_a_closed_pair_has_no_party_totals_to_remove():
    roles = {"provider": ["country/CHN"], "recipient": ["country/KEN"]}
    result = _check(
        roles=roles, coverage_stamp=current_release().release_id, overrides={"party_totals": None}
    )
    assert result.verdict == Verdict.PASS


@pytest.mark.parametrize(("size", "requests"), [(2048, 1), (2049, 0)])
def test_bound_the_cross_product_before_asking_for_facets(monkeypatch, size, requests):
    calls = []

    def observe(self, stat_vars, entities, needs_dates):
        calls.append((len(stat_vars), len(entities)))
        return {}

    monkeypatch.setattr(StubGraphClient, "observation_facets_batch", observe)
    result = _check(
        roles={"place": [f"country/{i}" for i in range(size)]},
        membership=lambda key, definition: ["first", "second"],
        served=2,
    )
    assert result.verdict == Verdict.UNVERIFIABLE
    assert calls == [(2, size)] * requests


def test_a_stored_binding_without_a_cut_retains_the_other_party():
    roles = {"recipient": ["country/KEN"]}
    stamp = current_release().release_id
    assert _check(roles=roles, coverage_stamp=stamp, count=6).verdict == Verdict.PASS
    assert _check(roles=roles, coverage_stamp=stamp, count=3).verdict == Verdict.FAIL
    cut = _check(roles=roles, coverage_stamp=stamp, count=6, overrides={"party_totals": "left_out"})
    assert cut.verdict == Verdict.UNVERIFIABLE


def _bilateral_composite(
    count,
    *,
    methods=None,
    unit=None,
    rows=_DAC2A_ROWS,
    role_names=("financingProvider", "financingRecipient"),
):
    definition = bilateral_definition()
    if unit is not None:
        definition["unit"] = unit
    snapshot = _ids_coverage(
        stamp=current_release().release_id,
        rows=rows,
        methods=methods or {"dac2a": None},
        provenance=_DAC2A,
        roles=role_names,
    )
    return _check(
        exact=False,
        count=count,
        overrides=definition,
        snapshot=snapshot,
        membership=lambda _key, _definition: [_DAC2A_GROSS_ODA],
    )


@pytest.mark.parametrize(
    ("bound", "verdict"), [(2, Verdict.FAIL), (3, Verdict.PASS), (9, Verdict.UNVERIFIABLE)]
)
def test_composite_proof_counts_only_bilateral_cells(bound, verdict):
    result = _bilateral_composite(bound)
    assert result.verdict == verdict, result.detail
    assert "3" in result.detail


@pytest.mark.parametrize("other_method", ["GrantEquivalent", "Other"])
def test_composite_count_refuses_ambiguous_dispatch_facets(other_method):
    additional = (_DAC2A_GROSS_ODA, "other", "country/FRA", "country/ETH", [2019])
    result = _bilateral_composite(
        9,
        rows=(*_DAC2A_ROWS, additional),
        methods={"dac2a": "GrantEquivalent", "other": other_method},
    )
    assert result.verdict == Verdict.UNVERIFIABLE
    assert "facet" in result.detail


def test_composite_count_refuses_unknown_conversion_rows():
    result = _bilateral_composite(9, unit={"currency": "EUR"})
    assert result.verdict == Verdict.UNVERIFIABLE
    assert "conversion" in result.detail


def test_composite_count_refuses_a_misidentified_party_dimension():
    result = _bilateral_composite(9, role_names=("financingRecipient", "financingProvider"))
    assert result.verdict == Verdict.UNVERIFIABLE
    assert "dimensions" in result.detail


@pytest.mark.parametrize(
    ("imputed_unit", "shortfall", "verdict"),
    [
        ("USD", 0, Verdict.PASS),
        ("USD", 1, Verdict.FAIL),
        ("EUR", 1, Verdict.UNVERIFIABLE),
    ],
)
def test_composite_zero_fills_distinct_covered_cells_with_proved_templates(
    imputed_unit, shortfall, verdict
):
    identity = education_aid_identity(source=CRS_INCLUSIVE)
    identity["entities"] = {
        "origin": ["country/FRA"],
        "destination": ["country/KEN", "country/ETH"],
    }
    identity["requested_window"] = {"kind": "range", "start_year": 2020, "end_year": 2020}
    definition = public_definition({**identity, "identity_version": 2})
    code_index = get_index()
    components = component_identities(code_index, identity)
    assert components is not None
    bilateral, imputed = components
    assert not bilateral.recipe.zero_absent and imputed.recipe.zero_absent
    bilateral_members = family_variables(code_index, bilateral.identity)
    imputed_members = family_variables(code_index, imputed.identity)
    assert len(bilateral_members) >= 2 and imputed_members
    rows = [
        (member, "bilateral", "country/FRA", place, [2020])
        for member in bilateral_members
        for place in ("country/KEN", "country/ETH")
    ] + [(member, "imputed", "country/FRA", "country/ETH", [2020]) for member in imputed_members]
    members = bilateral_members + imputed_members
    index = build_coverage_index(
        rows,
        role_names={
            member: RoleNames(donor="financingProvider", recipient="financingRecipient")
            for member in members
        },
        facet_metadata={
            name: FacetMetadata(
                provenance_id=component.recipe.dataset,
                measurement_method="GrantEquivalent",
                unit=unit,
                observation_period="P1Y",
            )
            for name, component, unit in (
                ("bilateral", bilateral, "USD"),
                ("imputed", imputed, imputed_unit),
            )
        },
    )
    template = _ids_coverage(stamp=current_release().release_id)
    snapshot = replace(
        template, index=index, manifest=replace(template.manifest, horizon=index.horizon)
    )
    # Every bilateral member has two cells. The imputed component's missing Kenya cells
    # are filled once per member even though multiple bilateral members hold them.
    proved = 2 * len(members)
    result = _check(
        exact=False,
        count=proved - shortfall,
        served=len(members),
        snapshot=snapshot,
        overrides=definition,
        membership=lambda _key, _definition: members,
    )
    assert result.verdict == verdict, result.detail
    detail = "zero-fill" if verdict == Verdict.UNVERIFIABLE else f"rows={proved}"
    assert detail in result.detail


@pytest.mark.parametrize(("bound", "verdict"), [(66, Verdict.PASS), (65, Verdict.FAIL)])
def test_spliced_composite_counts_component_periods_outside_the_stated_window(bound, verdict):
    """The headline composite counts Japan's 58 net years to 2017 and the 8 grant-equivalent
    years from 2018. The 8 net years from 2018 are no component's."""
    snapshot = _ids_coverage(
        stamp=current_release().release_id,
        rows=_HEADLINE_ROWS,
        methods={"dac1": None},
        provenance=_DAC1,
        roles=("financingProvider", None),
    )
    members = [row[0] for row in _HEADLINE_ROWS]
    result = _check(
        exact=False,
        count=bound,
        served=2,
        snapshot=snapshot,
        overrides=headline_definition(),
        membership=lambda _key, _definition: members,
    )
    assert result.verdict == verdict, result.detail
    assert "rows=66" in result.detail
