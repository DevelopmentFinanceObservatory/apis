"""Synthetic fixtures use provider/recipient, the role names the series wire model supports."""

from __future__ import annotations

import asyncio

import pytest

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    ObsFacetFixture,
    build_materialise_double,
    build_materialise_double_union_candidates,
    door_roles_for_test_query,
)
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV_DCID = "TESTFIXTURE/RoleBearingObservationsE2E/Flow"
_NOR = "country/NOR"
_KEN = "country/KEN"
_SWE = "country/SWE"
_UGA = "country/UGA"

_ROLE_NAMES = RoleNames(donor="provider", recipient="recipient")


def _dated_facet(dates: list[str], *, facet_id: str = "f1") -> Facet:
    return Facet(
        earliest_date=dates[0],
        latest_date=dates[-1],
        obs_count=len(dates),
        dates=dates,
        values=[float(i) for i in range(len(dates))],
        facet_id=facet_id,
    )


def _materialise_points(dates: list[str]) -> tuple[tuple[str, float], ...]:
    return tuple((d, float(i)) for i, d in enumerate(dates))


def _declaring_arcs() -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {"nodes": [{"dcid": "provider"}, {"dcid": "recipient"}]},
    }


class _FixedBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


def _run(
    *,
    entities: list[str],
    resolve: dict[str, str],
    role_query: str,
    sdmx: FakeSdmxClient,
    sv_dcid: str = _SV_DCID,
    sv_score: float = 0.9,
    materialise_graph=None,
    materialise_sdmx=None,
    monkeypatch=None,
    coverage_rows=None,
    coverage_facet_provenance=None,
):
    """Coverage facet provenance must match each `ObsFacetFixture`, or selection filters out its
    rows.
    """
    coverage_snapshot = empty_coverage_snapshot()
    if coverage_rows is not None:
        assert monkeypatch is not None, "coverage_rows needs a monkeypatch fixture"
        facet_metadata = {
            facet_id: FacetMetadata(provenance_id=provenance)
            for facet_id, provenance in (coverage_facet_provenance or {}).items()
        }
        _coverage_index = patch_coverage(
            monkeypatch,
            coverage_rows,
            role_names={sv_dcid: _ROLE_NAMES},
            facet_metadata=facet_metadata,
        )
        coverage_snapshot = FakeCoverageService(_coverage_index).snapshot()
    graph = FakeGraph(
        nodes={
            **{name: {"label": name, "type": "Country"} for name in resolve},
            **{dcid: {"label": name, "type": "Country"} for name, dcid in resolve.items()},
            sv_dcid: {"label": "Test flow", "arcs": _declaring_arcs()},
        },
        detect={role_query: {"svs": [sv_dcid], "cosine_scores": [sv_score]}},
        resolve=resolve,
        obs={},
    )
    return asyncio.run(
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
            coverage=coverage_snapshot,
            options=EngineOptions(
                include_observations=True,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
            ),
        )
    )


def _series_entities(series) -> frozenset[tuple[str, str]]:
    return frozenset((e.role, e.ref) for e in series.entities)


class TestDirectionalWordingBothOrders:
    def _sdmx(self) -> FakeSdmxClient:
        return FakeSdmxClient(
            observations={
                _SV_DCID: {
                    (("provider", _NOR), ("recipient", _KEN)): [
                        _dated_facet(["2018", "2019", "2020"])
                    ],
                    # Self-flow poison: a role-blind filter that folds origin into destination would
                    # match it.
                    (("provider", _NOR), ("recipient", _NOR)): [
                        _dated_facet(["2010", "2011", "2012", "2013", "2014"])
                    ],
                    # Reverse-flow poison: the two named places with roles swapped.
                    (("provider", _KEN), ("recipient", _NOR)): [
                        _dated_facet(["2001", "2002", "2003", "2004", "2005", "2006", "2007"])
                    ],
                },
            },
        )

    def _coverage_rows(self):
        return [
            (_SV_DCID, "f1", _NOR, _KEN, [2018, 2019, 2020]),
            # Self-flow poison.
            (_SV_DCID, "f2", _NOR, _NOR, [2010, 2011, 2012, 2013, 2014]),
            # Reverse-flow poison.
            (_SV_DCID, "f3", _KEN, _NOR, [2001, 2002, 2003, 2004, 2005, 2006, 2007]),
        ]

    def _materialise(self):
        return build_materialise_double(
            {
                (_SV_DCID, (("provider", _NOR), ("recipient", _KEN))): [
                    ObsFacetFixture(
                        facet_id="f1",
                        points=_materialise_points(["2018", "2019", "2020"]),
                        provenance_id="dc/base/RoleBearingObsE2E",
                    )
                ],
            }
        )

    def _assert_clean_result(self, result) -> None:
        assert result.status == "definite", result
        observations = result.specs[0].resolved.observations
        assert observations is not None
        assert observations.total_obs == 3, (
            f"expected only the Norway-to-Kenya row's 3 points, got {observations.total_obs}"
        )
        assert len(observations.series) == 1, (
            f"expected exactly one series, got {len(observations.series)}"
        )
        assert _series_entities(observations.series[0]) == {
            ("origin", _NOR),
            ("destination", _KEN),
        }

    def _coverage_facet_provenance(self):
        # Must match `_materialise`'s `ObsFacetFixture.provenance_id` for f1.
        return {"f1": "dc/base/RoleBearingObsE2E"}

    def test_from_norway_to_kenya(self, monkeypatch):
        materialise_graph, materialise_sdmx, _requests = self._materialise()
        result = _run(
            entities=["Norway", "Kenya"],
            resolve={"Norway": _NOR, "Kenya": _KEN},
            role_query="aid from Norway to Kenya",
            sdmx=self._sdmx(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            monkeypatch=monkeypatch,
            coverage_rows=self._coverage_rows(),
            coverage_facet_provenance=self._coverage_facet_provenance(),
        )
        self._assert_clean_result(result)

    def test_to_kenya_from_norway(self, monkeypatch):
        materialise_graph, materialise_sdmx, _requests = self._materialise()
        result = _run(
            entities=["Kenya", "Norway"],
            resolve={"Norway": _NOR, "Kenya": _KEN},
            role_query="aid to Kenya from Norway",
            sdmx=self._sdmx(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            monkeypatch=monkeypatch,
            coverage_rows=self._coverage_rows(),
            coverage_facet_provenance=self._coverage_facet_provenance(),
        )
        self._assert_clean_result(result)


class TestNoDirectionalWordingRefuses:
    def test_lone_place_with_no_direction_refuses_role_not_resolved(self):
        sdmx = FakeSdmxClient(
            observations={
                _SV_DCID: {
                    (("provider", _NOR), ("recipient", _KEN)): [
                        _dated_facet(["2018", "2019", "2020"])
                    ],
                    # Kenya-as-origin poison, never asked for by a directionless query.
                    (("provider", _KEN), ("recipient", _NOR)): [
                        _dated_facet(["2001", "2002", "2003", "2004", "2005"])
                    ],
                },
            },
        )
        materialise_graph, materialise_sdmx, _requests = build_materialise_double(
            {
                (_SV_DCID, (("recipient", _KEN),)): [
                    ObsFacetFixture(
                        facet_id="f1",
                        points=_materialise_points(["2018", "2019", "2020"]),
                        provenance_id="dc/base/RoleBearingObsE2E",
                    )
                ],
            },
            declared_roles={_SV_DCID: ("provider", "recipient")},
        )
        result = _run(
            entities=["Kenya"],
            resolve={"Kenya": _KEN, "Norway": _NOR},
            role_query="aid Kenya",
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
        assert result.status == "no_data", result
        assert result.no_data_reason == "role_not_resolved"
        assert result.specs == ()


class TestMultiPlace:
    def test_one_origin_two_destinations_stay_on_their_own_axis(self, monkeypatch):
        resolve = {"Norway": _NOR, "Kenya": _KEN, "Uganda": _UGA}
        coverage_rows = [
            (_SV_DCID, "f1", _NOR, _KEN, [2018, 2019, 2020]),
            (_SV_DCID, "f1", _NOR, _UGA, [2015, 2016, 2017, 2018]),
            (_SV_DCID, "f3", _NOR, _NOR, [2001, 2002, 2003, 2004, 2005]),
            (_SV_DCID, "f4", _KEN, _NOR, [2001, 2002, 2003, 2004, 2005, 2006]),
        ]
        sdmx = FakeSdmxClient(
            observations={
                _SV_DCID: {
                    (("provider", _NOR), ("recipient", _KEN)): [
                        _dated_facet(["2018", "2019", "2020"])
                    ],
                    (("provider", _NOR), ("recipient", _UGA)): [
                        _dated_facet(["2015", "2016", "2017", "2018"])
                    ],
                    # Self-flow and axis-swap poisons.
                    (("provider", _NOR), ("recipient", _NOR)): [
                        _dated_facet(["2001", "2002", "2003", "2004", "2005"])
                    ],
                    (("provider", _KEN), ("recipient", _NOR)): [
                        _dated_facet(["2001", "2002", "2003", "2004", "2005", "2006"])
                    ],
                },
            },
        )
        # `provider` NOR is shared by both pairs, so the union-candidates double is needed.
        materialise_graph, materialise_sdmx, _requests = build_materialise_double_union_candidates(
            {
                (_SV_DCID, (("provider", _NOR), ("recipient", _KEN))): [
                    ObsFacetFixture(
                        facet_id="f1",
                        points=_materialise_points(["2018", "2019", "2020"]),
                        provenance_id="dc/base/RoleBearingObsE2EKen",
                    )
                ],
                (_SV_DCID, (("provider", _NOR), ("recipient", _UGA))): [
                    ObsFacetFixture(
                        facet_id="f1",
                        points=_materialise_points(["2015", "2016", "2017", "2018"]),
                        provenance_id="dc/base/RoleBearingObsE2EKen",
                    )
                ],
            }
        )
        result = _run(
            entities=["Norway", "Kenya", "Uganda"],
            resolve=resolve,
            role_query="aid from Norway to Kenya and Uganda",
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            monkeypatch=monkeypatch,
            coverage_rows=coverage_rows,
            # Must match the materialise fixture's `ObsFacetFixture` provenance id; f3/f4 are poison
            # rows.
            coverage_facet_provenance={"f1": "dc/base/RoleBearingObsE2EKen"},
        )
        assert result.status == "definite", result
        observations = result.specs[0].resolved.observations
        assert observations is not None
        assert observations.total_obs == 7, (
            "expected only the Norway->Kenya (3) and Norway->Uganda (4) rows, "
            f"got {observations.total_obs}"
        )
        assert len(observations.series) == 2
        entity_pairs = {_series_entities(s) for s in observations.series}
        assert entity_pairs == {
            frozenset({("origin", _NOR), ("destination", _KEN)}),
            frozenset({("origin", _NOR), ("destination", _UGA)}),
        }, entity_pairs

    def test_two_origins_both_feed_fixed_destination_observations(self, monkeypatch):
        """Both pairs must reach the preview, not just the first origin's."""
        resolve = {"Norway": _NOR, "Sweden": _SWE, "Kenya": _KEN}
        # Both rows share `facet_id` "f1", which the fixture elects for both pairs; rows survive
        # only under the elected id.
        coverage_rows = [
            (_SV_DCID, "f1", _NOR, _KEN, [2018, 2019, 2020]),
            (_SV_DCID, "f1", _SWE, _KEN, [2015, 2016, 2017, 2018]),
        ]
        sdmx = FakeSdmxClient(
            observations={
                _SV_DCID: {
                    (("provider", _NOR), ("recipient", _KEN)): [
                        _dated_facet(["2018", "2019", "2020"])
                    ],
                    (("provider", _SWE), ("recipient", _KEN)): [
                        _dated_facet(["2015", "2016", "2017", "2018"])
                    ],
                },
            },
        )
        materialise_graph, materialise_sdmx, _requests = build_materialise_double(
            {
                (_SV_DCID, (("provider", _NOR), ("recipient", _KEN))): [
                    ObsFacetFixture(
                        facet_id="f1",
                        points=_materialise_points(["2018", "2019", "2020"]),
                        provenance_id="dc/base/RoleBearingObsE2E",
                    )
                ],
                (_SV_DCID, (("provider", _SWE), ("recipient", _KEN))): [
                    ObsFacetFixture(
                        facet_id="f1",
                        points=_materialise_points(["2015", "2016", "2017", "2018"]),
                        provenance_id="dc/base/RoleBearingObsE2E",
                    )
                ],
            }
        )
        result = _run(
            entities=["Norway", "Sweden", "Kenya"],
            resolve=resolve,
            role_query="aid from Norway and Sweden to Kenya",
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            monkeypatch=monkeypatch,
            coverage_rows=coverage_rows,
            coverage_facet_provenance={"f1": "dc/base/RoleBearingObsE2E"},
        )
        assert result.status == "definite", result
        observations = result.specs[0].resolved.observations
        assert observations is not None
        assert observations.total_obs == 7
        assert {_series_entities(series) for series in observations.series} == {
            frozenset({("origin", _NOR), ("destination", _KEN)}),
            frozenset({("origin", _SWE), ("destination", _KEN)}),
        }


class TestEntityRoleLabelling:
    def test_origin_and_destination_entities_carry_their_directional_role(self, monkeypatch):
        sdmx = FakeSdmxClient(
            observations={
                _SV_DCID: {
                    (("provider", _NOR), ("recipient", _KEN)): [
                        _dated_facet(["2018", "2019", "2020"])
                    ],
                },
            },
        )
        result = _run(
            entities=["Norway", "Kenya"],
            resolve={"Norway": _NOR, "Kenya": _KEN},
            role_query="aid from Norway to Kenya",
            sdmx=sdmx,
            monkeypatch=monkeypatch,
            coverage_rows=[(_SV_DCID, "f1", _NOR, _KEN, [2018, 2019, 2020])],
        )
        assert result.status == "definite", result
        roles_by_ref = {e.ref: e.role for e in result.specs[0].resolved.entities}
        assert roles_by_ref == {_NOR: "origin", _KEN: "destination"}
